#  `mnist_lenet5+Adversarial+AT.ipynb` — Line-by-Line Beginner Explanation

## What is this file about?

This notebook introduces **Adversarial Training (AT)** — a defence technique where we deliberately train the model on adversarial (attacked) images so it learns to handle them. The notebook has two parts:

1. **Train a normal LeNet-5** on clean MNIST images, test it, then attack it with FGSM to measure how fragile it is.
2. **Retrain with Adversarial Training** — this time, during every training step, the model sees FGSM-attacked versions of images instead of clean ones. We then test whether this makes the model more robust.

**Real-life analogy:** Imagine training a soldier in a gym with no pressure (Part 1). They perform great in the gym but fall apart under real combat conditions. Adversarial Training (Part 2) is like running training drills under live fire — the soldier learns to perform even when things are difficult. The model that trained under attack can withstand attacks much better than the model that never saw them.

---

## Cell 0 — Imports

```python
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader
```

`import torch` — The main PyTorch library for tensors and neural networks.

`import torch.nn as nn` — Neural network building blocks: layers, loss functions.

`import torch.optim as optim` — Optimisers (like Adam) that update model weights.

`import torchvision` — Provides access to datasets like MNIST and pre-built transforms.

`import torchvision.transforms as transforms` — Image transformations (e.g., convert to tensor).

`import matplotlib.pyplot as plt` — For graphs and visualisations.

`import numpy as np` — For numerical operations (arrays, random numbers, linspace, etc.).

`from torch.utils.data import DataLoader` — Wraps a dataset so we can loop over it in mini-batches.

**Why these imports?** Every PyTorch project needs this foundation. Think of them as plugging in all the tools before starting a workshop.

---

## Cell 1 — Loading MNIST Dataset

```python
transform_mnist = transforms.Compose([
    transforms.ToTensor(),  # scales to [0, 1]
])

trainset = torchvision.datasets.MNIST(
    root='./data', train=True, download=True, transform=transform_mnist
)
testset = torchvision.datasets.MNIST(
    root='./data', train=False, download=True, transform=transform_mnist
)

trainloader = DataLoader(trainset, batch_size=128, shuffle=True, num_workers=2)
testloader  = DataLoader(testset,  batch_size=256, shuffle=False, num_workers=2)

print(f"MNIST — Train: {len(mnist_train)}, Test: {len(mnist_test)}")
```

`transforms.Compose([transforms.ToTensor()])` — Applies a pipeline of image transformations. Here just one: `ToTensor()`.

`transforms.ToTensor()` — Converts a PIL image (pixel values 0–255) to a PyTorch tensor with values scaled to **[0, 1]**. Important: this file uses **[0, 1]** range (unlike File 2 which used [-1, 1] normalisation). This matters for clamping later.

`torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform_mnist)` — Downloads the MNIST training set (60,000 images) into a `./data` folder and applies the transform. `train=True` = training split.

`testset` — Same but `train=False` = the 10,000 test images.

`DataLoader(trainset, batch_size=128, shuffle=True, num_workers=2)` — Wraps the training set into a loader:
- `batch_size=128` — feeds 128 images at a time to the model
- `shuffle=True` — randomises the order each epoch (prevents the model memorising order)
- `num_workers=2` — uses 2 CPU workers to load data in parallel (faster)

`DataLoader(testset, batch_size=256, shuffle=False)` — Test loader uses larger batches (256) since we don't need gradients during testing (faster), and no shuffle (order doesn't matter for evaluation).

> **Note:** The print statement has a bug — it references `mnist_train` and `mnist_test` (undefined variables). It should say `trainset` and `testset`. This is a copy-paste error in the notebook. The output still shows "Train: 60000, Test: 10000".

**Analogy:** The dataset is a library of 70,000 handwritten digit photos. The DataLoader is a librarian who hands you 128 photos at a time, shuffled randomly.

---

## Cell 2 — LeNet-5 Architecture

```python
class LeNet5(nn.Module):
    def __init__(self):
        super(LeNet5, self).__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, stride=1, padding=2)
        self.relu = nn.ReLU()
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5, stride=1)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(-1, 16 * 5 * 5)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x
```

This is the exact same **LeNet-5** from File 2. Here's a quick recap of the architecture:

| Layer | What it does | Output shape |
|-------|-------------|--------------|
| conv1 | 1→6 feature maps, 5×5 kernel, pad=2 | 6×28×28 |
| relu + pool | Non-linearity + 2×2 average pool | 6×14×14 |
| conv2 | 6→16 feature maps, 5×5 kernel | 16×10×10 |
| relu + pool | Non-linearity + 2×2 average pool | 16×5×5 |
| flatten | x.view(-1, 400) | 400 |
| fc1 | 400→120 neurons | 120 |
| fc2 | 120→84 neurons | 84 |
| fc3 | 84→10 neurons (one per digit) | 10 |

`class LeNet5(nn.Module)` — Defines the model class, inheriting from PyTorch's base module.

`self.conv1 = nn.Conv2d(1, 6, kernel_size=5, stride=1, padding=2)` — First conv layer. Takes 1 channel (greyscale), outputs 6 feature maps. `padding=2` keeps the 28×28 size.

`self.relu = nn.ReLU()` — Shared ReLU activation. Sets all negative values to 0 (introduces non-linearity).

`self.pool = nn.AvgPool2d(kernel_size=2, stride=2)` — Average pooling: halves width and height by averaging each 2×2 block.

`self.conv2 = nn.Conv2d(6, 16, kernel_size=5)` — Second conv layer. 6→16 feature maps. No padding, so size shrinks from 14×14 → 10×10.

`self.fc1 = nn.Linear(16 * 5 * 5, 120)` — First fully connected layer. `16 * 5 * 5 = 400` flattened neurons → 120.

`self.fc2 = nn.Linear(120, 84)` — Second fully connected layer: 120 → 84.

`self.fc3 = nn.Linear(84, 10)` — Output layer: 84 → 10 classes (digits 0–9). No activation — raw scores (logits) for the loss function.

`x.view(-1, 16 * 5 * 5)` — Flattens the 3D feature maps into a 1D vector. `-1` means "however many images are in the batch."

**Analogy:** LeNet-5 is like a human reading digits — first scanning for basic strokes (conv1), then combining strokes into shapes (conv2), then reasoning about the overall digit (fc layers).

---

## Cell 3 — Initialise Model, Loss, Optimiser + compute_accuracy Function

```python
device = torch.device("cuda" if torch.cuda.is_available() else "mps")
model = LeNet5().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

num_epochs = 10
train_loss, train_acc = [], []

def compute_accuracy(model, loader):
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total
```

`device = torch.device("cuda" if torch.cuda.is_available() else "mps")` — Picks the best hardware: GPU (CUDA) if available, otherwise Apple Silicon GPU (MPS). Falls back to CPU if neither.

> **Note:** This is slightly different from typical code — there's no `"cpu"` fallback. If neither CUDA nor MPS is available, this would error. But for the machines this was designed for (Mac with MPS or Linux with CUDA), it works fine.

`model = LeNet5().to(device)` — Creates a fresh LeNet-5 model and moves it to the chosen device.

`criterion = nn.CrossEntropyLoss()` — The loss function. Takes raw output scores (logits) and true labels, computes how wrong the model is. Internally combines softmax + negative log-likelihood.

`optimizer = optim.Adam(model.parameters(), lr=0.001)` — Adam optimiser. Adapts the learning rate per parameter automatically. `lr=0.001` is the base learning rate.

`num_epochs = 10` — Train for 10 full passes through the data.

`train_loss, train_acc = [], []` — Empty lists to record loss and accuracy after each epoch (for the training curve plot).

**`compute_accuracy` function:**

`with torch.no_grad():` — Disables gradient computation. During evaluation, we don't need gradients (no backprop), so this saves memory and speeds things up.

`for images, labels in loader:` — Loops over batches.

`outputs = model(images)` — Forward pass: compute predictions.

`_, predicted = torch.max(outputs, 1)` — `torch.max` returns the maximum value and its index along dimension 1 (across 10 classes). The `_` discards the actual max value — we only care about `predicted` (which class had the highest score).

`total += labels.size(0)` — Adds the number of images in this batch.

`correct += (predicted == labels).sum().item()` — Counts how many predictions match the true labels. `.item()` converts the tensor to a plain Python number.

`return correct / total` — Returns accuracy as a fraction (e.g., 0.9876 = 98.76%).

**Analogy:** `compute_accuracy` is like a marker going through exam scripts — checking each answer against the answer key and computing the percentage correct. The `no_grad` is like the marker not writing feedback — just checking, not teaching.

---

## Cell 4 — Training the Standard (Clean) Model

```python
for epoch in range(num_epochs):
    running_loss = 0.0
    correct, total = 0, 0
    for i, (images, labels) in enumerate(trainloader):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    train_loss.append(running_loss / len(trainloader))
    train_acc.append(compute_accuracy(model, trainloader))
    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {train_loss[-1]:.4f}, Accuracy: {train_acc[-1]:.4f}")
```

`for epoch in range(num_epochs):` — Outer loop: repeats training 10 times.

`running_loss = 0.0` — Accumulates the total loss for this epoch.

`for i, (images, labels) in enumerate(trainloader):` — Inner loop: goes through every batch (128 images at a time). `enumerate` provides a counter `i` (not actually used here).

`images, labels = images.to(device), labels.to(device)` — Moves data to GPU/CPU.

`optimizer.zero_grad()` — Clears gradients from the previous batch. **Critical:** if we don't clear them, gradients accumulate and the update goes wrong. **Analogy:** Like erasing the whiteboard before writing new calculations.

`outputs = model(images)` — Forward pass: runs 128 images through LeNet-5, gets 128×10 score matrices.

`loss = criterion(outputs, labels)` — Computes cross-entropy loss for this batch.

`loss.backward()` — Backpropagation: computes gradients of the loss with respect to every model weight.

`optimizer.step()` — Updates all weights using the computed gradients. Adam adjusts the step size automatically per parameter.

`running_loss += loss.item()` — Adds this batch's loss to the running total.

`train_loss.append(running_loss / len(trainloader))` — After epoch: average loss per batch = total loss ÷ number of batches.

`train_acc.append(compute_accuracy(model, trainloader))` — Evaluates accuracy on the TRAINING set (not test set) after each epoch.

**Output after training:**
```
Epoch 1/10, Loss: 0.4999, Accuracy: 0.9484
Epoch 5/10, Loss: 0.0593, Accuracy: 0.9837
Epoch 10/10, Loss: 0.0310, Accuracy: 0.9925
```
Loss drops from 0.50 → 0.03 while accuracy climbs from 94.8% → 99.25% on training data.

**Analogy:** Each epoch is one semester of school. The model starts knowing little (high loss), but by the 10th semester has memorised the clean exam well.

---

## Cell 5 — Plot Training Curves

```python
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(range(1, num_epochs+1), train_loss, marker='o', label='Loss')
plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.title('Training Loss'); plt.legend()

plt.subplot(1, 2, 2)
plt.plot(range(1, num_epochs+1), train_acc, marker='o', label='Accuracy')
plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.title('Training Accuracy'); plt.legend()
plt.show()
```

`plt.figure(figsize=(12, 4))` — Wide canvas for two side-by-side charts.

`plt.subplot(1, 2, 1)` — Left chart: Training Loss over epochs. Shows the loss decreasing smoothly.

`plt.subplot(1, 2, 2)` — Right chart: Training Accuracy over epochs. Shows accuracy increasing.

`marker='o'` — Marks each epoch with a dot on the line.

**What you see:** Two classic "learning curves" — loss going down like a ski slope, accuracy going up like a rising tide.

---

## Cell 6 — Test Accuracy of Standard Model

```python
test_acc = compute_accuracy(model, testloader)
print(f"Test Accuracy: {test_acc:.4f}")
```

`compute_accuracy(model, testloader)` — Runs the model on the 10,000 test images (never seen during training).

**Output: `Test Accuracy: 0.9876`** → 98.76% on clean test images.

This is a great result! But the key question is: how does it perform under FGSM attack? (We'll see in Cell 10.)

---

## Cell 7 — Test on a Random Single Digit

```python
def test_digit(model, testloader, device):
    random_index = random.randint(0, len(testset) - 1)
    image, label = testset[random_index]
    image = image.unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image)
        _, predicted = torch.max(output, 1)

    if predicted.item() > 5:
        print(f"The predicted digit ({predicted.item()}) is higher than 5.")
    else:
        print(f"The predicted digit ({predicted.item()}) is lower than 5.")

    plt.imshow(image.cpu().squeeze().numpy(), cmap='gray')
    plt.title(f"Predicted digit: {predicted.item()}, Result: {test}")
    plt.show()

test_digit(model, testloader, device)
```

`random_index = random.randint(0, len(testset) - 1)` — Picks a random image index from the 10,000 test images.

`image, label = testset[random_index]` — Gets the image tensor and true label.

`image.unsqueeze(0)` — Adds a batch dimension. The model expects shape `(batch, channels, H, W)` = `(1, 1, 28, 28)`. `unsqueeze(0)` turns `(1, 28, 28)` into `(1, 1, 28, 28)`.

`predicted.item() > 5` — A simple check: is the predicted digit 6, 7, 8, or 9? (Just a fun demonstration — not related to the attack.)

`image.cpu().squeeze().numpy()` — Moves the image back to CPU (if it was on GPU), removes the batch dimension (back to 28×28), converts to a NumPy array for matplotlib.

`cmap='gray'` — Displays in greyscale.

**Why is this here?** It's a quick sanity check — lets the user see the model predicting a real digit. No adversarial attack yet.

---

## Cell 8 — FGSM Untargeted Attack (Same as File 2)

```python
def FGSM_untargeted(model, x, y, epsilon=0.1):
    x_adv = x.clone().detach().requires_grad_(True)
    output = model(x_adv)
    loss = nn.CrossEntropyLoss()(output, y)
    model.zero_grad()
    loss.backward()
    sign_data_grad = x_adv.grad.data.sign()
    perturbed_image = x_adv + epsilon * sign_data_grad
    # perturbed_image = torch.clamp(perturbed_image, 0, 1)
    return perturbed_image
```

This is the **exact same FGSM untargeted function** from File 2. Brief recap:

`x.clone().detach().requires_grad_(True)` — Makes a copy of the image that will track gradients (needed so we can compute how to perturb the image).

`loss.backward()` — Computes gradients of the loss with respect to the input image pixels.

`sign_data_grad = x_adv.grad.data.sign()` — Takes just the direction (+1 or -1) of each gradient.

`perturbed_image = x_adv + epsilon * sign_data_grad` — Moves each pixel in the direction that increases loss by exactly epsilon. A small nudge that maximally confuses the model.

> **Why is `torch.clamp` commented out?** In this file the images are loaded with `ToTensor()` which gives [0, 1] range — so clamping would actually make sense here. However, the comment is carried over from File 2 (where images were in [-1, 1] and clamping to [0,1] was wrong). It's a copy-paste quirk — the attack still works, just without the pixel-value constraint.

**Analogy:** FGSM is like a saboteur who, given the blueprint of a building's security system, makes the smallest possible change to fool it completely — not brute force, but surgical misdirection.

---

## Cell 9 — compute_Adv_accuracy: Measure Attack Damage

```python
def compute_Adv_accuracy(model, loader, epsilon):
    correct, total = 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        images_adv = FGSM_untargeted(model, images, labels, epsilon)
        with torch.no_grad():
            outputs = model(images_adv)
            _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    return correct / total
```

`images_adv = FGSM_untargeted(model, images, labels, epsilon)` — Generates an adversarial version of each batch using the FGSM attack.

`with torch.no_grad():` — We only need gradients for attack generation (above). For the forward pass to measure accuracy, we don't need gradients → save memory.

`outputs = model(images_adv)` — Runs the **adversarial** images through the model.

**Why measure accuracy on adversarial images?** This is how we quantify the model's robustness. Accuracy on clean images = 98.76%. Accuracy on adversarial images at various epsilon = how fast robustness collapses.

**Analogy:** Like testing a lock with both the original key (clean accuracy) and a set of lock picks at various levels of sophistication (epsilon = sophistication of attack).

---

## Cell 10 — Robustness Curve: Standard Model vs FGSM

```python
epsilons = [0, .05, .1, .15, .2, .25, .3]
accuracies = []
for eps in epsilons:
    acc = compute_Adv_accuracy(model, testloader, eps)
    accuracies.append(acc)

plt.figure(figsize=(5,5))
plt.plot(epsilons, accuracies, "*-")
plt.yticks(np.arange(0, 1.1, step=0.1))
plt.xticks(np.arange(0, .31, step=0.05))
plt.title("Accuracy vs Epsilon")
plt.xlabel("Epsilon"); plt.ylabel("Accuracy")
plt.show()
```

`epsilons = [0, .05, .1, .15, .2, .25, .3]` — Seven attack strengths: 0 (no attack) up to 0.3 (very strong perturbation).

`for eps in epsilons:` — Loops through each epsilon, computes accuracy on adversarial test set.

`plt.plot(epsilons, accuracies, "*-")` — Plots accuracy vs epsilon with star markers and connecting lines.

**What the curve shows:** The standard model is highly vulnerable. At ε=0 (clean): ~98.76%. As epsilon increases, accuracy drops sharply. By ε=0.3, accuracy is near 0%. This is the **motivation** for adversarial training — to shift this curve upward.

**Analogy:** A soldier trained only in peacetime falls apart the moment the first shot is fired. The robustness curve shows exactly HOW quickly they fall apart as the battle intensity increases.

---

## Cell 11 — FGSM Targeted Attack

```python
def FGSM_targeted(model, x, y, epsilon=0.1):
    x_adv = x.clone().detach().requires_grad_(True)
    output = model(x_adv)
    loss = nn.CrossEntropyLoss()(output, y)
    model.zero_grad()
    loss.backward()
    x_adv = x_adv - epsilon * x_adv.grad.sign()
    # x_adv = torch.clamp(x_adv, 0, 1)
    return x_adv
```

Same as File 2 — the only difference from `FGSM_untargeted` is the **minus sign**:

`x_adv = x_adv - epsilon * x_adv.grad.sign()` — Subtracts the gradient sign instead of adding it.

**Why minus?** To do a targeted attack, you pass in a TARGET label (not the true label). The gradient tells you which direction increases the loss for that target class. By going in the OPPOSITE direction (minus), you DECREASE the loss for the target → the model becomes more confident in predicting the target class.

| Function | Formula | Effect |
|----------|---------|--------|
| Untargeted | x + ε × sign(∇) | Push away from true class |
| Targeted | x − ε × sign(∇) | Pull toward target class |

---

## Cell 12 — Visualise Adversarial Examples

```python
def visualize_adversarial_examples(model, testloader, device, num_samples=5):
    indices = np.random.choice(len(testset), num_samples, replace=False)
    for i in indices:
        image, label = testset[i]
        image = image.unsqueeze(0).to(device)
        label = torch.tensor([label]).to(device)

        target_label = 5
        target_label = torch.tensor([target_label]).to(device)

        adversarial_image = FGSM_untargeted(model, image, target_label, 0.4)

        with torch.no_grad():
            original_output = model(image)
            _, original_pred = torch.max(original_output, 1)
            adv_output = model(adversarial_image)
            _, adv_pred = torch.max(adv_output, 1)

        plt.figure(figsize=(8, 3))
        plt.subplot(1, 3, 1)
        plt.imshow(image.cpu().squeeze().numpy(), cmap='gray')
        plt.title(f"True Label: {label.item()}")

        plt.subplot(1, 3, 2)
        plt.imshow(adversarial_image.detach().cpu().squeeze().numpy(), cmap='gray')
        plt.title(f"Adversarial Label: {adv_pred.item()}")

        plt.subplot(1, 3, 3)
        difference = adversarial_image - image
        plt.imshow(difference.detach().cpu().squeeze().numpy(), cmap='gray')
        plt.title(f"Difference")
        plt.show()

visualize_adversarial_examples(model, testloader, device)
```

`np.random.choice(len(testset), num_samples, replace=False)` — Picks 5 unique random indices from 10,000.

`target_label = 5` — Hard-coded target: always try to fool the model into predicting "5". (Note the function says "FGSM_targeted" in the comment but actually calls `FGSM_untargeted` — another copy-paste quirk. With `target_label` passed as `y`, it acts as a targeted attack regardless of function name, because it optimises against the target label.)

`epsilon=0.4` — A strong perturbation (larger than typical) to reliably fool the model.

`adversarial_image.detach()` — Must call `.detach()` before `.numpy()` because `adversarial_image` has a gradient history (it was created with `requires_grad=True`). Detach removes it from the computation graph so numpy can use it.

**Three-panel display per image:**
- Panel 1: Original image + true label
- Panel 2: Adversarial image + what the model predicts
- Panel 3: The difference (perturbation). Looks like faint noise — nearly invisible to humans but enough to fool the model.

---

## Cell 13 — THE KEY FUNCTION: adversarial_training()

```python
def adversarial_training(model, train_loader, optimizer, epsilon, alpha=0.01, num_iter=10, num_epochs=10):
    model.train()
    for epoch in range(num_epochs):
        running_loss = 0.0
        correct, total = 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            adv_images = FGSM_untargeted(model, images, labels, epsilon)

            optimizer.zero_grad()
            outputs = model(adv_images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
        print(f"Epoch {epoch+1}, Loss: {running_loss/len(train_loader):.4f}, Accuracy: {correct/total:.2%}")
```

This is **the most important function in this notebook**. Here is what's different from normal training:

**Standard Training:**
```
for each batch:
    outputs = model(clean_images)  ← train on CLEAN images
    loss = criterion(outputs, labels)
    update weights
```

**Adversarial Training:**
```
for each batch:
    adv_images = FGSM(model, clean_images, ...)  ← ATTACK the clean images first
    outputs = model(adv_images)  ← train on ADVERSARIAL images
    loss = criterion(outputs, labels)  ← still compared against TRUE labels!
    update weights  ← model learns to classify adversarial images correctly
```

`model.train()` — Sets the model to training mode. Activates behaviours like dropout that are off during evaluation. (LeNet-5 here has no dropout, but it's good practice.)

`adv_images = FGSM_untargeted(model, images, labels, epsilon)` — **Before training on the batch, attack it.** This generates adversarial versions of all 128 images.

`outputs = model(adv_images)` — The model sees the attacked images.

`loss = criterion(outputs, labels)` — The loss is still computed against the **true labels**. The model is penalised for being wrong on adversarial images.

`loss.backward(); optimizer.step()` — The model updates its weights to be better at classifying adversarial images correctly.

**Commented-out sections explained:**

```python
# adv_images = untargeted_pgd_attack(...)  ← could use PGD instead of FGSM (stronger attack = stronger defence)
```

```python
# mix = False
# if not mix:
#     outputs = model(images)   ← CLEAN training on odd epochs
# else:
#     outputs = model(adv_images)  ← ADV training on even epochs
# mix = not(mix)
```
This was an experiment: alternate between clean and adversarial training each epoch. Currently disabled — the model trains ONLY on adversarial images.

`alpha=0.01, num_iter=10` — These are PGD parameters in the signature, kept for compatibility with the commented-out PGD version. FGSM doesn't use them.

**The key insight:** By training on adversarial images, the model learns that both the clean image and its nearby adversarial neighbours should all be classified as the same digit. It builds **robustness** into its learned features.

**Analogy:** A student who only studied clean textbook questions fails when the exam uses tricky phrasing. Adversarial training is like practising with deliberately confusing questions — the student learns to recognise the underlying concept regardless of how the question is presented.

---

## Cell 14 — Create a New Model for Adversarial Training

```python
AT_model = LeNet5().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(AT_model.parameters(), lr=0.001)
```

`AT_model = LeNet5().to(device)` — Creates a **brand new** LeNet-5 from scratch. This is important — adversarial training starts from random weights, not from the already-trained `model`. We want a fair comparison: same architecture, different training method.

`criterion = nn.CrossEntropyLoss()` — Same loss function.

`optimizer = optim.Adam(AT_model.parameters(), lr=0.001)` — New optimiser pointing at `AT_model`'s parameters (not the original model).

**Why a new model?** So the adversarially trained model (AT_model) and the standard model (model) can be compared fairly. They start from the same architecture, just trained differently.

---

## Cell 15 — Run Adversarial Training (ε=0.1, 10 epochs)

```python
adversarial_training(AT_model, trainloader, optimizer, 0.1, num_epochs=10)
```

`epsilon=0.1` — Uses FGSM with ε=0.1 to generate training adversarial examples.

**Output:**
```
Epoch 1, Loss: 0.9786, Accuracy: 65.92%
Epoch 2, Loss: 0.3617, Accuracy: 88.08%
...
Epoch 10, Loss: 0.1267, Accuracy: 95.82%
```

**Key observation:** The starting accuracy (65.92%) is much LOWER than standard training (94.84% at epoch 1). **Why?** Because every batch is now adversarially attacked before training — the task is harder. The model learns more slowly but ends up more robust.

Compare epoch 10:
- Standard training: 99.25% on clean training images
- Adversarial training: 95.82% on adversarial training images

The adversarially trained model is slightly less accurate on clean images but significantly more robust against attacks.

**Analogy:** The soldier doing peacetime training (standard) gets a 99% score on peacetime tests. The soldier doing live-fire training (adversarial) gets 95% even under fire — and will perform much better when the actual attack comes.

---

## Cell 16 — Sweep: Train at Multiple Epsilons, Plot Robustness at Each

```python
epsilons = [0, .05, .1, .15, .2, .25, .3, .35, 0.4, .5]

for eps in epsilons:
    adversarial_training(AT_model, trainloader, optimizer, epsilon=eps, num_epochs=5)
    accuracies_AT = []
    for delta in epsilons:
        acc = compute_Adv_accuracy(AT_model, testloader, delta)
        accuracies_AT.append(acc)
    plt.figure(figsize=(5,5))
    plt.plot(epsilons, accuracies_AT, "*-")
    plt.title("Accuracy vs Epsilon")
    plt.xlabel(f"Epsilon = {eps}")
    plt.ylabel("Accuracy")
    plt.show()
```

`for eps in epsilons:` — Outer loop: trains the model with adversarial training at epsilon = 0, 0.05, 0.10, ... 0.5.

`adversarial_training(AT_model, trainloader, optimizer, epsilon=eps, num_epochs=5)` — 5 more epochs of adversarial training at this epsilon level. Note: `AT_model` is the SAME model being continuously updated — it gets progressively more training at increasing epsilon values.

`for delta in epsilons:` — Inner loop: after each training step, tests the model against attacks at ALL epsilon levels.

**What this experiment shows:**
- Training at small ε → good accuracy at small attack strength, poor at large
- Training at larger ε → better accuracy at large attack strength, but might sacrifice clean accuracy
- There's a **trade-off** between clean accuracy and adversarial robustness — this is a fundamental tension in adversarial ML

**Each plot:** Shows the robustness curve of `AT_model` after being trained at that epsilon. You'd expect the curve to shift upward as training epsilon increases.

**Analogy:** Training at ε=0 is like preparing for a light drizzle — you'll be fine in drizzle but soaked in a storm. Training at ε=0.5 is like training for a hurricane — you'll survive the hurricane but might be over-prepared for sunny days.

---

## Cell 17 — Final Experiment: Very Large Epsilon Values

```python
epsilons = [0, 0.5, 1, 1.5, 2, 2.5]
accuracies_AT = []
for eps in epsilons:
    adversarial_training(AT_model, trainloader, optimizer, epsilon=eps, num_epochs=5)
    acc = compute_accuracy(AT_model, testloader)
    accuracies_AT.append(acc)

plt.figure(figsize=(5,5))
plt.plot(epsilons, accuracies_AT, "*-")
plt.title("Accuracy vs Epsilon")
plt.xlabel(f"Epsilon"); plt.ylabel("Accuracy")
plt.show()
```

`epsilons = [0, 0.5, 1, 1.5, 2, 2.5]` — Now using much larger epsilon values (up to 2.5 — way beyond the [0,1] pixel range).

`acc = compute_accuracy(AT_model, testloader)` — This time tests on **CLEAN** images (not adversarial), to see how clean accuracy is affected by training at extreme epsilon.

**What you expect to see:** At very large epsilon, the adversarial images used for training become completely meaningless noise (pixels go far outside [0,1]). Training on pure noise doesn't help the model learn digits → clean accuracy should collapse. This demonstrates there's an **upper limit** to how hard you should make adversarial training.

**Key insight from this experiment:** Too much adversarial training destroys clean accuracy. There's a sweet spot — strong enough to build robustness, not so strong that the model forgets how to classify clean images.

---

## Summary — Key Concepts in This Notebook

| Concept | Code | Meaning |
|---------|------|---------|
| Standard training | `outputs = model(images)` | Train on clean images only |
| Adversarial training | `adv = FGSM(...); outputs = model(adv)` | Train on attacked images |
| FGSM untargeted | `x + ε × sign(∇ₓ loss)` | Push image toward wrong class |
| FGSM targeted | `x − ε × sign(∇ₓ loss)` | Push image toward specific class |
| Robustness curve | accuracy vs epsilon plot | Shows how fast model breaks under attack |
| AT trade-off | 95.82% vs 99.25% | Robust model slightly less accurate on clean data |
| Too-large epsilon | AT at ε=2.5 → clean acc drops | Training on pure noise is harmful |

## The Big Picture — What Adversarial Training Teaches Us

1. **Standard models are fragile.** A 98.76%-accurate model can be fooled by nearly invisible pixel changes.
2. **Adversarial training is the simplest defence.** If you train on what you're afraid of, you become less afraid of it.
3. **There's always a trade-off.** Robustness and clean accuracy compete — you can't fully maximise both.
4. **Epsilon matters.** The right training epsilon depends on the threat you expect. Too small = still vulnerable. Too large = destroys clean accuracy.
5. **More powerful attacks during training = stronger defence.** The commented-out PGD training would give even better robustness than FGSM training (used in papers like Madry et al. 2018).
