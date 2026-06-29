# `mnist_lenet5+Adv.ipynb` — Line-by-Line Beginner Explanation

## What is this file about?

This notebook takes the **LeNet-5 model from Chapter 1** (the classic CNN for handwritten digit recognition) and attacks it using **FGSM** — both untargeted (make it wrong) and targeted (make it predict a specific digit). It's a focused, simpler companion to File 1, applying adversarial attacks specifically to a well-known architecture.

**Real-life analogy:** In File 1, we tested adversarial attacks on two generic security guards. In this file, we test the same attacks on a specific famous guard — LeNet-5 — who everyone knows from the textbooks. The question is: can we fool this "classic" system with invisible tricks?

**Key difference from File 1:**
- Uses LeNet-5 architecture (from Chapter 1's deep learning section)
- Images are **normalised to [-1, 1]** range (not just [0, 1])
- Simpler, cleaner code — good for studying the core concepts without extras
- The `clamp` step is **deliberately commented out** — an interesting design choice explained below

---

## 📦 CELL 0 — Imports

```python
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
```

Same standard imports as Chapter 1's LeNet-5 notebook. `torchvision` is used for loading MNIST. `torch.nn` provides all the layer building blocks. `optim` provides Adam optimiser.

---

## 📊 CELL 1 — Loading MNIST with Normalisation

```python
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

trainset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True)
testset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)
testloader = torch.utils.data.DataLoader(testset, batch_size=64, shuffle=False)
```

`transforms.Compose([...])` — Chains two transformations applied to every image in order.

`transforms.ToTensor()` — Converts image from PIL format to a PyTorch tensor. Pixel values go from **0–255 → 0.0–1.0**.

`transforms.Normalize((0.5,), (0.5,))` — Further normalises the image: subtracts 0.5 (mean) and divides by 0.5 (std) for each pixel. Result: pixels go from **0.0–1.0 → -1.0–1.0**. The tuple `(0.5,)` uses a single value because MNIST is grayscale (1 channel). RGB images would have 3 values.

**Formula:** `normalised = (pixel - 0.5) / 0.5`

**Why normalise?** Neural networks train better when inputs are centred around 0. Without normalisation, all pixels are positive (0–1). With normalisation, they're symmetric around 0 (-1 to +1). This makes the gradients more balanced and training more stable. **Analogy:** Like converting temperatures from Celsius (0–100) to a standardised scale (-50 to +50) so comparisons are easier.

**Important implication for adversarial attacks:** Because images are now in [-1, 1], NOT [0, 1], the `clamp(0, 1)` step from File 1 would be **wrong** here. That's why it's commented out in the attack function (explained later).

`batch_size=64` — Feed 64 images at a time during training.

`shuffle=True` — Randomise training order each epoch.
`shuffle=False` — Keep test order consistent.

---

## 🏗️ CELL 2 — LeNet-5 Architecture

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

This is the **exact same LeNet-5** from Chapter 1's Deep Learning files. No changes. For a complete explanation of each layer, refer to `DL_File1_LeNet5_Explained.md`.

**Quick recap of the architecture flow:**
1. `conv1`: 1 channel → 6 filters, 5×5 kernel, padding=2 → keeps size 28×28
2. `ReLU + AvgPool`: Activation then shrink 28×28 → 14×14
3. `conv2`: 6 → 16 filters, 5×5, no padding → 14×14 → 10×10
4. `ReLU + AvgPool`: Activation then shrink 10×10 → 5×5
5. `Flatten`: 16 × 5 × 5 = **400** values
6. `fc1`: 400 → 120, `fc2`: 120 → 84, `fc3`: 84 → 10 (digit scores)

**Why use LeNet-5 for adversarial testing?** It's a well-understood, classic architecture — making it a clean baseline to show that even "proven" models are vulnerable to adversarial attacks.

---

## 🏋️ CELL 3 — Model Setup and Training

```python
device = torch.device("cuda" if torch.cuda.is_available() else "mps")
model = LeNet5().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

num_epochs = 10
train_loss, train_acc = [], []

def compute_accuracy(loader):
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

`device = torch.device("cuda" if torch.cuda.is_available() else "mps")` — Checks for NVIDIA GPU first, then Apple Silicon GPU, otherwise CPU.

`model = LeNet5().to(device)` — Creates LeNet-5 and moves it to the best available hardware.

`criterion = nn.CrossEntropyLoss()` — The loss function for multi-class classification. Measures how wrong the model's predictions are.

`optimizer = optim.Adam(model.parameters(), lr=0.001)` — Adam optimiser. Updates all learnable weights with learning rate 0.001.

**`compute_accuracy` function:**

`with torch.no_grad():` — Turns off gradient tracking during evaluation (saves memory, speeds up).

`_, predicted = torch.max(outputs, 1)` — Gets the class with the highest score for each image. The `_` discards the actual score value — we only need which class (the index).

`correct += (predicted == labels).sum().item()` — Counts how many predictions match the true labels in this batch.

`return correct / total` — Returns accuracy as a fraction (e.g., 0.9905 = 99.05%).

**Training output (10 epochs):**
```
Epoch 1/10,  Loss: 0.3195, Accuracy: 0.9695
Epoch 5/10,  Loss: 0.0400, Accuracy: 0.9914
Epoch 10/10, Loss: 0.0217, Accuracy: 0.9956
```
The model reaches **99.56% training accuracy** after 10 epochs — very well trained. This makes it a strong baseline to attack.

---

## 📈 CELL 4 — Plotting Training Progress

```python
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(range(1, num_epochs+1), train_loss, marker='o', label='Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(range(1, num_epochs+1), train_acc, marker='o', label='Accuracy')
...
plt.show()
```

Two side-by-side plots:
- **Left**: Training loss over 10 epochs — should decrease (0.32 → 0.02). A falling loss means the model is learning.
- **Right**: Training accuracy over 10 epochs — should rise (96.95% → 99.56%). Rising accuracy = model is getting better.

`marker='o'` — Places a circle dot at each epoch point, making individual data points visible on the line.

**Analogy:** Like a student's weekly test scores — loss is how many mistakes they make (should fall), accuracy is the percentage correct (should rise).

---

## ✅ CELL 5 — Test Accuracy

```python
test_acc = compute_accuracy(testloader)
print(f"Test Accuracy: {test_acc:.4f}")
```

**Output: `Test Accuracy: 0.9905`** — 99.05% on unseen test images. Excellent clean performance.

Note: training accuracy was 99.56% but test is 99.05% — slightly lower is normal (the model hasn't seen test images before). This small gap means the model is NOT overfitting — it generalises well.

---

## 🎲 CELL 6 — Test a Random Digit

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
        test = "The predicted digit is higher than 5."
    else:
        print(f"The predicted digit ({predicted.item()}) is not higher than 5.")
        test = "The predicted digit is not higher than 5."

    plt.imshow(image.cpu().squeeze().numpy(), cmap='gray')
    plt.title(f"Predicted digit: {predicted.item()}, Result: {test}")
    plt.show()

test_digit(model, testloader, device)
```

This is the same `test_digit` function from Chapter 1's exercise — now completed and working.

`random.randint(0, len(testset) - 1)` — Picks a random index from 0 to 9,999.

`image.unsqueeze(0)` — Adds a batch dimension. Model expects shape `(batch, channels, H, W)`. A single image is `(1, 28, 28)` → after unsqueeze: `(1, 1, 28, 28)`.

`image.cpu().squeeze().numpy()` — Moves tensor to CPU → removes batch dimension → converts to NumPy for matplotlib display.

The if/else checks if the predicted digit is greater than 5 (i.e., 6, 7, 8, or 9) — a simple exercise to demonstrate conditional logic on model predictions.

---

## ⚡ CELL 7 — FGSM Untargeted Attack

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

`x.clone().detach().requires_grad_(True)` — Creates a fresh copy of the input image with gradient tracking enabled. `.requires_grad_(True)` is the in-place version of `requires_grad=True`. This is essential — without it, PyTorch won't compute gradients with respect to the pixels.

`nn.CrossEntropyLoss()(output, y)` — Creates the loss function on the fly and immediately applies it. Equivalent to having `criterion = nn.CrossEntropyLoss()` then calling `criterion(output, y)`. Slightly less readable but fine.

`loss.backward()` — Backpropagates — computes the gradient of the loss with respect to every pixel in `x_adv`. After this, `x_adv.grad.data` holds the gradient for each pixel.

`sign_data_grad = x_adv.grad.data.sign()` — Takes only the **sign** of each gradient (+1 or -1). This ensures every pixel is pushed by the same amount ε — making the attack efficient and predictable.

`perturbed_image = x_adv + epsilon * sign_data_grad` — **The FGSM formula**: add ε × sign(gradient) to each pixel. Each pixel shifts by exactly +ε or -ε in the direction that most increases the loss.

**The commented-out line:**
```python
# perturbed_image = torch.clamp(perturbed_image, 0, 1)
```
This is **intentionally commented out**. Because images were normalised to [-1, 1], clamping to [0, 1] would:
1. Be wrong (pixels already go below 0 in the normalised space)
2. Cut off valid perturbations
In a fully normalised setup, you would clamp to [-1, 1] instead, or skip the clamp entirely.

**Real-life analogy:** It's like adjusting the brightness of a photo — you can push it slightly lighter or darker (ε), just enough to confuse a facial recognition system, while still looking like the same photo to a human.

---

## 📊 CELL 8 — Adversarial Accuracy Function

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

`images_adv = FGSM_untargeted(model, images, labels, epsilon)` — Generates adversarial versions of the entire batch before evaluating.

Note the split between gradient computation (inside `FGSM_untargeted`, no `no_grad`) and evaluation (inside `with torch.no_grad()`). This is important — generating adversarial examples requires gradients, but evaluating the result does not.

`correct += (predicted == labels).sum().item()` — Counts correct predictions on the **adversarial** images. A lower number here = a more effective attack.

---

## 📈 CELL 9 — Accuracy vs Epsilon Plot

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
plt.xlabel("Epsilon")
plt.ylabel("Accuracy")
plt.show()
```

`epsilons = [0, .05, .1, .15, .2, .25, .3]` — Seven values of ε to test. ε=0 = no attack (clean accuracy). Each step makes the attack stronger.

`for eps in epsilons:` — Runs `compute_Adv_accuracy` for each ε and stores the result.

`plt.plot(epsilons, accuracies, "*-")` — Plots the accuracy curve. `"*-"` = star markers connected by a line.

`plt.yticks(np.arange(0, 1.1, step=0.1))` — Y-axis tick marks every 0.1 (0%, 10%, 20%, ... 100%).

`plt.xticks(np.arange(0, .31, step=0.05))` — X-axis tick marks every 0.05.

**What the graph shows:** A falling curve. Starting at ~99% (clean), dropping sharply as ε increases. At ε=0.3, accuracy is very low — the model is effectively fooled by invisible perturbations.

**Real-life analogy:** Like testing how bright a light needs to be before it blinds a camera. At low brightness (small ε) the camera still works fine. As brightness increases (larger ε), accuracy drops — even though the perturbation remains "invisible" to human eyes.

---

## 🎯 CELL 10 — FGSM Targeted Attack

```python
def FGSM_targeted(model, x, y, epsilon=0.1):
    x_adv = x.clone().detach().requires_grad_(True)
    output = model(x_adv)
    loss = nn.CrossEntropyLoss()(output, y)
    model.zero_grad()
    loss.backward()
    x_adv = x_adv - epsilon * x_adv.grad.sign()  # Note: MINUS sign!
    # x_adv = torch.clamp(x_adv, 0, 1)
    return x_adv
```

Identical structure to `FGSM_untargeted` but with one critical difference:

`x_adv = x_adv - epsilon * x_adv.grad.sign()` — **MINUS** sign instead of plus.

**Why minus?**
- In `FGSM_untargeted`, we pass `y = true_labels` and **add** the gradient → loss for true class goes UP → model becomes less confident in the correct answer → gets it wrong.
- In `FGSM_targeted`, we pass `y = target_labels` (a specific wrong class we want) and **subtract** the gradient → loss for the target class goes DOWN → model becomes more confident in the target class → predicts what we want.

**Real-life analogy:** 
- Untargeted: Smudging a signature so a scanner rejects it (just make it wrong).
- Targeted: Carefully modifying a signature so a scanner thinks it belongs to a specific other person (make it wrong in a specific way).

---

## 🖼️ CELL 11 — Visualising Adversarial Examples

```python
def visualize_adversarial_examples(model, testloader, device, num_samples=5):
    indices = np.random.choice(len(testset), num_samples, replace=False)
    for i in indices:
        image, label = testset[i]
        image = image.unsqueeze(0).to(device)
        label = torch.tensor([label]).to(device)

        target_label = 5
        target_label = torch.tensor([target_label]).to(device)

        adversarial_image = FGSM_targeted(model, image, target_label, 0.4)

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

        difference = adversarial_image - image
        plt.subplot(1, 3, 3)
        plt.imshow(difference.detach().cpu().squeeze().numpy(), cmap='gray')
        plt.title(f"Difference")

        plt.show()

visualize_adversarial_examples(model, testloader, device)
```

`np.random.choice(len(testset), num_samples, replace=False)` — Picks 5 unique random indices from the 10,000 test images. `replace=False` = no repeats.

`target_label = 5` — ALL adversarial examples are pushed toward class "5" (the digit five), regardless of their true label. This is a hardcoded targeted attack.

`adversarial_image = FGSM_targeted(model, image, target_label, 0.4)` — ε=0.4 — a larger perturbation than the untargeted attack. Targeted attacks often need a bigger ε because forcing a specific wrong answer is harder than just causing any error.

**Three plots per image:**

`plt.subplot(1, 3, 1)` — **Original image** with its true label.

`plt.subplot(1, 3, 2)` — **Adversarial image** with what the model now predicts (should say "5").

`difference = adversarial_image - image` → `plt.subplot(1, 3, 3)` — **The difference** (perturbation): what was actually added to the original image. This should look like mostly noise — humans can't recognise any meaningful pattern in it, yet it's enough to fool the model.

`adversarial_image.detach()` — Must call `.detach()` before `.cpu().numpy()` because `adversarial_image` still has gradient tracking attached (from `FGSM_targeted`). Detaching removes the gradient connection so NumPy can work with it.

**Analogy:** Like showing three frames:
1. The real passport photo
2. The tampered passport photo (looks almost identical)
3. Only the changes — which look like random noise but are carefully engineered

---

## 🎯 Summary — What You Learned in This File

| Concept | Code | What It Means |
|---------|------|---------------|
| Normalise to [-1,1] | `Normalize((0.5,), (0.5,))` | Pixels shifted to be symmetric around 0 |
| Why no clamp | `# clamp commented out` | Clamp [0,1] is wrong when images are in [-1,1] |
| FGSM untargeted | `x + ε × sign(∇L_true)` | Make the model wrong about anything |
| FGSM targeted | `x - ε × sign(∇L_target)` | Make the model predict a specific class |
| `requires_grad_(True)` | Enable gradient on input | Key to computing how pixels affect loss |
| `.detach()` before numpy | Remove gradient connection | Required to convert tensor to NumPy |
| Accuracy vs ε curve | Loop over ε values | Shows how attack strength grows with budget |

**Key numbers from this notebook:**
- Clean training accuracy: **99.56%**
- Clean test accuracy: **99.05%**
- Targeted attack ε used: **0.4** (larger budget needed to force specific class)
- Target class: always **digit 5**

**Key difference from File 1:** This file uses **normalised images** ([-1,1]) while File 1 used raw images ([0,1]). This affects whether you should clamp — and the author correctly left clamping commented out for the normalised case.
