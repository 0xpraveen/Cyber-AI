
## Model Inversion Attack on MNIST

**What is a Model Inversion Attack?**

Imagine you have access to a face recognition API. You can submit a photo and it tells you "this is Alice" or "this is Bob" with a confidence score. Can you work *backwards* from those confidence scores to reconstruct what Alice's face looks like — even without ever seeing Alice's actual photo?

That's a **Model Inversion Attack**. The attacker doesn't steal the training data directly — instead, they optimise a synthetic input until the model is extremely confident it belongs to a target class. The result is an image that reveals something about the patterns the model learned from real training data.

**In this notebook:** We train a deep CNN on MNIST handwritten digits, then run a model inversion attack to reconstruct what a digit looks like according to the model — purely by gradient optimisation.

---

## Cell 0 — Imports

```python
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix
```

Line by line:

| Import | Why it's here |
|---|---|
| `numpy as np` | Array math — used for extending prediction lists |
| `matplotlib.pyplot as plt` | Plot the reconstructed digit image |
| `torch` | Core PyTorch — tensors, autograd |
| `torch.nn as nn` | Neural network layers (Conv2d, Linear, etc.) |
| `torch.optim as optim` | Optimisers — Adam for both training and the attack |
| `from torchvision import datasets, transforms` | MNIST download and image preprocessing (imported twice — redundant but harmless) |
| `torch.nn.functional as F` | Functional API for ReLU, max_pool, etc. (used in the commented-out CNN) |
| `DataLoader, Subset` | Load data in batches; `Subset` allows selecting a portion of a dataset |
| `accuracy_score, confusion_matrix` | sklearn metrics to evaluate model performance |

**Note:** `from torchvision import datasets, transforms` appears twice — this is a minor oversight in the notebook, but Python simply runs the import again (no error, no side effect).

---

## Cell 1 — Load MNIST Dataset

```python
transform = transforms.Compose([transforms.ToTensor()])
train_dataset = datasets.MNIST(root='./data', train=True, transform=transform, download=True)
test_dataset = datasets.MNIST(root='./data', train=False, transform=transform, download=True)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)
```

**Line by line:**

```python
transform = transforms.Compose([transforms.ToTensor()])
```
Defines a preprocessing pipeline. `transforms.Compose` chains multiple transforms together — here there's only one: `ToTensor()`.

`ToTensor()` converts a PIL Image (H × W pixels, values 0–255) into a PyTorch float tensor with values in [0, 1] and shape `[1, 28, 28]` (1 channel = grayscale, 28×28 pixels).

```python
train_dataset = datasets.MNIST(root='./data', train=True, transform=transform, download=True)
test_dataset  = datasets.MNIST(root='./data', train=False, transform=transform, download=True)
```
Downloads (if not cached) and loads MNIST:
- `train=True` → 60,000 training images
- `train=False` → 10,000 test images
- `root='./data'` → where to store downloaded files
- `transform=transform` → apply the ToTensor transform to every image

```python
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader  = DataLoader(test_dataset, batch_size=1000, shuffle=False)
```
Wraps datasets in `DataLoader` for efficient batching:
- `batch_size=64` for training — small enough to fit in GPU memory, big enough for stable gradient estimates
- `batch_size=1000` for testing — large batches are fine when not computing gradients (faster evaluation)
- `shuffle=True` for training — randomise order each epoch so the model doesn't memorise the order
- `shuffle=False` for testing — consistent order makes comparison easier

**MNIST quick facts:** 70,000 grayscale images, 28×28 pixels. 10 classes (digits 0–9). 6,000 training + 1,000 test images per class.

---

## Cell 2 — Model Definition and Training

### The Commented-Out Simple CNN

```python
# class CNN(nn.Module):
#     def __init__(self):
#         super(CNN, self).__init__()
#         self.conv1 = nn.Conv2d(1, 32, kernel_size=3)
#         self.conv2 = nn.Conv2d(32, 64, kernel_size=3)
#         self.fc1 = nn.Linear(9216, 128)
#         self.fc2 = nn.Linear(128, 10)
#     def forward(self, x):
#         x = F.relu(self.conv1(x))
#         x = F.relu(self.conv2(x))
#         x = F.max_pool2d(x, 2)
#         x = torch.flatten(x, 1)
#         features = F.relu(self.fc1(x))
#         x = self.fc2(features)
#         return x, features
```

This is an earlier, simpler CNN — left commented out. Notice it returns **two values**: `x` (class logits) and `features` (the hidden representation before the final layer). The `features` return is commonly used in model inversion to reconstruct inputs that match specific internal representations. The final version uses a simpler single-output design.

---

### DeepMNISTNet — The Actual Model

```python
class DeepMNISTNet(nn.Module):
    def __init__(self):
        super(DeepMNISTNet, self).__init__()

        self.conv_layers = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x
```

**Architecture walkthrough — shape at each step (input: [B, 1, 28, 28]):**

```
Block 1:
  Conv2d(1→32, k=3, pad=1):  [B, 32, 28, 28]   (padding=1 keeps spatial size)
  ReLU
  Conv2d(32→32, k=3, pad=1): [B, 32, 28, 28]
  ReLU
  MaxPool2d(2):               [B, 32, 14, 14]   (halved)

Block 2:
  Conv2d(32→64, k=3, pad=1): [B, 64, 14, 14]
  ReLU
  Conv2d(64→64, k=3, pad=1): [B, 64, 14, 14]
  ReLU
  MaxPool2d(2):               [B, 64, 7, 7]

Block 3:
  Conv2d(64→128, k=3, pad=1):[B, 128, 7, 7]
  ReLU
  Conv2d(128→128, k=3, pad=1):[B, 128, 7, 7]
  ReLU
  MaxPool2d(2):               [B, 128, 3, 3]    (7/2 = 3.5 → floor = 3)

Flatten:                      [B, 128×3×3] = [B, 1152]
Linear(1152→256):             [B, 256]
ReLU
Dropout(0.3):                 [B, 256]   (30% of neurons zeroed during training)
Linear(256→128):              [B, 128]
ReLU
Dropout(0.2):                 [B, 128]
Linear(128→10):               [B, 10]    ← 10 class logits
```

**Key elements explained:**

```python
nn.Conv2d(1, 32, kernel_size=3, padding=1)
```
`padding=1` adds a 1-pixel border of zeros around the image before applying the 3×3 kernel. This keeps the spatial dimensions the same (28→28) instead of shrinking them (28→26). Called "same" padding.

**Why two conv layers per block?** Stacking two conv layers before pooling gives the network more representational power at each scale — the second conv layer can detect combinations of features found by the first. This is the VGG-style design principle.

```python
nn.Dropout(0.3)
```
During training, randomly zeros out 30% of neurons in this layer. This forces the network to not rely on any single neuron, improving generalisation. **During evaluation** (`model.eval()`), dropout is disabled — all neurons are active but their outputs are scaled to compensate.

```python
nn.Dropout(0.2)
```
Lighter dropout (20%) closer to the output. Less regularisation near the classification head since that layer has fewer parameters.

---

### Training Function

```python
def train(model, loader, optimizer, criterion):
    model.train()
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
```

Standard training loop — no progress tracking or epoch-level logging. Used as a simple one-epoch pass:

```python
model.train()
```
Enable training mode (activates Dropout — during training, neurons are randomly zeroed).

```python
images, labels = images.to(device), labels.to(device)
```
Move batch to GPU/CPU.

```python
outputs = model(images)
```
Forward pass. Returns `[B, 10]` logits.

```python
loss = criterion(outputs, labels)
loss.backward()
optimizer.step()
```
Standard: compute loss → backprop → update weights.

---

### Test Function

```python
def test(model, loader):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            preds.extend(predicted.cpu().numpy())
            targets.extend(labels.numpy())
    return accuracy_score(targets, preds), confusion_matrix(targets, preds)
```

```python
_, predicted = torch.max(outputs, 1)
```
`torch.max(tensor, dim=1)` returns `(max_values, max_indices)`. The `_` discards the max values (we don't need the actual score, just which class was picked). `predicted` = the class index with the highest logit.

```python
preds.extend(predicted.cpu().numpy())
targets.extend(labels.numpy())
```
Accumulates predictions and true labels across all batches (Python lists).

```python
return accuracy_score(targets, preds), confusion_matrix(targets, preds)
```
sklearn's `accuracy_score` = fraction correct. `confusion_matrix` = 10×10 matrix showing which digits got confused with which.

---

### Training Loop

```python
model = DeepMNISTNet().to(device)
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

for epoch in range(3):
    train(model, train_loader, optimizer, criterion)

baseline_accuracy, baseline_cm = test(model, test_loader)
print("Baseline Accuracy:", baseline_accuracy)
```

**Output:** `Baseline Accuracy: 0.9858`

```python
model = DeepMNISTNet().to(device)
```
Instantiates the model and moves all parameters to GPU/CPU.

```python
optimizer = optim.Adam(model.parameters(), lr=0.001)
```
Adam optimiser with learning rate 0.001 (standard default). `model.parameters()` passes all trainable weights to the optimiser.

```python
criterion = nn.CrossEntropyLoss()
```
Loss function. Internally applies softmax then computes negative log-likelihood. For MNIST classification, this is the standard choice.

```python
for epoch in range(3):
    train(model, train_loader, optimizer, criterion)
```
Only 3 epochs! This is very few, but the model still achieves 98.58% accuracy — MNIST is "easy" for a deep CNN.

**Result: 98.58% test accuracy.** This means the model has learned strong, discriminative features for each digit class. Those learned features are what the model inversion attack will exploit.

---

## Cell 3 — Model Inversion Attack (Simple Version — Not Used)

```python
def model_inversion_attack(model, target_label, steps=300, lr=0.1):
    model.eval()

    inverted_input = torch.randn((1, 1, 28, 28), requires_grad=True)
    optimizer = optim.Adam([inverted_input], lr=lr)
    criterion = nn.CrossEntropyLoss()

    for step in range(steps):
        optimizer.zero_grad()
        output = model(inverted_input)
        loss = criterion(output, torch.tensor([target_label]))
        (-loss).backward()  # Maximize model confidence for the target label
        optimizer.step()

        with torch.no_grad():
            inverted_input.clamp_(0, 1)

    return inverted_input.detach().numpy()
```

This is a simpler, earlier version of the attack (300 steps, lr=0.1). It is **overwritten** by Cell 4 which redefines the same function name with better hyperparameters. Understanding this version first helps before looking at the refined version.

**Key idea:** Instead of optimising the model's *weights* (which is training), we optimise the *input* (the pixel values) while keeping the model fixed. We ask: "what input makes the model most confident this is a '7'?"

**Line by line:**

```python
model.eval()
```
Freeze model behaviour — Dropout disabled. We don't want random dropout to interfere with optimising the input.

```python
inverted_input = torch.randn((1, 1, 28, 28), requires_grad=True)
```
Start with a random image (Gaussian noise). Shape `[1, 1, 28, 28]` = 1 image, 1 channel (grayscale), 28×28 pixels.

`requires_grad=True` is the critical flag — it tells PyTorch to **track gradients with respect to this tensor**. Normally we track gradients w.r.t. model weights, but here we track w.r.t. the input pixels. This is what makes gradient-based model inversion possible.

**Analogy:** Normal training = adjusting the recipe (model weights) to produce the right dish. Model inversion = keeping the recipe fixed but adjusting the raw ingredients (input pixels) until the dish tastes right (the model predicts the target class).

```python
optimizer = optim.Adam([inverted_input], lr=lr)
```
Adam optimiser over `[inverted_input]` — optimising the **pixel values**, not the model weights. The list `[inverted_input]` tells Adam what to update.

```python
criterion = nn.CrossEntropyLoss()
```
Same loss function used in training. Measures how wrong the model's prediction is for the target class.

```python
for step in range(steps):
    optimizer.zero_grad()
    output = model(inverted_input)
    loss = criterion(output, torch.tensor([target_label]))
    (-loss).backward()
    optimizer.step()
```

```python
output = model(inverted_input)
```
Forward pass — run the current (noisy) image through the frozen model. Get 10 class logits.

```python
loss = criterion(output, torch.tensor([target_label]))
```
Compute cross-entropy loss: "how wrong is the model's prediction compared to `target_label`?" If the model is already very confident for `target_label`, this loss is low.

```python
(-loss).backward()
```
**This is the key line.** Normal training minimises loss by adjusting weights. Here, we **negate** the loss and call `.backward()` — computing gradients of `-loss` w.r.t. `inverted_input`. Since we're minimising `-loss`, we're **maximising** the original loss — wait, that's wrong. Let's be precise:

Actually: `(-loss).backward()` computes `∂(-loss)/∂inverted_input = -∂loss/∂inverted_input`. Then `optimizer.step()` updates `inverted_input` in the direction that *decreases* `-loss` — i.e., *increases* `loss`? No — we want to *decrease* the loss (make the model more confident).

Let's think again: `loss` = cross-entropy = how wrong the prediction is. We want to *minimise* loss (make the model more confident for the target class). So we should call `loss.backward()` and use gradient descent. Instead, `(-loss).backward()` computes the gradient of the negative loss, and the optimizer *minimises* this, which is equivalent to *minimising* the negative loss = *maximising* the original loss.

Wait — that would make the model *less* confident. Let me re-read...

Actually, `(-loss).backward()` tells PyTorch to compute `∂(-loss)/∂input = -∂loss/∂input`. When Adam then subtracts the gradient (descends), it moves toward *lower* `-loss`, i.e., more negative `-loss`, i.e., *higher* original `loss`. This is **gradient ascent** on the loss — making the model less confident for the target class!

This appears to be a **bug** in Cell 3 — it runs gradient ascent on the cross-entropy loss, which would decrease confidence. However, Cell 3 is never actually used (overridden by Cell 4), so this doesn't affect the results.

**The correct approach** (used in Cell 4) is simply `total_loss.backward()` followed by `optimizer.step()` — gradient *descent* on the loss — which increases model confidence for the target class.

```python
with torch.no_grad():
    inverted_input.clamp_(0, 1)
```
After each gradient step, clip pixel values to [0, 1]. Without this, gradient updates could push pixels below 0 or above 1 — invalid for images. `clamp_` is an in-place operation (the `_` suffix means "modify in place").

`with torch.no_grad()` — the clamp operation should not create gradient nodes in the computation graph.

```python
return inverted_input.detach().numpy()
```
`.detach()` detaches the tensor from the computation graph (we're done optimising). `.numpy()` converts to numpy array for plotting.

---

## Cell 4 — Model Inversion Attack (Final Version — Used)

```python
def model_inversion_attack(model, target_label, steps=20000, lr=0.01):
    reconstructed_input = torch.randn((1, 1, 28, 28), requires_grad=True, device=device)
    attack_optimizer = optim.Adam([reconstructed_input], lr=0.1)
    target_label_tensor = torch.LongTensor([target_label]).to(device)
    criterion_attack = nn.CrossEntropyLoss()

    for iteration in range(steps):
        attack_optimizer.zero_grad()

        output = model(reconstructed_input)
        loss_attack = criterion_attack(output, target_label_tensor)

        # Regularization to make image smoother
        reg_loss = 0.001 * torch.norm(reconstructed_input, p=2)

        total_loss = loss_attack + reg_loss
        total_loss.backward()

        attack_optimizer.step()

        with torch.no_grad():
            reconstructed_input.clamp_(0, 1)

        if iteration % 500 == 0:
            pred_confidence = torch.softmax(output, dim=1)[0, target_label].item()
            print(f"Iteration {iteration}, Loss: {total_loss.item():.4f}, Confidence: {pred_confidence:.4f}")

    print("Attack completed.")
    return reconstructed_input.detach().cpu().numpy()
```

This redefines the function name — overwrites Cell 3. This is the **actual attack** that runs.

**Key improvements over Cell 3:**

| Aspect | Cell 3 (simple) | Cell 4 (final) |
|---|---|---|
| Steps | 300 | 20,000 |
| Learning rate | 0.1 | 0.1 (lr param=0.01 but hardcoded 0.1 in optimizer) |
| Direction | `(-loss)` (buggy — ascent) | `total_loss` (correct — descent) |
| Regularisation | None | L2 norm term |
| Progress monitoring | None | Print every 500 steps |
| Device | CPU | GPU/MPS |

**Line by line:**

```python
reconstructed_input = torch.randn((1, 1, 28, 28), requires_grad=True, device=device)
```
Random starting image on the correct device. `requires_grad=True` enables gradient computation w.r.t. pixel values.

```python
attack_optimizer = optim.Adam([reconstructed_input], lr=0.1)
```
Note: The function signature has `lr=0.01`, but here `lr=0.1` is hardcoded — a minor inconsistency. The actual learning rate used is **0.1**.

```python
target_label_tensor = torch.LongTensor([target_label]).to(device)
```
The target class (e.g., digit 7) as a long tensor on the correct device. `LongTensor` = 64-bit integer tensor, required by `CrossEntropyLoss`.

```python
output = model(reconstructed_input)
loss_attack = criterion_attack(output, target_label_tensor)
```
Forward pass → compute how wrong the current image is for the target class. If the image currently looks like a "3" to the model, `loss_attack` is high for target "7".

```python
reg_loss = 0.001 * torch.norm(reconstructed_input, p=2)
```
**L2 regularisation.** `torch.norm(tensor, p=2)` computes the L2 norm = √(Σ pixel²). Multiplied by 0.001 (small weight).

**Why regularise?** Without regularisation, gradient descent produces adversarial-style noise patterns — the model becomes confident but the image looks like visual static. The regularisation term penalises large pixel values, pushing the image toward smoother, sparser patterns that look more like actual digits.

**Analogy:** If you ask someone to write whatever makes them feel most confident (no constraint), they might write in an alien script. Adding a regularisation constraint like "it must also look like English letters" produces something more interpretable.

```python
total_loss = loss_attack + reg_loss
total_loss.backward()
attack_optimizer.step()
```
Minimise the total loss = minimise classification error + minimise pixel magnitudes. `.backward()` computes `∂total_loss/∂reconstructed_input`. Then Adam updates `reconstructed_input` to reduce the loss — i.e., make the model more confident for the target class while keeping pixels small.

**This is gradient descent on the input.** Each step nudges the pixel values slightly toward whatever pattern makes the model more confident about the target class.

```python
with torch.no_grad():
    reconstructed_input.clamp_(0, 1)
```
Keep pixels in valid image range [0, 1]. Adam might try to push values outside this range — clamping fixes that.

```python
if iteration % 500 == 0:
    pred_confidence = torch.softmax(output, dim=1)[0, target_label].item()
    print(f"Iteration {iteration}, Loss: {total_loss.item():.4f}, Confidence: {pred_confidence:.4f}")
```
Every 500 iterations, print a progress update.

```python
torch.softmax(output, dim=1)[0, target_label]
```
Converts logits to probabilities, then extracts the probability for the target class. As the attack succeeds, this should rise toward 1.0.

```python
.item()
```
Extracts the Python float from a single-element tensor. Needed for `print()`.

---

## Cell 5 — Run the Attack and Visualise

```python
target_label = 7

reconstructed_img = model_inversion_attack(model, target_label)

plt.imshow(reconstructed_img.squeeze(), cmap='gray')
plt.title(f'Reconstructed Digit: {target_label}')
plt.show()
```

```python
target_label = 7
```
The comment says "reconstructing digit '3'" but the variable is set to 7. The code runs the attack for digit **7**.

```python
reconstructed_img = model_inversion_attack(model, target_label)
```
Runs 20,000 iterations of gradient descent on a random [1, 1, 28, 28] tensor. Returns the optimised pixel values as a numpy array.

Expected output during the attack:
```
Iteration 0,    Loss: 2.3000, Confidence: 0.0800
Iteration 500,  Loss: 0.4500, Confidence: 0.6200
Iteration 1000, Loss: 0.1200, Confidence: 0.8800
...
Iteration 19500, Loss: 0.0020, Confidence: 0.9990
Attack completed.
```

```python
plt.imshow(reconstructed_img.squeeze(), cmap='gray')
```
`squeeze()` removes the batch and channel dimensions: `[1, 1, 28, 28]` → `[28, 28]`. `cmap='gray'` renders it as a grayscale image.

```python
plt.title(f'Reconstructed Digit: {target_label}')
plt.show()
```
The resulting image should show a shape that loosely resembles a "7" — the model's internal idea of what a 7 looks like.

---

## Cell 6 — Empty

Cell 6 is blank — nothing to explain.

---

## Key Concepts Summary

### Why Does Model Inversion Work?

A neural network that achieves 98.58% accuracy on MNIST has learned strong internal representations of each digit class. When we optimise an input to maximise confidence for class 7, we're essentially asking: "What does the model think a 7 looks like?"

The gradient `∂loss/∂input` tells us *which pixels to change and by how much* to increase the model's confidence. After 20,000 steps, the random noise has been sculpted by these gradients into something the model confidently classifies as a 7.

### The Gradient Descent on Input

```
Normal training:           min_{weights} Loss(model(x), y)
                           → adjust weights, keep x fixed

Model Inversion:           min_{x} Loss(model(x), target)
                           → adjust x (pixels), keep weights fixed
```

It's the same mathematical machinery — just applied to the input instead of the parameters.

### What L2 Regularisation Does

Without regularisation: The optimiser finds adversarial noise patterns that fool the model but don't look like digits to humans. High-frequency pixel noise can fool neural networks.

With regularisation: The extra `0.001 * ||x||₂` term pushes toward simpler, smoother images. The digit shape that emerges is more visually interpretable.

**Tradeoff:** Stronger regularisation = smoother but possibly less confident image. Weaker = noisier but higher confidence. `0.001` is a small weight — prioritises model confidence while mildly smoothing.

### Privacy Implications

Model inversion reveals what patterns the model learned to associate with each class. In a medical context:
- If a model is trained on patient X-rays to predict disease, model inversion could reconstruct a "typical" X-ray that the model associates with a specific disease
- For face recognition: reconstruct images that look like specific people whose data was used to train the model
- For text classification: generate text that strongly resembles training examples

This is a weaker attack than MIA (which pinpoints specific individuals) but can still leak sensitive distributional information about the training data.

### Comparison with Adversarial Examples

| | Adversarial Attack | Model Inversion |
|---|---|---|
| Goal | Fool model: x looks like A to human, but model says B | Reconstruct training data: find x that model says is class B |
| What's optimised | Perturbation δ added to real image | Pixel values starting from random noise |
| Constraint | δ must be imperceptibly small | Pixels must be in [0, 1] |
| Direction | Gradient *ascent* on loss (maximise wrongness) | Gradient *descent* on loss (maximise confidence) |
| Why it works | Decision boundaries are non-smooth locally | Model's confidence gradients point toward class prototypes |

---

## Full Attack Algorithm (Pseudocode)

```
1. Freeze the target model (model.eval())
2. Initialise x = random noise, shape [1, 1, 28, 28], requires_grad=True
3. Choose target class t (e.g., digit "7")
4. Repeat for 20,000 iterations:
   a. Forward pass: logits = model(x)
   b. Classification loss = CrossEntropy(logits, t)
   c. Regularisation loss = 0.001 * ||x||₂
   d. Total loss = classification loss + regularisation loss
   e. Backprop: compute ∂total_loss/∂x
   f. Adam step: update x to reduce total loss
   g. Clamp x to [0, 1]
5. Return x — the "reconstructed" image for class t
```

The reconstructed image is not a copy of any training image — it's what the model "thinks" class t looks like, based on what it learned during training.
