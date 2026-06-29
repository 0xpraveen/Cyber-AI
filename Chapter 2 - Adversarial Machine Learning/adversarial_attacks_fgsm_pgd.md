#  `adversarial_attacks_fgsm_pgd.ipynb` — Line-by-Line Beginner Explanation

## What is this file about?

This notebook introduces **adversarial attacks** — a technique where an attacker makes tiny, invisible changes to an image (or any input) that **trick a trained AI model** into making the wrong prediction.

**Real-life analogy:** Imagine a stop sign that looks perfectly normal to any human, but has a few barely-visible stickers placed on it. A self-driving car's AI sees those stickers and thinks the sign says "Speed Limit 45" instead of "Stop." The car drives through the intersection at full speed. That's an adversarial attack — invisible to humans, deadly to AI.

This notebook implements two famous attacks:
- **FGSM** (Fast Gradient Sign Method) — a single-step attack (fast but weaker)
- **PGD** (Projected Gradient Descent) — an iterative attack (slower but much stronger)

---

## 📦 CELL 2 — Setup and Imports

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

torch.manual_seed(42)
np.random.seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'mps')
print(f"Using device: {device}")
```

`import torch.nn.functional as F` — Provides functions like `F.relu()`, `F.cross_entropy()`, `F.softmax()`. Unlike `nn.Module` (class-based layers), these are standalone functions.

`from tqdm import tqdm` — A progress bar library. Wrapping a loop with `tqdm(...)` shows a live progress bar. **Analogy:** Like a download bar that shows "3 of 7 complete."

`torch.manual_seed(42)` — Sets PyTorch's random seed so results are reproducible.

`device = torch.device('cuda' if torch.cuda.is_available() else 'mps')` — Selects the best available hardware. `cuda` = NVIDIA GPU; `mps` = Apple Silicon GPU (Mac). Output shows `mps`, meaning this ran on a Mac.

---

## 📊 CELLS 4–5 — Loading Two Datasets

### MNIST (Cell 4)
```python
mnist_transform = transforms.Compose([transforms.ToTensor()])
mnist_train = datasets.MNIST(root='./data', train=True, download=True, transform=mnist_transform)
mnist_test = datasets.MNIST(root='./data', train=False, download=True, transform=mnist_transform)
mnist_train_loader = DataLoader(mnist_train, batch_size=128, shuffle=True)
mnist_test_loader = DataLoader(mnist_test, batch_size=128, shuffle=False)
```

`transforms.Compose([transforms.ToTensor()])` — A pipeline of transforms applied to each image. Here just `ToTensor()` — converts image to a tensor with values 0.0–1.0 (NOT normalised to mean/std like in Chapter 1). This matters because FGSM works directly in the [0,1] pixel space.

`batch_size=128` — Larger batch than before (64 in Chapter 1). Faster training.

**MNIST:** 60,000 training + 10,000 test images. 28×28 grayscale. 10 digit classes.

### CIFAR-10 (Cell 5)
```python
cifar_train = datasets.CIFAR10(root='./data', train=True, download=True, transform=cifar_transform)
cifar_classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
```

**CIFAR-10:** 50,000 training + 10,000 test. 32×32 **colour (RGB)** images. 10 object classes. Much harder than MNIST — real-world images with complex patterns.

`cifar_classes` — A tuple naming the 10 classes. Used later to display human-readable predictions.

---

## 🏗️ CELL 7 — Model Architectures

### MNISTModel

```python
class MNISTModel(nn.Module):
    def __init__(self):
        super(MNISTModel, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout2 = nn.Dropout(0.1)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        return x
```

`nn.Conv2d(1, 32, 3, 1)` — Conv layer: 1 input channel (grayscale) → 32 filters, 3×3 kernel, stride 1. After this: 28×28 → 26×26 (kernel shrinks edges).

`nn.Conv2d(32, 64, 3, 1)` — Second conv: 32 → 64 filters. After this: 26×26 → 24×24.

`F.max_pool2d(x, 2)` — Max pooling with size 2: 24×24 → 12×12. Takes the maximum value in each 2×2 block.

`torch.flatten(x, 1)` — Flattens from dimension 1 onwards. 64 filters × 12×12 = **9,216** values per image.

`nn.Linear(9216, 128)` — First fully connected: 9,216 → 128.

`nn.Dropout(0.1)` — 10% dropout — randomly zeroes 10% of neurons during training to prevent overfitting.

`nn.Linear(128, 10)` — Output: 128 → 10 class scores.

`F.relu(x)` — Applied after convolutions — activation function that sets negatives to 0. Used as a standalone function here (equivalent to `nn.ReLU()`).

### CIFAR10Model

```python
class CIFAR10Model(nn.Module):
    def __init__(self):
        self.conv1 = nn.Conv2d(3, 64, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 128, 3, padding=1)
        self.bn4 = nn.BatchNorm2d(128)
        self.fc1 = nn.Linear(128 * 8 * 8, 256)
        self.fc2 = nn.Linear(256, 10)
        self.dropout = nn.Dropout(0.5)
```

`nn.Conv2d(3, 64, 3, padding=1)` — RGB input (3 channels) → 64 filters. `padding=1` keeps spatial size (32×32 stays 32×32).

`nn.BatchNorm2d(64)` — **Batch Normalisation**: normalises the output of each conv layer across the batch. This stabilises training and allows higher learning rates. **Analogy:** Like standardising test scores so all subjects have mean 0 and std 1 — removes unfair advantages of different scales.

Four conv layers (64→64→128→128) with two max-pool layers: 32×32 → 16×16 → 8×8. Then `128 × 8 × 8 = 8,192` → fc1 (256) → fc2 (10).

`nn.Dropout(0.5)` — 50% dropout — more aggressive regularisation for harder CIFAR-10 dataset.

---

## 🏋️ CELL 9 — Training Function

```python
def train_model(model, train_loader, test_loader, epochs=10, lr=0.001):
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    history = {'train_loss': [], 'test_acc': []}
    
    for epoch in range(epochs):
        model.train()
        for images, labels in tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}', leave=False):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        # Evaluate accuracy
        model.eval()
        with torch.no_grad():
            ...
```

Standard training loop (same pattern as Chapter 1). Key additions:
- `tqdm(train_loader, desc=..., leave=False)` — Progress bar for each epoch that disappears after completion.
- `history` dictionary — Records training loss and test accuracy every epoch for later plotting.

**MNIST results (5 epochs):**
```
Epoch 1: Loss = 0.2156, Test Accuracy = 98.39%
Epoch 5: Loss = 0.0195, Test Accuracy = 98.91%
```

**CIFAR-10 results (15 epochs):**
```
Epoch 1:  Loss = 1.6906, Test Accuracy = 46.07%
Epoch 15: Loss = 0.5012, Test Accuracy = 78.00%
```

CIFAR-10 is much harder — even after 15 epochs it only reaches 78% (vs MNIST's 99%). These trained models are now our **targets to attack**.

---

## 🧮 CELL 12 — Mathematical Foundation (Key Concept!)

This markdown cell explains the core idea. Read it carefully:

**Normal training:** Find parameters θ that MINIMISE loss:
$$\theta \leftarrow \theta - \alpha \nabla_\theta L$$

**Adversarial attack:** Find input perturbation that MAXIMISES loss:
$$x_{adv} \leftarrow x + \alpha \nabla_x L$$

**The key insight:** We use the SAME gradient mechanism as training, but:
- Instead of updating the **model weights**, we update the **input image**.
- Instead of going downhill (minimising), we go **uphill (maximising)** the loss.

**Real-life analogy:** Normally, a student studies to improve their grade (reduce errors). An adversarial attacker does the opposite — they craft exam answers specifically designed to exploit the marking scheme's weaknesses, even though they look like genuine answers.

---

## ⚡ CELL 14 — FGSM Attack Implementation

```python
def fgsm_attack(model, images, labels, epsilon):
    images = images.clone().detach().to(device)
    labels = labels.clone().detach().to(device)
    images.requires_grad = True

    outputs = model(images)
    loss = F.cross_entropy(outputs, labels)

    model.zero_grad()
    loss.backward()

    gradient_sign = images.grad.data.sign()

    adversarial_images = images + epsilon * gradient_sign

    adversarial_images = torch.clamp(adversarial_images, 0, 1)

    return adversarial_images.detach()
```

`images.clone().detach()` — Makes a **fresh copy** of the images, breaking any connection to the computation graph. `detach()` removes gradient history.

`images.requires_grad = True` — Tells PyTorch to **track gradients with respect to the input image** (normally only done for model parameters). This is the key that makes adversarial attacks possible.

`outputs = model(images)` — Forward pass: get the model's predictions.

`loss = F.cross_entropy(outputs, labels)` — Calculate how wrong the model is on the correct labels.

`model.zero_grad()` — Clear any existing gradients from the model's parameters (we don't want to mix those up).

`loss.backward()` — Backpropagate — but crucially, because `images.requires_grad = True`, the gradient flows all the way back to the **input pixels**. `images.grad` now contains ∂Loss/∂pixel for every pixel.

`gradient_sign = images.grad.data.sign()` — Takes only the **sign** (+1 or -1) of each gradient. This is the key FGSM simplification — instead of using the full gradient magnitude, just use which direction is uphill for each pixel.

`adversarial_images = images + epsilon * gradient_sign` — **The FGSM formula:** add ε × sign(gradient) to each pixel. Every pixel shifts slightly in the direction that increases the loss.
- If ε = 0.15, each pixel shifts by exactly ±0.15 (about 15% of the pixel range).
- The shift is **imperceptibly small** to humans but enough to fool the model.

`torch.clamp(adversarial_images, 0, 1)` — Clips pixel values to the valid range [0,1]. Some pixels might go above 1 or below 0 after adding the perturbation — this fixes that.

**Real-life analogy:** Imagine a forger who knows which ink colours a bank's scanner is sensitive to. They add tiny amounts of those specific colours to a banknote — invisible to the human eye but enough to fool the scanner into thinking it's genuine (or fake).

---

## 🔁 CELL 20 — PGD Attack Implementation

```python
def pgd_attack(model, images, labels, epsilon, alpha, num_steps, random_start=True):
    images = images.clone().detach().to(device)
    labels = labels.clone().detach().to(device)

    if random_start:
        adv_images = images + torch.empty_like(images).uniform_(-epsilon, epsilon)
        adv_images = torch.clamp(adv_images, 0, 1)
    else:
        adv_images = images.clone()

    for _ in range(num_steps):
        adv_images.requires_grad = True
        outputs = model(adv_images)
        loss = F.cross_entropy(outputs, labels)
        model.zero_grad()
        loss.backward()

        gradient_sign = adv_images.grad.data.sign()
        adv_images = adv_images.detach() + alpha * gradient_sign

        perturbation = torch.clamp(adv_images - images, -epsilon, epsilon)
        adv_images = torch.clamp(images + perturbation, 0, 1)

    return adv_images.detach()
```

**Why is PGD stronger than FGSM?** FGSM takes ONE big step. PGD takes MANY small steps, each recalculating the gradient. Like finding the lowest valley: FGSM is one big jump (may overshoot), PGD is many careful steps (more precise).

`random_start=True` — Instead of starting from the original image, **start from a random point within the ε-ball**. This helps escape suboptimal attack solutions. **Analogy:** Instead of always starting your search at the front door, start from a random room — you might find a better path.

`torch.empty_like(images).uniform_(-epsilon, epsilon)` — Creates a random perturbation between -ε and +ε for every pixel.

**The PGD loop:**
1. `adv_images.requires_grad = True` — Enable gradient tracking on the current adversarial image.
2. Forward pass + loss calculation.
3. Backpropagate to get gradient on pixels.
4. `adv_images = adv_images.detach() + alpha * gradient_sign` — Take a small step (`alpha`, not `epsilon`) in the gradient direction. `alpha` is much smaller than `epsilon`.
5. `perturbation = torch.clamp(adv_images - images, -epsilon, epsilon)` — **Projection**: ensure the total perturbation (vs. original) never exceeds ε. This keeps the adversarial image within the "budget." **Analogy:** Like a bouncer checking you haven't wandered too far from the allowed area — project you back inside if you have.
6. `adv_images = torch.clamp(images + perturbation, 0, 1)` — Apply the clipped perturbation to the **original** image and clip to valid range.

**Key difference from FGSM:**
- FGSM: one step of size ε
- PGD: many steps of size α, always staying within ε of the original

---

## 📊 CELL 27–30 — Robustness Evaluation

```python
def evaluate_robustness(model, test_loader, attack_fn, epsilon_values, attack_name, num_batches=None):
    ...
    for epsilon in tqdm(epsilon_values, desc=f'Evaluating {attack_name}'):
        # Generate adversarial examples and measure accuracy
```

Tests both attacks across a range of ε values to build **robustness curves**.

**MNIST FGSM results:**
| ε | Robust Accuracy |
|---|----------------|
| 0.00 | 98.32% (clean) |
| 0.05 | 94.65% |
| 0.10 | 83.55% |
| 0.15 | 62.93% |
| 0.20 | 35.94% |
| 0.25 | 18.20% |
| 0.30 | 11.29% |

**MNIST PGD results:**
| ε | Robust Accuracy |
|---|----------------|
| 0.00 | 98.32% (clean) |
| 0.10 | 72.50% |
| 0.15 | 21.25% |
| 0.20 | 0.70% |
| 0.25 | 0.00% ← completely broken! |
| 0.30 | 0.00% |

**Key observation:** PGD is dramatically stronger than FGSM at the same ε. At ε=0.20, FGSM still lets the model get 35.94% right, but PGD reduces accuracy to just 0.70%!

**CIFAR-10 PGD results** — Even more vulnerable:
| ε | Robust Accuracy |
|---|----------------|
| 0.0000 | 78.48% (clean) |
| 2/255 | 12.89% |
| 4/255 | 0.66% |
| 8/255 | 0.00% ← totally fooled with nearly invisible changes! |

---

## 🎯 CELL 38 — Targeted Attacks

```python
def targeted_fgsm_attack(model, images, target_labels, epsilon):
    ...
    loss = F.cross_entropy(outputs, target_labels)
    ...
    adversarial_images = images - epsilon * gradient_sign  # Note: MINUS sign!
```

**Untargeted attack:** Make the model predict ANYTHING wrong.
**Targeted attack:** Make the model predict a SPECIFIC wrong class (e.g., always predict "7").

The key change: **subtract** instead of add the gradient. Why?
- Normal FGSM: `x + ε·sign(∇L)` → moves **away** from the true class (loss goes up).
- Targeted FGSM: `x - ε·sign(∇L_target)` → moves **toward** the target class (loss for target goes down).

**Real-life cybersecurity example:**
- **Face recognition bypass**: Make a photo of Person A be classified as Person B (an authorised employee) — gets through the security door.
- **Malware evasion**: Make a malicious file be classified as "safe" by the AI antivirus.
- **Network intrusion**: Make attack traffic look like normal traffic to an AI firewall.

**Targeted PGD results on MNIST (target class = 7):**
| ε | Success Rate |
|---|-------------|
| 0.05 | 0.70% |
| 0.15 | 28.89% |
| 0.20 | 80.68% |
| 0.25 | 98.52% |
| 0.30 | 99.74% |

At ε=0.30, PGD can make 99.74% of images be classified as "7" — with changes invisible to the naked eye.

---

## 🎯 Summary — Key Concepts

| Concept | What It Means | Analogy |
|---------|---------------|---------|
| Adversarial example | Image + tiny invisible perturbation that fools model | Stop sign with barely-visible stickers |
| ε (epsilon) | Maximum allowed perturbation per pixel | The "budget" for how much you can change |
| FGSM | One-step attack using gradient sign | One big jump in the uphill direction |
| PGD | Multi-step attack with projection | Many careful steps, always staying in budget |
| Targeted attack | Force model to predict a SPECIFIC wrong class | Make the scanner think you're an authorised person |
| `requires_grad=True` on input | Track gradients of loss w.r.t. pixel values | The key that makes adversarial attacks possible |
| Projection | Clip total perturbation to stay within ε | Bouncer keeping you in the allowed zone |

**Key numbers from this notebook:**
- MNIST clean accuracy: **98.91%**
- MNIST under PGD (ε=0.25): **0.00%** — completely broken
- CIFAR-10 clean accuracy: **78%**
- CIFAR-10 under PGD (ε=8/255): **0.00%** — completely broken
- Targeted PGD success at ε=0.25: **98.52%**

**The core lesson:** Standard neural networks are extremely fragile to adversarial perturbations. A model that achieves 99% clean accuracy can be reduced to random guessing with pixel-level changes invisible to humans. This is why adversarial robustness is a critical topic in AI security.
