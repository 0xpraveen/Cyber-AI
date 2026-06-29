# `Adversarial_Training_Vanilla_TRADES.ipynb` — Line-by-Line Beginner Explanation

## What is this file about?

This notebook compares **two adversarial training methods** on both MNIST and CIFAR-10:

1. **Vanilla Adversarial Training (Madry et al., 2018)** — train ONLY on PGD-attacked images using standard cross-entropy loss.
2. **TRADES (Zhang et al., 2019)** — a smarter approach that splits the training loss into two parts: a "stay accurate on clean images" term PLUS a "make predictions smooth near the boundary" term.

The central experiment sweeps the **training epsilon budget (ε_train)** — how strong the attack during training is — to demonstrate the **Utility–Robustness Tradeoff**: as you make the model more robust, its clean accuracy decreases. The notebook proves this tradeoff is real and measurable.

**Real-life analogy:** Think of two types of martial arts training:
- **Vanilla AT** = Only train by sparring with tough opponents. You get great at fighting but might lose some precision for dancing/coordination.
- **TRADES** = Spar with tough opponents (robustness) PLUS maintain your regular form drills (clean accuracy). You balance both.
- **The tradeoff** = The harder your sparring partners, the better you fight — but the more you sacrifice your elegant form. There's always a cost.

---

## The Math (Plain English Version)

### Vanilla Adversarial Training Formula:
$$\min_\theta \; \mathbb{E} \left[ \max_{\delta \in \mathcal{S}} \mathcal{L}(f_\theta(x + \delta), y) \right]$$

In plain English:
- **Inner max**: Find the worst-case perturbation δ (up to size ε) that maximises the loss → this generates the adversarial example.
- **Outer min**: Update the model weights θ to minimise that worst-case loss → this trains the model to handle the attack.
- It's a **min-max game**: the attacker tries to fool the model, the defender updates to not be fooled.

### TRADES Formula:
$$\min_\theta \; \mathbb{E} \left[ \mathcal{L}(f_\theta(x), y) + \beta \cdot \max_{\delta \in \mathcal{S}} \text{KL}(f_\theta(x) \| f_\theta(x + \delta)) \right]$$

In plain English:
- **Term 1**: `L(f(x), y)` — standard cross-entropy on CLEAN images. Forces the model to still classify clean images correctly.
- **Term 2**: `β × KL(...)` — KL divergence between clean and adversarial predictions. Forces the model's predictions to be CONSISTENT near the image (clean and adversarial images → similar predictions).
- **β** is the tuning knob: high β = prioritise robustness; low β = prioritise clean accuracy.

**KL Divergence explained:** KL divergence measures how different two probability distributions are. If the model predicts [0.95, 0.03, 0.02] for a clean image and [0.02, 0.93, 0.05] for the adversarial version, the KL is huge. Training minimises this KL → the model predicts similarly for clean and adversarial inputs.

---

## Cell 0 — Markdown: Overview

This is a markdown explanation cell (not Python code). It describes the notebook goals and the math above. No code to explain.

---

## Cell 2 — Imports

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams.update({'font.size': 12, 'figure.figsize': (10, 6)})
import time
import copy
from collections import defaultdict

device = torch.device('cuda' if torch.cuda.is_available() else 'mps')
print(f"Using device: {device}")
```

`import torch.nn.functional as F` — Provides functions (not classes) for neural network operations like `F.cross_entropy`, `F.kl_div`, `F.relu`, `F.softmax`, `F.log_softmax`. These are stateless — you call them directly without creating a layer object.

`matplotlib.rcParams.update({'font.size': 12, 'figure.figsize': (10, 6)})` — Sets global default font size and figure size for ALL plots in the notebook. `rcParams` = "runtime configuration parameters" — like changing the default settings of matplotlib.

`import time` — For timing how long training takes (`time.time()` gives current timestamp in seconds).

`import copy` — For deep-copying models (making an independent clone). Used when you need to save a model's current state without affecting the original.

`from collections import defaultdict` — A dictionary that automatically provides a default value for missing keys. Not heavily used here but imported for convenience.

`device = torch.device('cuda' if torch.cuda.is_available() else 'mps')` — Picks GPU if available, otherwise Apple Silicon GPU. **Output: `Using device: mps`** — this was run on a Mac.

---

## Cell 4 — Data Loading: MNIST + CIFAR-10

```python
# MNIST
transform_mnist = transforms.Compose([transforms.ToTensor()])
mnist_train = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform_mnist)
mnist_test  = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform_mnist)
mnist_train_loader = DataLoader(mnist_train, batch_size=128, shuffle=True, num_workers=2)
mnist_test_loader  = DataLoader(mnist_test,  batch_size=256, shuffle=False, num_workers=2)

# CIFAR-10
transform_cifar_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
])
transform_cifar_test = transforms.Compose([transforms.ToTensor()])

cifar_train = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_cifar_train)
cifar_test  = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_cifar_test)
cifar_train_loader = DataLoader(cifar_train, batch_size=128, shuffle=True, num_workers=2)
cifar_test_loader  = DataLoader(cifar_test,  batch_size=256, shuffle=False, num_workers=2)
```

**MNIST loading** — Same as previous files: `ToTensor()` scales pixels to [0, 1]. 60,000 train / 10,000 test.

**CIFAR-10 loading — NEW features in the train transform:**

`transforms.RandomCrop(32, padding=4)` — First pads the 32×32 image with 4 pixels of zeros on each side (making it 40×40), then randomly crops a 32×32 region. This means the object can be slightly shifted left, right, up, or down. **Why?** Data augmentation — it teaches the model that a slightly shifted image is the same object. Prevents the model from relying on exact pixel position.

`transforms.RandomHorizontalFlip()` — Randomly mirrors the image left-right (50% chance). A cat facing left is still a cat. **Why?** More data augmentation — doubles the effective variety of training data.

> **Key distinction:** These augmentations are ONLY on the TRAINING set (`transform_cifar_train`). The test transform (`transform_cifar_test`) is just `ToTensor()` — no augmentation. We want consistent evaluation, but varied training.

**CIFAR-10 stats:** 50,000 train / 10,000 test. 32×32 colour images. 10 classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.

**Analogy:** RandomCrop is like practising with the exam question printed slightly off-centre. RandomHorizontalFlip is like studying a diagram from both left and right perspectives. Together they make the model more general.

---

## Cell 6 — Model Architectures: MNISTNet and ResNet18Small

### MNISTNet — Compact CNN for MNIST

```python
class MNISTNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool  = nn.MaxPool2d(2, 2)
        self.fc1   = nn.Linear(128 * 3 * 3, 256)
        self.fc2   = nn.Linear(256, 10)
        self.drop  = nn.Dropout(0.25)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))  # 28→14
        x = self.pool(F.relu(self.conv2(x)))  # 14→7
        x = self.pool(F.relu(self.conv3(x)))  # 7→3
        x = x.view(x.size(0), -1)
        x = self.drop(F.relu(self.fc1(x)))
        return self.fc2(x)
```

This is a DIFFERENT architecture from LeNet-5 (Files 2 & 3). This one has **3 conv layers with MaxPooling** instead of 2 with AvgPooling.

| Layer | Operation | Output shape |
|-------|-----------|--------------|
| conv1 | 1→32 maps, 3×3, pad=1 | 32×28×28 |
| MaxPool | 2×2 | 32×14×14 |
| conv2 | 32→64 maps, 3×3, pad=1 | 64×14×14 |
| MaxPool | 2×2 | 64×7×7 |
| conv3 | 64→128 maps, 3×3, pad=1 | 128×7×7 |
| MaxPool | 2×2 | 128×3×3 (rounds down) |
| flatten | — | 128×3×3 = 1152 |
| fc1 + dropout | 1152→256 | 256 |
| fc2 | 256→10 | 10 |

`nn.Conv2d(1, 32, 3, padding=1)` — 1 input channel (grayscale), 32 output feature maps, 3×3 kernel. `padding=1` keeps the spatial size the same after convolution.

`nn.MaxPool2d(2, 2)` — Takes the MAXIMUM value in each 2×2 block. Halves width and height. Compared to AvgPooling (used in LeNet-5), MaxPooling keeps the most prominent features and is generally preferred in modern networks.

`nn.Dropout(0.25)` — During training, randomly sets 25% of neuron outputs to zero. Prevents the model from relying too heavily on any individual neuron. **Analogy:** Like covering random words in study notes — forces you to understand the concept, not memorise specific words. During evaluation (`model.eval()`), dropout is turned off automatically.

`self.drop(F.relu(self.fc1(x)))` — Apply fc1 → ReLU → Dropout (in that order).

`F.relu(...)` — Same as `nn.ReLU()` but used as a function. No learnable parameters — just clips negatives to 0.

**Output: `MNISTNet parameters: 390,410`** — ~390K parameters. Much larger than LeNet-5 (~60K params).

---

### ResNet18Small — For CIFAR-10

This is the most complex architecture in this course. It uses **residual connections (skip connections)** — the key innovation from ResNet (He et al., 2015).

#### BasicBlock — The Building Block of ResNet

```python
class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)   # ← THE KEY: add the input back
        return F.relu(out)
```

`self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)` — First conv layer. `bias=False` because BatchNorm (below) has its own bias term — no need for an extra one.

`self.bn1 = nn.BatchNorm2d(planes)` — **BatchNorm**: normalises the output of conv1 so values have mean ≈ 0 and std ≈ 1 across each batch. This stabilises training dramatically — gradients don't vanish or explode as easily. **Analogy:** Like standardising test scores to a 0-100 scale before averaging them — makes comparison fair.

`self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)` — Second conv layer (same number of input and output channels).

**The shortcut connection:**
```python
self.shortcut = nn.Sequential()  # Default: identity (do nothing)
if stride != 1 or in_planes != planes:
    self.shortcut = nn.Sequential(
        nn.Conv2d(in_planes, planes, 1, stride=stride, bias=False),  # 1×1 conv to match dimensions
        nn.BatchNorm2d(planes)
    )
```

`self.shortcut = nn.Sequential()` — By default, the shortcut is the **identity function** — it just passes `x` through unchanged.

`if stride != 1 or in_planes != planes:` — If the spatial size or channel count changes through this block, the shortcut can't just pass `x` unchanged (dimensions wouldn't match for addition). So we use a 1×1 convolution to resize.

`nn.Conv2d(in_planes, planes, 1, ...)` — A 1×1 convolution. It doesn't look at neighbours — just changes the number of channels. Used here only to match dimensions for the skip connection.

**The forward pass — THE KEY IDEA:**
```python
out = F.relu(self.bn1(self.conv1(x)))  # normal path
out = self.bn2(self.conv2(out))         # normal path (no relu yet)
out += self.shortcut(x)                 # ADD THE INPUT BACK
return F.relu(out)                       # relu AFTER adding
```

`out += self.shortcut(x)` — This is the **residual connection**. The block learns the RESIDUAL (the difference) rather than the full transformation. Instead of learning `H(x)` directly, it learns `F(x) = H(x) - x`, so `H(x) = F(x) + x`.

**Why does this help?** In very deep networks (many layers), gradients shrink to near-zero as they flow backwards through many layers (vanishing gradient problem). The skip connection provides a "highway" for gradients — they can flow directly backwards through the shortcut, bypassing the conv layers. This allows training of much deeper networks (ResNet has 18, 34, 50, 101+ layers).

**Analogy:** Imagine learning a new language. Instead of learning from scratch, you start with your native language (the shortcut `x`) and only learn the DIFFERENCES. The shortcut says "you already know most of this" — you only need to refine. This is much easier to learn than starting from zero.

---

#### ResNet18Small — Full Architecture

```python
class ResNet18Small(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(64,  2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.adaptive_avg_pool2d(out, 1)
        out = out.view(out.size(0), -1)
        return self.fc(out)
```

`self.in_planes = 64` — Tracks the current number of channels as we go deeper (needed for building BasicBlocks with correct dimensions).

`self.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)` — First conv: 3 colour channels → 64 feature maps. No downsampling yet (stride=1). Modified from original ResNet which uses 7×7 kernel with stride 2 — here we keep it 3×3 for CIFAR's small images.

`self.layer1 = self._make_layer(64, 2, stride=1)` — Group of 2 BasicBlocks, 64 channels, no spatial downsampling.

`self.layer2 = self._make_layer(128, 2, stride=2)` — 2 BasicBlocks, 128 channels, stride=2 halves spatial size.

`self.layer3 = self._make_layer(256, 2, stride=2)` — 2 BasicBlocks, 256 channels, stride=2 again.

`self.layer4 = self._make_layer(512, 2, stride=2)` — 2 BasicBlocks, 512 channels, stride=2 again.

**`_make_layer`:**
`strides = [stride] + [1] * (num_blocks - 1)` — First block in the group gets the specified stride (for downsampling), subsequent blocks get stride=1. E.g., for `_make_layer(128, 2, stride=2)`: strides = [2, 1].

`F.adaptive_avg_pool2d(out, 1)` — **Global Average Pooling**: no matter what spatial size the feature map is, this collapses it to 1×1 by averaging across all spatial positions. The output is shape `(batch, 512, 1, 1)`.

`out.view(out.size(0), -1)` — Flattens to `(batch, 512)`.

`self.fc = nn.Linear(512, num_classes)` — Final classification: 512 → 10.

**Output: `ResNet18Small parameters: 11,173,962`** — ~11M parameters. Much larger than MNISTNet (390K). Needed for the complexity of colour CIFAR-10 images.

---

## Cell 8 — PGD Attack (Standard and TRADES Variant)

### Standard PGD Attack

```python
def pgd_attack(model, images, labels, epsilon, alpha, num_steps, random_start=True):
    adv_images = images.clone().detach()
    
    if random_start:
        adv_images = adv_images + torch.empty_like(adv_images).uniform_(-epsilon, epsilon)
        adv_images = torch.clamp(adv_images, 0, 1)
    
    for _ in range(num_steps):
        adv_images.requires_grad_(True)
        outputs = model(adv_images)
        loss = F.cross_entropy(outputs, labels)
        loss.backward()
        
        adv_images = adv_images.detach() + alpha * adv_images.grad.sign()
        delta = torch.clamp(adv_images - images, -epsilon, epsilon)
        adv_images = torch.clamp(images + delta, 0, 1).detach()
    
    return adv_images
```

This is the same PGD as File 1 but now more cleanly written. Recap of key steps:

`images.clone().detach()` — Start with a copy of the clean image, detached from PyTorch's computation graph.

`torch.empty_like(images).uniform_(-epsilon, epsilon)` — Random noise uniformly sampled in [-ε, ε]. `empty_like` creates a tensor of the same shape filled with uninitialised values; `.uniform_` fills it in-place with uniform random values.

`torch.clamp(adv_images, 0, 1)` — After adding noise, pixel values might go slightly above 1 or below 0. Clamp to valid image range.

**The PGD loop:**

`adv_images.requires_grad_(True)` — Enable gradient tracking FOR THE INPUT (not the model weights). The `_` suffix means "in-place".

`loss = F.cross_entropy(outputs, labels)` — This time the loss is w.r.t. ground-truth labels. We're maximising this loss by perturbing the input.

`adv_images = adv_images.detach() + alpha * adv_images.grad.sign()` — Step in the gradient direction (ascending the loss). `.detach()` first removes gradient tracking so we can create a new tensor.

`delta = torch.clamp(adv_images - images, -epsilon, epsilon)` — **Projection step**: ensures the total perturbation stays within the L∞ ball of radius ε. The perturbation `adv - original` is clamped to [-ε, ε] for every pixel.

`adv_images = torch.clamp(images + delta, 0, 1).detach()` — Apply the clamped perturbation AND ensure pixel values are valid [0, 1]. `.detach()` removes gradient history for the next iteration.

---

### TRADES PGD Attack — Key Difference!

```python
def pgd_attack_trades(model, images, epsilon, alpha, num_steps):
    with torch.no_grad():
        clean_logits = model(images)
        clean_probs = F.softmax(clean_logits, dim=1)
    
    adv_images = images.clone().detach()
    adv_images = adv_images + torch.empty_like(adv_images).uniform_(-epsilon, epsilon)
    adv_images = torch.clamp(adv_images, 0, 1)
    
    for _ in range(num_steps):
        adv_images.requires_grad_(True)
        adv_logits = model(adv_images)
        adv_log_probs = F.log_softmax(adv_logits, dim=1)
        
        # KL(clean || adversarial)
        loss = F.kl_div(adv_log_probs, clean_probs, reduction='batchmean')
        loss.backward()
        
        adv_images = adv_images.detach() + alpha * adv_images.grad.sign()
        delta = torch.clamp(adv_images - images, -epsilon, epsilon)
        adv_images = torch.clamp(images + delta, 0, 1).detach()
    
    return adv_images
```

**The key difference from standard PGD:** The loss being maximised.

- Standard PGD maximises: `CrossEntropy(f(x_adv), y)` — distance from the TRUE LABEL
- TRADES PGD maximises: `KL(f(x_clean) || f(x_adv))` — distance from the CLEAN PREDICTION

**Why does TRADES use KL divergence?** TRADES's goal is to find adversarial examples that maximally DISAGREE with the clean model prediction, not necessarily with the true label. This subtlety matters: if the model already predicts the wrong class on a clean image, TRADES still wants the adversarial image to produce a similar (wrong) prediction — it's about consistency, not correctness.

`clean_logits = model(images)` — Run the clean image through the model once (no gradient needed — `torch.no_grad()`).

`clean_probs = F.softmax(clean_logits, dim=1)` — Convert logits to probabilities (sum to 1). These are the "reference" predictions.

`adv_log_probs = F.log_softmax(adv_logits, dim=1)` — Log-probabilities of the adversarial image. KL divergence formula requires log-probabilities for the "predicted" distribution.

`F.kl_div(adv_log_probs, clean_probs, reduction='batchmean')` — Computes KL(clean || adversarial). A high KL = the adversarial image produces very different predictions from the clean image. Maximising this finds the worst adversarial example in TRADES's sense.

`reduction='batchmean'` — Averages the KL over all images in the batch (divided by batch size).

**Analogy:** Standard PGD is a saboteur trying to change your answer on an exam. TRADES PGD is a saboteur trying to make you give a DIFFERENT answer than you normally would — regardless of what the "correct" answer is.

---

## Cell 10 — Standard Training

```python
def train_standard(model, train_loader, optimizer, epoch, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = F.cross_entropy(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += images.size(0)
    
    return total_loss / total, 100.0 * correct / total
```

Straightforward clean training — the baseline. No adversarial examples.

`total_loss += loss.item() * images.size(0)` — Accumulates the total loss weighted by batch size. This is more accurate than accumulating `loss.item()` directly, because the last batch might be smaller. Dividing by `total` at the end gives true average loss per sample.

`outputs.argmax(1)` — For each image, picks the class index with the highest score. `argmax(1)` = argmax along dimension 1 (across 10 classes).

`100.0 * correct / total` — Returns accuracy as a percentage (e.g., 98.1%).

---

## Cell 12 — Vanilla Adversarial Training (Madry et al., 2018)

```python
def train_vanilla_adversarial(model, train_loader, optimizer, epoch, device,
                               epsilon, alpha, num_steps):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        # Inner maximisation: generate adversarial examples
        model.eval()
        adv_images = pgd_attack(model, images, labels, epsilon, alpha, num_steps)
        model.train()
        
        # Outer minimisation: train on adversarial examples
        outputs = model(adv_images)
        loss = F.cross_entropy(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        ...
```

The structure is identical to File 3's `adversarial_training()` function, but here using PGD (stronger) instead of FGSM (weaker).

**Key new detail:**
```python
model.eval()   # ← switch to eval mode for attack
adv_images = pgd_attack(...)
model.train()  # ← switch back to train mode for weight update
```

`model.eval()` during attack generation — **Why?** The model has BatchNorm layers (in ResNet). During training mode (`model.train()`), BatchNorm computes running statistics from the CURRENT BATCH. During eval mode, it uses the accumulated running statistics. When generating adversarial examples, we want stable, consistent model behaviour — so we use eval mode. Generating attacks with training-mode BatchNorm can be less stable and less effective.

`model.train()` after attack — Switch back for the actual weight update (the outer minimisation).

**Training with PURE adversarial examples:** The model NEVER sees clean images during training. The loss is `CrossEntropy(model(adv), true_label)` — compared against the TRUE label even though the image is adversarial. The model learns: "even when this image is perturbed up to ε, I should still classify it correctly."

---

## Cell 14 — TRADES Training

```python
def train_trades(model, train_loader, optimizer, epoch, device,
                  epsilon, alpha, num_steps, beta=6.0):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        # Inner maximisation: find adversarial examples (via KL, not CE)
        model.eval()
        adv_images = pgd_attack_trades(model, images, epsilon, alpha, num_steps)
        model.train()
        
        # Clean cross-entropy loss
        clean_logits = model(images)
        loss_clean = F.cross_entropy(clean_logits, labels)
        
        # Boundary smoothness loss (KL divergence)
        adv_logits = model(adv_images)
        loss_robust = F.kl_div(
            F.log_softmax(adv_logits, dim=1),
            F.softmax(clean_logits.detach(), dim=1),
            reduction='batchmean'
        )
        
        # Combined TRADES loss
        loss = loss_clean + beta * loss_robust
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        correct += (clean_logits.argmax(1) == labels).sum().item()
```

`adv_images = pgd_attack_trades(...)` — Uses the TRADES variant of PGD (maximises KL, not cross-entropy).

`clean_logits = model(images)` — Forward pass on CLEAN images (for Term 1 of the TRADES loss).

`loss_clean = F.cross_entropy(clean_logits, labels)` — **Term 1**: standard cross-entropy on clean images. This is what vanilla AT lacks — TRADES always maintains clean accuracy pressure.

`adv_logits = model(adv_images)` — Forward pass on adversarial images (for Term 2).

`F.log_softmax(adv_logits, dim=1)` — Log-probabilities of adversarial predictions.

`F.softmax(clean_logits.detach(), dim=1)` — Probabilities of clean predictions. `.detach()` is critical here — we don't want gradients to flow through the clean logits when computing the robust loss term. The clean logits are treated as fixed targets.

`loss_robust = F.kl_div(...)` — **Term 2**: KL divergence between clean and adversarial predictions. High KL = adversarial image produces very different prediction from clean image. Minimising this forces the model to predict CONSISTENTLY for clean and adversarial versions.

`loss = loss_clean + beta * loss_robust` — **TRADES total loss**: sum of clean accuracy term and scaled robustness term. `beta=6.0` (the default recommended by the paper authors).

`correct += (clean_logits.argmax(1) == labels).sum().item()` — Note: accuracy is measured on CLEAN predictions (not adversarial). The TRADES loss improves robustness but the model is still measured on clean data accuracy.

---

## Cell 16 — Evaluation Functions

### Clean Accuracy

```python
def evaluate_clean(model, test_loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += images.size(0)
    return 100.0 * correct / total
```

Standard accuracy on clean test set. `model.eval()` + `torch.no_grad()` for efficiency.

### Robust Accuracy

```python
def evaluate_robust(model, test_loader, device, epsilon, alpha, num_steps=20):
    model.eval()
    correct, total = 0, 0
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        adv_images = pgd_attack(model, images, labels, epsilon, alpha, num_steps)
        with torch.no_grad():
            outputs = model(adv_images)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += images.size(0)
    return 100.0 * correct / total
```

`num_steps=20` — Evaluation uses 20 PGD steps (vs 7 or 10 during training). More steps = stronger attack = more honest measure of robustness. A model that survives 20-step PGD is genuinely robust.

> **Why use more steps at evaluation?** During training, we use fewer steps for speed (generating adversarial examples every batch is expensive). At evaluation, we want the most honest possible attack — so we use more steps. This prevents the model from "cheating" (being robust against weak attacks but vulnerable to strong ones).

### Robust Accuracy Sweep

```python
def evaluate_robust_sweep(model, test_loader, device, epsilons, alpha_fn, num_steps=20):
    results = []
    for eps in epsilons:
        alpha = alpha_fn(eps)
        robust_acc = evaluate_robust(model, test_loader, device, eps, alpha, num_steps)
        results.append(robust_acc)
    return results
```

`alpha_fn(eps)` — A function that computes step size from epsilon. Typically `alpha_fn = lambda eps: eps/4`. This ensures the step size scales with the budget (a common heuristic).

---

## Cell 18 — Hyperparameter Configuration

```python
MNIST_CONFIG = {
    'epsilon':    0.3,
    'alpha':      0.3 / 4,   # = 0.075
    'num_steps':  7,
    'epochs':     10,
    'lr':         1e-3,
    'beta':       6.0,
}

CIFAR_CONFIG = {
    'epsilon':    8.0 / 255,  # ≈ 0.031
    'alpha':      2.0 / 255,  # ≈ 0.0078
    'num_steps':  10,
    'epochs':     25,
    'lr':         0.1,
    'beta':       6.0,
}
```

`'epsilon': 0.3` (MNIST) — Standard MNIST robustness benchmark. At 8-bit pixel depth, ε=0.3 means each pixel can shift by up to 0.3 × 255 ≈ 76 intensity levels. This is a large perturbation but MNIST images are simple enough that humans can still recognise the digit.

`'epsilon': 8.0 / 255` (CIFAR-10) — Standard CIFAR-10 robustness benchmark. 8 pixel intensity levels out of 255. Much smaller perturbation for colour images (changes would be barely visible), but CIFAR-10 models are harder to make robust.

`'alpha': epsilon / 4` — A standard heuristic. Step size ≈ 25% of the total budget per PGD iteration. With 7 steps, the attacker traverses about 7 × 0.25ε = 1.75ε of total distance (but projection keeps it within ε). This is enough to find a good adversarial example without over-shooting.

`'lr': 1e-3` (MNIST) vs `'lr': 0.1` (CIFAR-10) — MNIST uses Adam (works well with small lr). CIFAR-10 uses SGD with momentum (lr=0.1) because SGD often generalises better for large models with learning rate scheduling.

`'beta': 6.0` — TRADES paper recommends β=6 as the best tradeoff for both MNIST and CIFAR-10.

---

## Cell 20 — run_training() — The Master Training Orchestrator

```python
def run_training(dataset_name, model_fn, train_loader, test_loader, config, device):
    results = {}
    eps, alpha, steps, beta = config['epsilon'], config['alpha'], config['num_steps'], config['beta']
    
    methods = {
        'Standard': lambda model, loader, opt, ep: train_standard(model, loader, opt, ep, device),
        'Vanilla AT': lambda model, loader, opt, ep: train_vanilla_adversarial(
            model, loader, opt, ep, device, eps, alpha, steps),
        # 'TRADES': lambda ...   ← commented out to save time
    }
    
    for name, train_fn in methods.items():
        model = model_fn().to(device)
        
        if config['lr'] >= 0.01:  # SGD for CIFAR
            optimizer = optim.SGD(model.parameters(), lr=config['lr'], momentum=0.9, weight_decay=5e-4)
            scheduler = optim.lr_scheduler.MultiStepLR(
                optimizer, milestones=[int(config['epochs']*0.5), int(config['epochs']*0.75)], gamma=0.1)
        else:  # Adam for MNIST
            optimizer = optim.Adam(model.parameters(), lr=config['lr'])
            scheduler = None
        
        for epoch in range(1, config['epochs'] + 1):
            train_loss, train_acc = train_fn(model, train_loader, optimizer, epoch)
            clean_acc = evaluate_clean(model, test_loader, device)
            
            # Robust evaluation only every 20% of epochs (expensive)
            if epoch % max(1, config['epochs'] // 5) == 0 or epoch == config['epochs']:
                robust_acc = evaluate_robust(model, test_loader, device, eps, alpha, num_steps=20)
            else:
                robust_acc = history['robust_acc'][-1] if history['robust_acc'] else 0.0
            
            if scheduler: scheduler.step()
            print(...)
        
        results[name] = (model, history)
    return results
```

**`methods` dictionary with lambdas:** A clean way to call different training functions with the same signature. `lambda model, loader, opt, ep: train_standard(...)` wraps each training function so they all accept `(model, loader, optimizer, epoch)`.

> **TRADES is commented out**: `# 'TRADES': ...` — To save training time, the notebook only compares Standard vs Vanilla AT here. TRADES is implemented fully in `train_trades` and used in the epsilon sweep later.

**Optimizer choice based on learning rate:**
- MNIST (lr=0.001 < 0.01) → `optim.Adam` — adaptive learning rate, works well for MNIST
- CIFAR-10 (lr=0.1 ≥ 0.01) → `optim.SGD` with momentum=0.9 and weight_decay=5e-4

`momentum=0.9` — SGD with momentum keeps a running average of past gradients (like a ball rolling downhill gaining speed). Helps navigate flat or noisy loss landscapes faster.

`weight_decay=5e-4` — L2 regularisation: adds `5e-4 × ||weights||²` to the loss. Penalises large weights, preventing overfitting. **Analogy:** Like a penalty for an overly complex explanation — keeps the model from memorising training quirks.

**Learning rate scheduling:**
`optim.lr_scheduler.MultiStepLR(optimizer, milestones=[12, 18], gamma=0.1)` (for 25 epochs) — Multiplies the learning rate by 0.1 at epoch 12 and epoch 18. So lr goes: 0.1 → 0.01 → 0.001. This is standard for CIFAR training: start fast, then fine-tune at smaller steps.

`epoch % max(1, config['epochs'] // 5) == 0` — Run robust evaluation only every 20% of epochs. Robust evaluation is slow (PGD with 20 steps on 10,000 images). For 10 epochs: every 2 epochs. For 25 epochs: every 5 epochs.

---

## Cell 21 — MNIST Training Results

```
Standard Model:
  Epoch  1: Loss=0.2509, Train=92.1%, Clean=98.1%, Robust=0.0%
  Epoch 10: Loss=0.0128, Train=99.6%, Clean=99.1%, Robust=0.0%

Vanilla AT Model:
  Epoch  1: Loss=1.9567, Train=27.8%, Clean=88.2%, Robust=0.0%
  Epoch 10: Loss=0.3365, Train=89.0%, Clean=97.0%, Robust=90.5%
```

**Standard model observations:**
- Clean accuracy reaches 99.1% ✓
- Robust accuracy stays at 0.0% — completely broken under PGD ε=0.3 attack. This is the same result as File 1 showed.

**Vanilla AT observations:**
- Epoch 1 training accuracy = 27.8% — MUCH lower than standard (92.1%). Why? Because every batch is PGD-attacked before training — the task is much harder from the start.
- By epoch 10: Clean=97.0%, Robust=90.5% — both are good! The model sacrificed a little clean accuracy (99.1% → 97.0%) but gained massive robustness (0% → 90.5%).

**The tradeoff in numbers:** Clean accuracy dropped by ~2%, robust accuracy gained 90.5%.

---

## Cell 25 — Robustness Evaluation at Multiple Epsilons

```python
mnist_eval_epsilons = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]

for eps in mnist_eval_epsilons:
    if eps == 0:
        acc = evaluate_clean(model, mnist_test_loader, device)
    else:
        acc = evaluate_robust(model, mnist_test_loader, device, eps, eps/4, num_steps=20)
```

**Results:**

| ε | Standard Model | Vanilla AT Model |
|---|---------------|-----------------|
| 0.00 (clean) | 99.07% | 97.04% |
| 0.10 | 75.84% | 95.11% |
| 0.20 | 1.37% | 93.06% |
| 0.25 | 0.00% | 91.82% |
| 0.30 | 0.00% | 90.41% |
| 0.35 | 0.00% | 65.18% |
| 0.40 | 0.00% | 20.87% |

**What the table shows:**
- Standard model collapses at ε=0.20. At ε=0.25, it's completely broken.
- Vanilla AT stays above 90% all the way to ε=0.30 (its training epsilon). Beyond ε=0.30, it starts to break too — it was only trained up to ε=0.30.
- Both models eventually collapse when the attack exceeds the training budget.

**The vertical dashed line in the plot** marks the training epsilon (ε=0.3). Everything to the left: model was trained for this level. To the right: out-of-distribution for the AT model.

---

## Cells 35-38 — Epsilon Sweep Experiment: The Core Analysis

```python
def epsilon_sweep_experiment(dataset_name, model_fn, train_loader, test_loader,
                              base_config, epsilon_values, device, eval_epsilon=None):
    sweep_results = {
        'Vanilla AT': {'clean': [], 'robust': []},
        'TRADES':     {'clean': [], 'robust': []}
    }
    
    for eps_train in epsilon_values:
        alpha_train = eps_train / 4
        eps_eval = eval_epsilon if eval_epsilon is not None else eps_train
        
        for method_name in ['Vanilla AT', 'TRADES']:
            model = model_fn().to(device)
            # ... train for base_config['epochs'] epochs ...
            clean_acc = evaluate_clean(model, test_loader, device)
            robust_acc = evaluate_robust(model, test_loader, device, eps_eval, ...)
            
            sweep_results[method_name]['clean'].append(clean_acc)
            sweep_results[method_name]['robust'].append(robust_acc)
```

`for eps_train in epsilon_values:` — Outer loop over training epsilons: [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4] for MNIST.

`eval_epsilon=0.3` — Fixed evaluation epsilon. Regardless of what epsilon we train with, we always test against PGD ε=0.3. This gives a fair comparison.

**For each (eps_train, method) pair:** Train a fresh model from scratch for `num_epochs` epochs, then record clean and robust accuracy.

`sweep_results[method_name]['clean'].append(clean_acc)` — Builds a list of clean accuracies across all training epsilons.

**What the sweep reveals:**

**Plot 1 (Clean Accuracy vs Training ε):**
- As training ε increases → clean accuracy DECREASES.
- TRADES has HIGHER clean accuracy than Vanilla AT at every ε (because TRADES includes a clean loss term).

**Plot 2 (Robust Accuracy vs Training ε):**
- As training ε increases → robust accuracy first INCREASES then PLATEAUS or DECREASES.
- Optimal is near the training ε that matches the evaluation ε (0.3).
- Under-training (ε_train < 0.3): not robust enough.
- Over-training (ε_train > 0.3): no extra benefit for ε_eval=0.3, and clean accuracy suffers.

**Plot 3 (Tradeoff Curve: Clean vs Robust):**
- X-axis: robust accuracy; Y-axis: clean accuracy.
- As you move right (more robust), you move down (less clean). This is the **Pareto frontier** of the tradeoff.
- TRADES's curve is shifted UP (better clean accuracy for same robustness) — demonstrating TRADES's advantage over Vanilla AT.

**The tradeoff explained (Tsipras et al., 2019):**
Imagine two types of features in images:
- **Non-robust features**: subtle statistical patterns (e.g., specific texture frequencies). Highly predictive but easily perturbed. Standard models love these.
- **Robust features**: human-interpretable patterns (edges, shapes, colours). Less predictive on average but unaffected by small perturbations. Robust models must rely on these.

These feature sets don't fully overlap. Forcing the model to rely only on robust features (adversarial training) makes it less accurate on clean images that contained useful non-robust features.

**Analogy:** A student who memorises specific word patterns in a question (non-robust feature) does great on standard exams but fails when the question is rephrased (adversarial exam). A student who understands the underlying concepts (robust feature) does slightly less well on standard exams (they don't exploit the patterns) but much better on rephrased questions.

---

## Cell 47 — Visualising Adversarial Examples

```python
def visualise_adversarial_examples(results, test_loader, dataset_name, config, device, n=5):
    images, labels = next(iter(test_loader))
    images, labels = images[:n].to(device), labels[:n].to(device)
    
    for row, name in enumerate(method_names):
        model = results[name][0]
        adv_images = pgd_attack(model, images, labels, eps, alpha, num_steps=20)
        perturbation = (adv_images - images)
        
        # For each image: show [clean | perturbation | adversarial]
        ...
        if img.shape[0] == 1:  # MNIST (grayscale)
            axes[row, col].imshow(img.squeeze(), cmap='gray', vmin=0, vmax=1)
        else:  # CIFAR-10 (colour)
            axes[row, col].imshow(img.permute(1, 2, 0).clamp(0, 1))
```

`next(iter(test_loader))` — Gets the FIRST batch from the test loader. `iter()` creates an iterator; `next()` pulls the first item.

`images[:n]` — Takes just the first `n=5` images from the batch.

**Three columns per image:**
1. Clean image + true label
2. The perturbation `(adv - clean)` — scaled for visibility using `cmap='RdBu'` (red/blue diverging colourmap)
3. Adversarial image + model prediction (green if correct, red if wrong)

`img.permute(1, 2, 0)` — For colour images, PyTorch stores channels first: `(C, H, W)`. Matplotlib needs channels last: `(H, W, C)`. `permute(1, 2, 0)` reorders the dimensions.

`clamp(0, 1)` — Clamps pixel values to [0, 1] for display. Adversarial images might have slightly out-of-range values.

**What the visualisation shows:**
- The perturbation (middle column) looks like faint structured noise — barely visible to a human eye.
- The adversarial image (right column) looks almost identical to the clean image — yet the standard model is fooled.
- The adversarially trained model is often NOT fooled — it predicts correctly even on the adversarial image.

---

## Cell 48 — Discussion: Key Findings

### Key Result Table (MNIST)

| Method | Clean Accuracy | Robust Accuracy | Drop |
|--------|---------------|-----------------|------|
| Standard | 99.07% | ~0.00% | 99.07% |
| Vanilla AT | 97.04% | 90.41% | 6.63% |
| TRADES | ~98%+ | ~91%+ | smaller drop |

### TRADES vs Vanilla AT Comparison

| Aspect | Vanilla AT | TRADES |
|--------|-----------|--------|
| Training loss | CE on adversarial only | CE on clean + β×KL |
| Adversarial generation | Maximises cross-entropy | Maximises KL divergence |
| Clean accuracy | Lower | Higher |
| Robust accuracy | Comparable | Slightly higher |
| Tradeoff control | Only via ε | Via both ε and β |
| Stability | Less stable at large ε | More stable |

### The Fundamental Tradeoff — Why It Matters

**Under-training (ε_train < ε_eval):** Model hasn't seen strong enough attacks → fails at evaluation.

**Matched training (ε_train ≈ ε_eval):** Best balance — the model is calibrated to the expected threat.

**Over-training (ε_train > ε_eval):** Diminishing returns for robustness + unnecessary clean accuracy sacrifice.

**CIFAR-10 vs MNIST:** The tradeoff is much harsher on CIFAR-10. Even with adversarial training, CIFAR-10 robust accuracy at ε=8/255 is only ~45-55%, while clean accuracy drops from ~94% to ~80-84%. CIFAR-10's complex natural images contain many non-robust features that are genuinely useful for classification but vulnerable to attack.

### Practical Implication for Cybersecurity

In a real deployment (e.g., malware detector, face recognition access control):
- **Too little robustness** → attacker generates adversarial examples to bypass the detector.
- **Too much robustness** → system rejects legitimate inputs (high false rejection rate, operational problems).
- **The right ε** depends on what attacks you realistically expect. If attackers can only apply ε=0.1 perturbations, training at ε=0.3 sacrifices clean accuracy for unnecessary robustness.

### References

- **Madry et al. (2018)**: "Towards Deep Learning Models Resistant to Adversarial Attacks" — introduced Vanilla AT with PGD.
- **Zhang et al. (2019)**: "Theoretically Principled Trade-off between Robustness and Accuracy" — introduced TRADES.
- **Tsipras et al. (2019)**: "Robustness May Be at Odds with Accuracy" — proved the tradeoff is fundamental, not just a training artefact.

---

## Summary — Key Concepts in This Notebook

| Concept | Code | Meaning |
|---------|------|---------|
| Vanilla AT | `model(pgd_adv)` + CE loss | Train only on adversarial examples |
| TRADES loss | CE(clean) + β×KL(clean\|\|adv) | Balance clean and robust objectives |
| TRADES PGD | Maximise KL divergence | Find adv examples that disagree with clean predictions |
| BasicBlock shortcut | `out += self.shortcut(x)` | Residual connection: learn the difference, not the whole |
| BatchNorm | `nn.BatchNorm2d(planes)` | Stabilise training by normalising activations |
| Epsilon sweep | Loop over ε_train values | Empirically demonstrate the utility-robustness tradeoff |
| Utility-robustness tradeoff | Clean acc ↓ as robust acc ↑ | You can't maximise both simultaneously |
| β parameter (TRADES) | `loss = CE + β * KL` | Explicit control of the tradeoff |
