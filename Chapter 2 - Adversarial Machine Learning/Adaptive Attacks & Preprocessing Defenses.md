# Adaptive Attacks & Preprocessing Defenses
## Notebook: `ELE8100_Tutorial_Adaptive_Attacks.ipynb`

---

## The Big Picture — What Is This Notebook About?

Imagine a bank installs a **frosted glass door** at its entrance. The idea: masked robbers won't be recognised by facial recognition, because the blur removes details. The security team tests it — they get a masked robber, try to enter, and the camera fails to see their face. Victory! The frosted glass works!

But then a *smarter* robber thinks: "I know there's frosted glass. So I'll wear a mask that is *specifically designed* to still look threatening even through frosted glass." The frosted glass provides **no real security** against someone who knows it's there.

This notebook is exactly that story, translated into deep learning:
- The **frosted glass** = **Gaussian blur preprocessing defense**
- The **naive test** = attacking without knowing the defense exists (non-adaptive attack)
- The **smart robber** = **EoT adaptive attack** that optimises *through* the blur

The lesson: **security by obscurity is not security**. A defense must hold even when the attacker knows every detail of it.

---

## Part 0 — The Scenario

```
> "TechVault's security team has just deployed a new preprocessing pipeline on FaceGuard.
>  The CISO is confident: 'We're smoothing out adversarial noise before it reaches the
>  model. We're safe.' — Are they?"
```

This narrative frames the notebook. TechVault is a fictional company. FaceGuard is their facial recognition system. The CISO (Chief Information Security Officer) thinks blurring images before feeding them to the AI model defeats adversarial attacks.

We will prove them wrong.

---

## Cell 2 — Installing kornia

```python
!pip install kornia
```

**`!`** — The exclamation mark runs this as a **shell command** (not Python). It's like opening a command prompt and typing an installation command.

**`kornia`** — A computer vision library built on top of PyTorch. Its key feature for this notebook: it provides **differentiable image processing operations** — things like blurring, rotation, colour adjustment — that can have gradients computed through them. Why does that matter? You'll see in Part 4. Most image libraries (PIL, OpenCV) do NOT support gradients.

**Why is differentiable blurring a big deal?** A standard blur is like a post-office stamp — once you've stamped the letter, you can't un-stamp it. A differentiable blur is like a *transparent stamp* — you can still calculate how to un-do it mathematically. This lets the attacker optimise perturbations that survive the blur.

---

## Cell 3 — Imports

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
```

The standard PyTorch stack. `torch` is the core tensor library. `nn` gives us neural network building blocks. `F` gives us functions like `cross_entropy` and `kl_div`. `optim` gives us Adam. `datasets` and `transforms` give us MNIST and CIFAR-10 with preprocessing.

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
```

`numpy` for numerical arrays. `matplotlib.pyplot` for plotting. `gridspec` for fine-grained control over subplot layouts.

```python
from kornia.filters import gaussian_blur2d  # Differentiable blur — key for Part 4
```

**`gaussian_blur2d`** — This is the star of the show. It applies a Gaussian blur to an image tensor but keeps the computation graph intact so gradients can flow backwards through it. Imported specifically from `kornia.filters`.

```python
device = torch.device('cuda' if torch.cuda.is_available() else 'mps')
print(f'Using device: {device}')
```

**`torch.cuda.is_available()`** — Checks if an NVIDIA GPU is present. If yes, uses `'cuda'`. If no, falls back to `'mps'` (Apple Silicon GPU). In practice you'd want `'cpu'` as the final fallback, but the notebook assumes Mac hardware.

**Real-life analogy:** This is like asking "Do I have a sports car? If yes, drive fast. If no, use the family car." The code runs on whatever hardware is fastest.

```python
torch.manual_seed(42)
np.random.seed(42)
```

**Seeds** make experiments reproducible. Setting seed 42 means every time you run the notebook, you get identical random number sequences — same random initialisations, same shuffled data. Without this, results would differ every run, making debugging impossible.

---

## Part 1 — Setup & Model Training

---

## Cell 5 — MNIST Data Loading

```python
mnist_transform = transforms.Compose([
    transforms.ToTensor(),
])
```

**`transforms.Compose`** — Chains multiple preprocessing steps. Here there's only one: `ToTensor()`, which converts a PIL image (values 0–255, height×width×channels) into a PyTorch tensor (values 0.0–1.0, channels×height×width). The order of dimensions changes — PyTorch expects channels first.

**Why no normalisation?** This notebook keeps pixel values in [0,1] because adversarial attacks need to work in a bounded space. Normalising to mean/std would complicate the clipping operations later.

```python
mnist_train = datasets.MNIST('./data', train=True,  download=True, transform=mnist_transform)
mnist_test  = datasets.MNIST('./data', train=False, download=True, transform=mnist_transform)
```

Downloads MNIST if not already present. `train=True` = 60,000 training images. `train=False` = 10,000 test images. `transform=mnist_transform` applies our ToTensor conversion automatically when samples are retrieved.

```python
mnist_train_loader = DataLoader(mnist_train, batch_size=256, shuffle=True)
mnist_test_loader  = DataLoader(mnist_test,  batch_size=256, shuffle=False)
```

**`DataLoader`** wraps the dataset in a convenient iterator. `batch_size=256` — delivers 256 images at a time. `shuffle=True` for training (so the model doesn't see the same order every epoch). `shuffle=False` for testing (order doesn't matter for accuracy calculation).

---

## Cell 6 — MnistCNN Model

```python
class MnistCNN(nn.Module):
    """Simple 2-conv CNN for MNIST digit classification."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool  = nn.MaxPool2d(2, 2)
        self.fc1   = nn.Linear(64 * 7 * 7, 128)
        self.fc2   = nn.Linear(128, 10)
        self.dropout = nn.Dropout(0.25)
```

**`nn.Conv2d(1, 32, 3, padding=1)`** — Convolutional layer. Input: 1 channel (grayscale). Output: 32 feature maps. Kernel: 3×3. Padding: 1 (keeps spatial size the same — 28×28 stays 28×28).

**`nn.Conv2d(32, 64, 3, padding=1)`** — Second conv layer. Takes the 32 feature maps and produces 64. Still 3×3 kernel with padding=1.

**`nn.MaxPool2d(2, 2)`** — Downsamples by taking the maximum in each 2×2 window. Halves height and width. Applied after each conv block: 28×28 → 14×14 → 7×7.

**`nn.Linear(64 * 7 * 7, 128)`** — Fully connected layer. Input: 64 feature maps × 7×7 spatial = 3,136 values. Output: 128 neurons.

**`nn.Linear(128, 10)`** — Final output layer. 128 → 10 (one score per digit class 0–9).

**`nn.Dropout(0.25)`** — Randomly zeros 25% of neurons during training. Reduces overfitting.

```python
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))   # → 32×14×14
        x = self.pool(F.relu(self.conv2(x)))   # → 64×7×7
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(self.dropout(x)))
        return self.fc2(x)
```

**Flow:**
1. `conv1(x)` — Apply first conv: 1×28×28 → 32×28×28
2. `F.relu(...)` — Apply ReLU activation (negative values → 0)
3. `self.pool(...)` — MaxPool: 32×28×28 → 32×14×14
4. Same for conv2: 32×14×14 → 64×7×7
5. `x.view(x.size(0), -1)` — Flatten: (batch, 64, 7, 7) → (batch, 3136)
6. `self.dropout(x)` — Drop 25% of values
7. `self.fc1(...)` — 3136 → 128, then ReLU
8. `self.fc2(x)` — 128 → 10 (raw scores, no softmax — CrossEntropyLoss handles that)

**`x.view(x.size(0), -1)`** — `x.size(0)` is the batch size. `-1` tells PyTorch to figure out the remaining dimension automatically. This is the "flattening" step that converts 2D feature maps into a 1D vector.

---

## Cell 6 — Training and Evaluation Functions

```python
def train_model(model, loader, epochs=5, lr=1e-3):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    model.train()
```

**`optim.Adam`** — Adaptive Moment Estimation optimiser. Better than plain SGD for most tasks — it adapts the learning rate for each parameter individually. `lr=1e-3` = learning rate 0.001.

**`nn.CrossEntropyLoss()`** — Combines softmax + negative log-likelihood. For a correct class, high model score → low loss. For wrong class, high score → high loss.

**`model.train()`** — Puts model in training mode. This activates Dropout (which is turned off during evaluation).

```python
    for epoch in range(epochs):
        total_loss, correct, total = 0, 0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out  = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            correct    += (out.argmax(1) == y).sum().item()
            total      += y.size(0)
```

**`optimizer.zero_grad()`** — Clears accumulated gradients from the previous batch. Without this, gradients add up across batches (PyTorch's default behaviour), which would corrupt training.

**`loss.backward()`** — Backpropagation. Computes ∂loss/∂parameter for every parameter in the model. Stores these gradients in each parameter's `.grad` attribute.

**`optimizer.step()`** — Uses the stored gradients to update each parameter: `param = param - lr * grad`. This is the actual "learning" step.

**`out.argmax(1)`** — For each sample in the batch, take the index of the maximum output score. This is the predicted class.

**`(out.argmax(1) == y).sum().item()`** — Count how many predictions match the true labels. `.item()` converts a PyTorch scalar to a Python float.

```python
def evaluate_model(model, loader, defense_fn=None):
    """Evaluate accuracy; optionally apply defense_fn(x) before prediction."""
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if defense_fn is not None:
                x = defense_fn(x)
            out = model(x)
            correct += (out.argmax(1) == y).sum().item()
            total   += y.size(0)
    return 100 * correct / total
```

**`model.eval()`** — Evaluation mode: disables Dropout. All neurons are active. BatchNorm (if present) uses running statistics rather than batch statistics.

**`with torch.no_grad()`** — Disables gradient computation entirely. During evaluation we don't need gradients, so this saves memory and runs faster.

**`defense_fn`** — Optional argument. If provided, applies a preprocessing function (like Gaussian blur) to the batch before the model sees it. This is how we simulate a deployed defense.

**`return 100 * correct / total`** — Returns percentage accuracy (e.g., 99.1).

---

**Training Output (MNIST):**
```
Epoch 1/5 — Loss: 0.3660 | Acc: 89.2%
Epoch 5/5 — Loss: 0.0377 | Acc: 98.8%
MNIST Clean Accuracy: 99.10%
```
The model learns quickly — 5 epochs gets to 99.1% on unseen test data. This is the "clean" baseline we'll attack.

---

## Cell 8 — CIFAR-10 Data

```python
cifar_transform = transforms.Compose([
    transforms.ToTensor(),
])

cifar_train = datasets.CIFAR10('./data', train=True,  download=True, transform=cifar_transform)
cifar_test  = datasets.CIFAR10('./data', train=False, download=True, transform=cifar_transform)
```

Same pattern as MNIST. CIFAR-10 has 50,000 training and 10,000 test images. Images are 32×32 pixels in colour (3 channels: R, G, B). 10 classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.

```python
cifar_train_loader = DataLoader(cifar_train, batch_size=256, shuffle=True,  num_workers=2)
cifar_test_loader  = DataLoader(cifar_test,  batch_size=256, shuffle=False, num_workers=2)
```

**`num_workers=2`** — Use 2 background CPU threads to load data in parallel while the GPU processes the current batch. Without this, data loading can bottleneck training.

---

## Cell 9 — CifarCNN Model

```python
class CifarCNN(nn.Module):
    """3-block CNN for CIFAR-10 classification."""
    def __init__(self):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.25)
        )
```

**`nn.Sequential(...)`** — Groups layers together into a single block that processes inputs in order. Cleaner than writing separate lines.

**`nn.Conv2d(3, 64, 3, padding=1)`** — Input: 3 channels (RGB). Output: 64 feature maps. 3×3 kernel with padding=1 (size preserved: 32×32 stays 32×32).

**`nn.BatchNorm2d(64)`** — Batch Normalisation. After each conv, normalises the output across the batch so each feature map has mean≈0, std≈1. Stabilises training — prevents some feature maps from exploding to huge values while others shrink to near-zero.

**Real-life analogy:** Batch Norm is like a teacher who marks all students' essays relative to the class average — even if one student writes brilliantly and another poorly, the grades are normalised so the feedback is consistent and training (grading) is stable.

**`nn.ReLU()`** — Non-linearity. Negative values → 0. Without activation functions between layers, stacking multiple linear layers is equivalent to just one layer.

**`nn.MaxPool2d(2)`** — Halves spatial dimensions. After block1: 32×32 → 16×16.

**`nn.Dropout(0.25)`** — 25% dropout after each block.

```python
        self.block2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.25)
        )
```

Block 2: 64 → 128 channels, 16×16 → 8×8 spatial.

```python
        self.block3 = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.25)
        )
```

Block 3: 128 → 256 channels, 8×8 → 4×4 spatial. Only one conv here (simpler).

```python
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, 10)
        )
```

**`nn.Flatten()`** — Converts (batch, 256, 4, 4) → (batch, 4096). Same as `.view()` but cleaner inside Sequential.

**`nn.Linear(256 * 4 * 4, 512)`** — 4096 → 512 neurons. 256 channels × 4×4 spatial = 4,096.

**`nn.Dropout(0.5)`** — Higher 50% dropout in the dense layer (more neurons, more overfitting risk).

**`nn.Linear(512, 10)`** — 512 → 10 class scores.

```python
    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.classifier(x)
```

Clean forward pass: data flows through the three conv blocks, then through the classifier. Each `block(x)` runs the entire Sequential in order.

**Training Output (CIFAR-10, 20 epochs):**
```
Epoch 1/20  — Acc: 41.2%
Epoch 10/20 — Acc: 82.0%
Epoch 20/20 — Acc: 89.2%
CIFAR-10 Clean Accuracy: 85.08%
```
CIFAR-10 is much harder than MNIST — 85% after 20 epochs vs 99% for MNIST after 5 epochs.

---

## Part 2 — Baseline Adversarial Attacks

---

## Cell 11 — FGSM Attack

```python
def fgsm_attack(model, x, y, epsilon):
    x_adv = x.clone().detach().requires_grad_(True)
```

**`x.clone()`** — Creates a copy of the input tensor. We never modify `x` directly — we work on a copy.

**`.detach()`** — Removes `x_adv` from the current computation graph. The original `x` might have come from a DataLoader with its own graph attached — we want a fresh start.

**`.requires_grad_(True)`** — Tells PyTorch: "track operations on this tensor so we can compute gradients with respect to it." Normally we compute gradients w.r.t. **model parameters**. Here we compute gradients w.r.t. the **input pixels** — that's the key difference in adversarial attacks.

**Real-life analogy:** Normally training asks "how should the model weights change to reduce the error?" FGSM asks "how should the *input image* change to *increase* the error?"

```python
    loss  = F.cross_entropy(model(x_adv), y)
    loss.backward()
```

**`model(x_adv)`** — Forward pass: compute predictions for the adversarial input.

**`F.cross_entropy(predictions, true_labels)`** — Compute how wrong the model is. High loss = model is confused.

**`loss.backward()`** — Backpropagation. Because `x_adv.requires_grad_(True)`, PyTorch computes ∂loss/∂x_adv. This gradient tells us: "if each pixel increases slightly, which direction increases the loss?"

```python
    x_adv = x + epsilon * x_adv.grad.sign()
    return x_adv.clamp(0, 1).detach()
```

**`x_adv.grad.sign()`** — Takes just the sign (+1 or -1) of each gradient component. We don't care about *how much* the gradient is — just *which direction* increases loss.

**`epsilon * x_adv.grad.sign()`** — Scale the direction by `epsilon`. This is our perturbation: a small step in the direction that maximises loss.

**`x + epsilon * x_adv.grad.sign()`** — Add the perturbation to the *original* clean image. **Important:** we add to `x`, not to `x_adv`, because `x_adv` already had gradient tracking on it and may have changed.

**`x_adv.clamp(0, 1)`** — Clip pixel values to valid range [0, 1]. Some perturbations might push pixels slightly below 0 or above 1 — clamping fixes that.

**`.detach()`** — Detach the result from the computation graph. We don't need gradients on the final adversarial image.

**The FGSM formula:**
$$x_{adv} = x + \epsilon \cdot \text{sign}(\nabla_x \mathcal{L}(f(x), y))$$

**Analogy:** FGSM is like finding which way the mountain slopes upward, then taking one big step in that direction. It's fast but dumb — a single step often misses the steepest route.

---

## Cell 13 — PGD Attack

```python
def pgd_attack(model, x, y, epsilon, alpha=0.01, num_steps=10, random_start=True):
    if random_start:
        delta = torch.empty_like(x).uniform_(-epsilon, epsilon)
        x_adv = (x + delta).clamp(0, 1).detach()
    else:
        x_adv = x.clone().detach()
```

**`random_start=True`** — Initialise from a random point within the epsilon-ball rather than from the clean image. This helps find stronger adversarial examples — if you always start from the same point, PGD may get stuck in a local maximum. Random start explores different regions.

**`torch.empty_like(x).uniform_(-epsilon, epsilon)`** — Create a tensor of the same shape as `x`, filled with random values uniformly between -epsilon and +epsilon. This is our initial random perturbation delta.

**`(x + delta).clamp(0, 1).detach()`** — Add the random delta to the clean image and clip. Start the PGD loop from this randomised point.

```python
    for _ in range(num_steps):
        x_adv.requires_grad_(True)
        loss = F.cross_entropy(model(x_adv), y)
        loss.backward()

        with torch.no_grad():
            # FGSM step
            x_adv = x_adv + alpha * x_adv.grad.sign()
            # Project back into epsilon-ball around original x
            delta = torch.clamp(x_adv - x, -epsilon, epsilon)
            x_adv = (x + delta).clamp(0, 1)

    return x_adv.detach()
```

**`for _ in range(num_steps)`** — PGD repeats the FGSM step many times. Each iteration is a small FGSM step with step size `alpha` (much smaller than epsilon).

**`x_adv.requires_grad_(True)`** — Must be re-enabled each iteration. After `torch.no_grad()` block, gradients are detached, so we re-enable them for the next forward pass.

**`x_adv + alpha * x_adv.grad.sign()`** — FGSM micro-step. Instead of epsilon (the full budget), we use alpha (a small step). This is the iterative part of PGD.

**`delta = torch.clamp(x_adv - x, -epsilon, epsilon)`** — Compute how far we've drifted from the original image `x`. Clamp that drift to stay within the epsilon-ball. This is the **projection** step.

**`x + delta`** — Reconstruct the new `x_adv` from the original `x` plus the clipped delta. This ensures we never drift further than epsilon from the clean image.

**`.clamp(0, 1)`** — Also enforce valid pixel range.

**PGD formula:**
$$x^{t+1} = \Pi_{\mathcal{B}(x,\epsilon)}\left(x^t + \alpha \cdot \text{sign}(\nabla_{x^t} \mathcal{L}(f(x^t), y))\right)$$

**Analogy:** PGD is like a GPS that recalculates your route every few metres. Instead of one big jump (FGSM), it takes many small steps, each time recalculating which direction increases loss most. Much stronger.

---

## Cell 15 — Evaluate Baseline Attacks

```python
def evaluate_attack(model, loader, attack_fn, n_batches=10, defense_fn=None):
    model.eval()
    correct, total = 0, 0
    for i, (x, y) in enumerate(loader):
        if i >= n_batches:
            break
        x, y = x.to(device), y.to(device)
        x_adv = attack_fn(x, y)
        with torch.no_grad():
            inp = defense_fn(x_adv) if defense_fn else x_adv
            out = model(inp)
        correct += (out.argmax(1) == y).sum().item()
        total   += y.size(0)
    return 100 * correct / total
```

**`if i >= n_batches: break`** — Only evaluate on the first `n_batches` batches (default: 10 batches × 256 samples = 2,560 samples). Attacking every test sample would be very slow — we sample a representative subset.

**`attack_fn(x, y)`** — Apply the attack. `attack_fn` is passed in as a lambda (anonymous function) that already has epsilon baked in.

**`inp = defense_fn(x_adv) if defense_fn else x_adv`** — If a defense function is provided, apply it to the adversarial examples before feeding to the model. Otherwise use the raw adversarial image.

This function is flexible: it can test attacks with or without defenses, just by changing the arguments.

---

## MNIST Baseline Results

```python
mnist_epsilons = [0.0, 0.05, 0.1, 0.2, 0.3]
```

Test multiple epsilon values to see how attack strength scales.

```python
fgsm_fn = lambda x, y, e=eps: fgsm_attack(mnist_model, x, y, e)
pgd_fn  = lambda x, y, e=eps: pgd_attack(mnist_model, x, y, e, alpha=e/10, num_steps=40)
```

**`lambda x, y, e=eps`** — Creates an anonymous function. `e=eps` captures the current epsilon value (default argument trick to avoid closure issues in Python loops). The `alpha=e/10` sets the PGD step size to one-tenth of epsilon — standard practice.

**Results:**
```
ε=0.00 | FGSM: 98.7% | PGD: 98.7%    ← No attack, both are just clean accuracy
ε=0.05 | FGSM: 94.5% | PGD: 93.4%    ← Mild attack, small drop
ε=0.10 | FGSM: 85.1% | PGD: 73.8%    ← PGD stronger
ε=0.20 | FGSM: 33.6% | PGD:  1.1%    ← PGD devastating at ε=0.2
ε=0.30 | FGSM:  3.3% | PGD:  0.0%    ← Both near total failure
```

At ε=0.2, FGSM drops accuracy to 33.6% but PGD drops it all the way to 1.1%. PGD's iterative nature makes it far more effective.

**CIFAR-10 Results:**
```
ε=0/255   | FGSM: 84.4% | PGD: 84.4%   ← Clean
ε=1/255   | FGSM: 55.0% | PGD: 47.8%
ε=2/255   | FGSM: 34.1% | PGD: 15.4%
ε=4/255   | FGSM: 14.1% | PGD:  0.6%
ε=8/255   | FGSM:  8.8% | PGD:  0.0%   ← Total failure
```

CIFAR-10 is more vulnerable — even 1/255 ε (barely visible change) drops FGSM accuracy from 84% to 55%.

---

## Part 3 — The Gaussian Blur Defense

---

## Cell 20 — The Defense

```python
def gaussian_blur_defense(x, kernel_size=5, sigma=1.5):
    return gaussian_blur2d(x, kernel_size=(kernel_size, kernel_size), sigma=(sigma, sigma))
```

**`gaussian_blur2d`** — From kornia. Applies a Gaussian (bell-curve shaped) blur to every image in the batch.

**`kernel_size=5`** — The blur uses a 5×5 kernel. Each output pixel is a weighted average of its 5×5 neighbourhood in the input. Larger kernel = more blurring.

**`sigma=1.5`** — The width of the Gaussian bell curve. Higher sigma = wider spread = more blurring. `sigma=(sigma, sigma)` means the same spread in both x and y directions.

**Why does this seem to work?** Adversarial perturbations are high-frequency noise — they oscillate rapidly across adjacent pixels. Blurring is a low-pass filter — it suppresses high-frequency components. So the blur smooths out the adversarial noise, leaving a cleaner-looking image.

**Real-life analogy:** Adversarial noise is like whispering a specific word into someone's ear while they're in a crowd. Blurring is like putting the person in a noisy room — the whispered word gets drowned out. Works if they don't know you're whispering. Fails if you learn to shout in a frequency that cuts through the noise.

**Why kornia specifically?** `gaussian_blur2d` is **differentiable** — it has a PyTorch autograd implementation. This will be crucial in Part 4 when we compute gradients *through* the blur.

---

## Cell 21 — Non-Adaptive Evaluation (The False Sense of Security)

```python
blur_fn = lambda x: gaussian_blur_defense(x, kernel_size=5, sigma=1.5)
```

Create a lambda that applies the blur with fixed hyperparameters. This is the "deployed defense."

```python
acc_clean         = evaluate_model(mnist_model, mnist_test_loader)
acc_clean_blurred = evaluate_model(mnist_model, mnist_test_loader, defense_fn=blur_fn)
```

First, measure clean accuracy with and without blur. The model was trained on sharp images, so blurring reduces accuracy slightly: 99.10% → 96.29%. This is the **utility cost** of the defense — it slightly hurts normal users.

```python
fgsm_no_def  = evaluate_attack(mnist_model, mnist_test_loader,
                               lambda x,y: fgsm_attack(mnist_model, x, y, eps))
fgsm_with_def = evaluate_attack(mnist_model, mnist_test_loader,
                                lambda x,y: fgsm_attack(mnist_model, x, y, eps),
                                defense_fn=blur_fn)
```

**`fgsm_no_def`** — Attack crafted against the raw model, evaluated without defense.
**`fgsm_with_def`** — Same attack crafted against the raw model, but now the blur is applied before prediction.

This is **non-adaptive** evaluation: the attacker crafts the perturbation **without knowing the blur exists**, and then we apply the blur anyway.

**Results:**
```
Clean (no defense)                 | 99.10%
Clean + blur defense               | 96.29%
FGSM (ε=0.2) — no defense        | 33.55%
FGSM (ε=0.2) + blur defense      | 59.22%   ← "Defense works!"
PGD-40 (ε=0.2) — no defense     |  1.21%
PGD-40 (ε=0.2) + blur defense   | 50.66%   ← "Even PGD defeated!"
```

**The CISO's perspective:** "PGD would have broken our model (1.2% accuracy). With our blur defense, accuracy recovers to 50.7%! We're safe!"

**The reality:** The attacker was evaluated as if they **don't know the blur exists**. A real attacker would know. This evaluation measures **ignorance**, not robustness.

---

## Part 4 — Adaptive Attack via EoT

---

## Cell 23 — The EoT Concept

The EoT framework (Athalye et al., 2018) says: if the defense is differentiable, include it in the attack's forward pass. Instead of maximising:

$$\mathcal{L}(f(x_{adv}), y)$$

Maximise:

$$\mathcal{L}(f(\text{Blur}(x_{adv})), y)$$

Gradients now flow back through: loss → model → blur → pixels. The attacker learns what perturbations survive the blur.

**EoT-PGD update rule:**
$$x^{t+1} = \Pi_{\mathcal{B}(x,\epsilon)}\left(x^t + \alpha \cdot \text{sign}(\nabla_{x^t} \mathcal{L}(f(G_\sigma * x^t), y))\right)$$

**Analogy:** A spy knows the security camera has a blur filter. Instead of sneaking through in a way that only works in sharp images, they practice sneaking in specifically *in front of a blurred camera* until their disguise works even through blur.

---

## Cell 24 — EoT-PGD Attack

```python
def eot_pgd_attack(model, x, y, epsilon, alpha=0.01, num_steps=10,
                   defense_fn=None, random_start=True):
```

Same signature as `pgd_attack`, but with an extra `defense_fn` argument. If provided, the defense is included in the forward pass during attack optimisation.

```python
    if random_start:
        delta = torch.empty_like(x).uniform_(-epsilon, epsilon)
        x_adv = (x + delta).clamp(0, 1).detach()
    else:
        x_adv = x.clone().detach()
```

Identical random initialisation to standard PGD. Start from a random point in the epsilon-ball.

```python
    for step in range(num_steps):
        x_adv.requires_grad_(True)

        # ── KEY DIFFERENCE ──────────────────────────────────────────────────
        x_input = defense_fn(x_adv) if defense_fn is not None else x_adv
        # ────────────────────────────────────────────────────────────────────

        loss = F.cross_entropy(model(x_input), y)
        loss.backward()
```

**`x_input = defense_fn(x_adv)`** — This is the critical line. Before computing loss, we apply the defense to `x_adv`. The computation graph now includes:

```
x_adv → defense_fn (blur) → model → loss
```

When `loss.backward()` is called, gradients flow back through this entire chain:

```
∂loss/∂x_adv = ∂loss/∂model_output × ∂model_output/∂x_input × ∂x_input/∂x_adv
```

The last term, `∂x_input/∂x_adv`, is the gradient of the blur — **this is why kornia's differentiable blur is essential**. A non-differentiable blur (e.g., PIL blur) would break this gradient chain.

```python
        with torch.no_grad():
            x_adv = x_adv + alpha * x_adv.grad.sign()
            delta = torch.clamp(x_adv - x, -epsilon, epsilon)
            x_adv = (x + delta).clamp(0, 1)

    return x_adv.detach()
```

Identical projection step to standard PGD. The only difference was the forward pass — the update rule is the same.

**The insight:** The adversarial example `x_adv` is crafted in the *pre-blur* pixel space. It is designed so that `blur(x_adv)` still fools the model. The blur no longer removes the attack — the attack was designed around the blur.

---

## Cell 25 — Full MNIST Comparison

```python
eps    = 0.2
alpha  = eps / 10
steps  = 40
blur_fn = lambda x: gaussian_blur_defense(x, kernel_size=5, sigma=1.5)
```

Fix the epsilon, step size, and number of iterations. `alpha = eps/10 = 0.02` — each PGD step moves 2% of the total budget.

```python
# 3. PGD — with defense (non-adaptive: attacker ignorant of defense)
acc = evaluate_attack(mnist_model, mnist_test_loader,
                      lambda x,y: pgd_attack(mnist_model, x, y, eps, alpha, steps),
                      defense_fn=blur_fn)
print(f'  PGD-40 (ε={eps}) + blur [non-adaptive] | {acc:.2f}%   ← False safety!')
```

Attack crafted against raw model. Defense applied after. Attacker does NOT know about blur.

```python
# 4. EoT-PGD — adaptive (attacker knows about and optimises through defense)
acc = evaluate_attack(mnist_model, mnist_test_loader,
                      lambda x,y: eot_pgd_attack(mnist_model, x, y, eps, alpha, steps, defense_fn=blur_fn),
                      defense_fn=blur_fn)
print(f'  EoT-PGD-40 (ε={eps}) [ADAPTIVE]        | {acc:.2f}%   ← Defense bypassed!')
```

Attack crafted by optimising *through* the blur. Defense applied after (as always). Attacker knows about the blur and designs around it.

**Results:**
```
Clean images                           | 99.10%
PGD-40 (ε=0.2), no defense           |  1.05%
PGD-40 (ε=0.2) + blur [non-adaptive] | 50.27%   ← False safety!
EoT-PGD-40 (ε=0.2) [ADAPTIVE]        |  8.32%   ← Defense bypassed!
```

The blur appeared to restore accuracy from 1% to 50%. But the adaptive attacker drops it back to 8.32%. The defense provides almost no real protection.

---

## Cell 26 — CIFAR-10 Full Comparison

```python
eps_c  = 8/255
alpha_c = eps_c / 10
```

For CIFAR-10, standard epsilon is 8/255 ≈ 0.0314. This is the typical benchmark epsilon for CIFAR-10 robustness research. 8/255 is barely visible to the human eye.

**Results:**
```
Clean images                           | 85.08%
PGD-40 (ε=8/255), no defense          |  0.00%
PGD-40 (ε=8/255) + blur [non-adaptive]| 24.96%   ← False safety!
EoT-PGD-40 (ε=8/255) [ADAPTIVE]       |  0.43%   ← Defense bypassed!
```

Even stronger pattern on CIFAR-10. PGD destroys the undefended model (0%). The blur naively appears to restore it to 25%. The EoT adaptive attack destroys it again (0.43%). The blur has been completely defeated.

---

## Cell 27 — Sigma Sweep: Does Stronger Blur Help?

```python
sigma_values = [0.5, 1.0, 1.5, 2.0, 3.0]
```

Test five blur strengths. Higher sigma = more blurring.

```python
for sigma in sigma_values:
    bf = lambda x, s=sigma: gaussian_blur_defense(x, kernel_size=5, sigma=s)

    # Non-adaptive: PGD against clean model, then blur applied
    na = evaluate_attack(mnist_model, mnist_test_loader,
                         lambda x,y: pgd_attack(mnist_model, x, y, eps, alpha, 40),
                         defense_fn=bf, n_batches=5)

    # Adaptive: EoT-PGD through the blur
    ad = evaluate_attack(mnist_model, mnist_test_loader,
                         lambda x,y,b=bf: eot_pgd_attack(mnist_model, x, y, eps, alpha, 40, defense_fn=b),
                         defense_fn=bf, n_batches=5)
```

**`b=bf`** — Same closure trick as before: captures the current `bf` in the default argument so the lambda works correctly inside the loop.

**`n_batches=5`** — Only 5 batches to keep runtime manageable (5 × 256 = 1,280 samples).

**Results:**
```
σ=0.5 | Non-adaptive: high% | Adaptive: low%
σ=1.0 | Non-adaptive: high% | Adaptive: low%
σ=1.5 | Non-adaptive: high% | Adaptive: low%
σ=2.0 | Non-adaptive: high% | Adaptive: low%
σ=3.0 | Non-adaptive: high% | Adaptive: low%
```

**Key finding:** Regardless of how strong the blur is, the adaptive EoT attack defeats it. Increasing sigma makes the non-adaptive result look better (more naïve security) but the adaptive result stays low. The gap between the green line (non-adaptive) and the red line (adaptive) is the "illusion of security."

**Plot annotations:**
```python
ax.annotate('"Defense works!" (illusion)', ...)
ax.annotate('Adaptive attacker bypasses it', ...)
```

These are visual callouts that literally label the illusion vs reality on the plot.

---

## Cell 28 — Visualising EoT Perturbations

```python
x_pgd = pgd_attack(model, x_batch, y_batch, epsilon, alpha, num_steps=40)
x_eot = eot_pgd_attack(model, x_batch, y_batch, epsilon, alpha, num_steps=40, defense_fn=blur)
```

Generate two sets of adversarial examples: one from standard PGD, one from EoT-PGD.

```python
np.clip(10*(x_pgd[col]-x_batch[col]).cpu().permute(1,2,0).squeeze().numpy()+0.5, 0, 1)
```

**`x_pgd[col] - x_batch[col]`** — The perturbation delta for sample `col`. Values are tiny (max ε=0.2).

**`10 * (...) + 0.5`** — Amplify by 10× and shift by 0.5 to make it visible. The +0.5 maps 0 → grey, positive → brighter, negative → darker.

**`.cpu().permute(1,2,0).squeeze().numpy()`** — Move to CPU (from GPU), reorder channels from PyTorch (C,H,W) to matplotlib (H,W,C), remove batch dimension, convert to numpy.

**Visual insight:** Standard PGD perturbations look like pixel-level noise. EoT perturbations look slightly smoother — they are designed to *survive* the blur, so they tend to have slightly lower frequency components. After blurring, standard PGD perturbations are mostly destroyed; EoT perturbations survive.

---

## Cell 30 — Summary Table

```python
import pandas as pd
```

**`pandas`** — Data analysis library. Here used purely for formatting a nice table.

```python
results = {
    'Condition': [...],
    'Attacker knows defense?': [...],
    'Accuracy (MNIST)': []
}
```

A dictionary that will become a DataFrame. Each key becomes a column.

```python
eval_fns = [
    lambda: evaluate_model(mnist_model, mnist_test_loader),
    lambda: evaluate_model(mnist_model, mnist_test_loader, defense_fn=blur),
    lambda: evaluate_attack(mnist_model, mnist_test_loader, lambda x,y: fgsm_attack(mnist_model,x,y,eps)),
    ...
]
for fn in eval_fns:
    results['Accuracy (MNIST)'].append(f'{fn():.1f}%')
```

List of lambda functions, one per table row. Each is called in sequence and the result appended to the accuracy column. **`f'{fn():.1f}%'`** formats to 1 decimal place with a % sign.

**Final Table:**
```
Clean — no defense                  | N/A    | 99.1%
Clean — with blur defense           | N/A    | 96.3%
FGSM — no defense                   | No     | 33.6%
FGSM — with blur (non-adaptive)     | No     | 59.2%
PGD-40 — no defense                 | No     |  1.2%
PGD-40 — with blur (non-adaptive)   | No     | 50.4%
EoT-PGD-40 — with blur (ADAPTIVE)  | Yes    |  8.3%
```

The table tells the whole story. The blur defense recovers accuracy under non-adaptive evaluation (50.4%) but fails completely against the adaptive attacker (8.3%). The honest evaluation is the last row.

---

## Cell 31 — Final Bar Chart

```python
labels = ['Clean\n(no defense)', 'PGD\n(no defense)', 
          'PGD + blur\n(non-adaptive)', 'EoT-PGD + blur\n(adaptive)']
```

Four conditions that tell the complete story: baseline, pure attack, illusion of defense, reality of adaptive attack.

```python
colors = ['#3498DB', '#E74C3C', '#27AE60', '#E67E22']
```

Blue = clean, Red = attack, Green = (false) defense, Orange = adaptive attack. The visual colour coding reinforces the narrative.

```python
ax.annotate('"The defense works!" (false sense of security)', xy=(2, accs[2]+2), ...)
ax.annotate('Adaptive attacker bypasses defense', xy=(3, accs[3]+2), ...)
```

The chart literally labels the illusion and the reality with arrows pointing to the relevant bars.

---

## Part 5 — Discussion Questions (Answers)

### Q1 — Why must blur be differentiable?

The EoT attack requires computing ∂loss/∂x_adv, where loss flows through: x_adv → blur → model → loss. The chain rule requires ∂blur_output/∂x_adv to exist. A non-differentiable defense (median filtering, JPEG compression) has gradients that are either undefined or zero — the gradient chain breaks.

**BPDA (Backward Pass Differentiable Approximation, Athalye 2018):** When the defense is non-differentiable, replace it with a differentiable surrogate for the backward pass only. For example, approximate median filtering with a Gaussian blur during backpropagation. Gradients flow through the approximation, but the actual forward pass still uses the real non-differentiable defense.

### Q2 — Kerckhoffs's Principle

Kerckhoffs's Principle from cryptography states: "A system should be secure even if everything about the system, except the key, is public knowledge." Applied to ML: a defense should be secure even if the attacker knows exactly what it is. In practice, attackers can reverse-engineer defenses, read papers, or obtain the model — assuming they don't know is a dangerous assumption. Security must come from the mathematical properties of the defense, not from keeping it secret.

### Q3 — Sigma and the tradeoff

As blur strength (sigma) increases, clean accuracy decreases (the blurred images are degraded). But the adaptive attack still bypasses the defense. So increasing sigma makes things worse in two ways: worse clean accuracy *and* no improvement against adaptive attacks. The tradeoff is unbalanced — you pay utility costs for no real security gain.

A more principled approach: **adversarial training** trains the model to be inherently robust. The "defense" is baked into the model weights, not applied as a post-hoc filter.

### Q4 — Is adversarial training better?

Yes. Adversarial training (Madry 2018) solves the **minimax problem**:
$$\min_\theta \max_{\delta \in \mathcal{B}(0,\epsilon)} \mathcal{L}(f_\theta(x+\delta), y)$$

The model is trained on the *worst-case* adversarial examples. Robustness is embedded in the weights, not added as a filter. The attacker can know every detail — the model has still been trained to handle their strongest attacks. This is provably stronger.

### Q5 — Executive Summary for TechVault's CISO

1. **The blur defense is insufficient.** It was evaluated against attackers who didn't know it existed. A real attacker who knows the defense (which they will, through reverse engineering or published APIs) can craft perturbations that survive the blur using Expectation over Transformation — accuracy drops back to 8%, near-equivalent to no defense.

2. **A proper robustness evaluation must use adaptive attackers.** Any evaluation where the attacker is crafting perturbations without accounting for the deployed defense is measuring attacker ignorance, not model robustness. The standard is: evaluate against the strongest possible attacker who has full knowledge of the system.

3. **Recommendation:** Implement adversarial training (Madry 2018) combined with TRADES. These methods train the model to be inherently robust — there is no post-hoc filter for an attacker to bypass. Pair with randomised smoothing for certified guarantees on the robustness radius. Evaluate using AutoAttack (an ensemble of strong adaptive attacks) for unbiased robustness benchmarking.

---

## Cell 33 — Extension: Stochastic EoT (Exercise)

This cell has a `TODO` stub that is incomplete. Here is the completed implementation:

```python
def stochastic_eot_pgd(model, x, y, epsilon, alpha=0.01, num_steps=40,
                        sigma_range=(0.5, 2.5), n_samples=10):
    """
    EoT-PGD with STOCHASTIC transformations (random sigma at each step).
    
    Gradient is the average over n_samples random blur strengths:
    ∇ = (1/n) Σ ∇ L(f(Blur_σᵢ(x_adv)), y)
    """
    x_adv = x.clone().detach()
    x_adv = (x_adv + torch.empty_like(x_adv).uniform_(-epsilon, epsilon)).clamp(0, 1)

    for _ in range(num_steps):
        x_adv.requires_grad_(True)
        grad_sum = torch.zeros_like(x_adv)

        for _ in range(n_samples):
            # ✅ COMPLETED: sample a random sigma from sigma_range
            sigma = sigma_range[0] + torch.rand(1).item() * (sigma_range[1] - sigma_range[0])
            blur  = lambda x, s=sigma: gaussian_blur_defense(x, kernel_size=5, sigma=s)

            loss = F.cross_entropy(model(blur(x_adv)), y)
            loss.backward()
            grad_sum = grad_sum + x_adv.grad.detach()
            x_adv.grad = None  # reset for next sample

        avg_grad = grad_sum / n_samples
        with torch.no_grad():
            x_adv = x_adv + alpha * avg_grad.sign()
            delta = torch.clamp(x_adv - x, -epsilon, epsilon)
            x_adv = (x + delta).clamp(0, 1)

    return x_adv.detach()
```

### Line-by-line explanation of the completed section:

**`sigma = sigma_range[0] + torch.rand(1).item() * (sigma_range[1] - sigma_range[0])`**

- **`torch.rand(1)`** — Generate a single random number uniformly in [0, 1)
- **`.item()`** — Convert the 1-element tensor to a plain Python float
- **`sigma_range[0] + ... * (sigma_range[1] - sigma_range[0])`** — Rescale from [0,1) to [sigma_range[0], sigma_range[1]) = [0.5, 2.5)

This is standard uniform sampling from a range: `value = low + rand * (high - low)`.

**`blur = lambda x, s=sigma: gaussian_blur_defense(x, kernel_size=5, sigma=s)`**

Creates a blur function with the sampled sigma captured via default argument. A different sigma on every call to the inner loop.

**`grad_sum = grad_sum + x_adv.grad.detach()`**

Accumulate the gradient from this random sigma. We collect gradients from `n_samples=10` different blur strengths.

**`x_adv.grad = None`**

Reset the gradient to zero for the next sample. Unlike `optimizer.zero_grad()`, this sets the gradient to `None` entirely (slightly more memory efficient, but same effect for our purposes).

**`avg_grad = grad_sum / n_samples`**

Average the accumulated gradients. This implements:
$$\nabla_x \mathbb{E}_{\sigma \sim \mathcal{U}[0.5, 2.5]}[\mathcal{L}(f(G_\sigma * x), y)] \approx \frac{1}{n}\sum_{i=1}^{n}\nabla_x \mathcal{L}(f(G_{\sigma_i} * x), y)$$

**Why this is stronger:** Defenders might use a *random* sigma at deployment time (to make it harder to optimise through). Fixed-sigma EoT would be easy to defeat for a known sigma. Stochastic EoT finds perturbations that fool the model across the *entire range* of possible blur strengths — even when the defender randomises the sigma at runtime.

**Analogy:** The spy no longer practises sneaking through one specific camera blur setting. They practice through *all settings* — their disguise works no matter which blur setting the security team selects that day.

---

## Final Summary Table

| Concept | What it means | Real-life analogy |
|---------|--------------|-------------------|
| **Gaussian blur defense** | Blurs input before model to remove high-freq noise | Frosted glass at bank entrance |
| **Non-adaptive attack** | Attacker doesn't know the defense exists | Robber who doesn't know about frosted glass |
| **Non-adaptive evaluation** | Testing against ignorant attacker → false security | Security test with a naive robber — not realistic |
| **Kerckhoffs's Principle** | Security must hold even if attacker knows everything | Real security can't rely on secrecy of the method |
| **Differentiable defense** | Defense has gradients (kornia) → attacker can optimise through it | Glass you can mathematically see through |
| **EoT adaptive attack** | Include defense in forward pass → gradients flow through blur | Robber practices specifically in front of frosted glass |
| **Stochastic EoT** | Random defense parameters → average gradients across samples | Robber practices at every possible glass thickness |
| **BPDA** | Non-differentiable defense → use differentiable approximation for gradients | Practice with similar-enough glass when exact glass is unavailable |
| **Adversarial training** | True solution — train model on adversarial examples | Train the model to be a black belt, not install a locked door |

---

## Key Numerical Results

| Condition | MNIST | CIFAR-10 |
|-----------|-------|----------|
| Clean (no defense) | 99.1% | 85.1% |
| Clean + blur | 96.3% | ~84% |
| PGD (no defense) | 1.1% | 0.0% |
| PGD + blur (non-adaptive) | 50.3% | 25.0% |
| EoT-PGD + blur (adaptive) | **8.3%** | **0.4%** |

The 50.3% vs 8.3% gap on MNIST (and 25% vs 0.4% on CIFAR-10) is the entire lesson: **non-adaptive evaluation dramatically overstates the effectiveness of preprocessing defenses**.

---

## References

- Goodfellow et al. (2015) — *Explaining and Harnessing Adversarial Examples* — FGSM
- Madry et al. (2018) — *Towards Deep Learning Models Resistant to Adversarial Attacks* — PGD + adversarial training
- Athalye, Carlini & Wagner (2018) — *Obfuscated Gradients Give a False Sense of Security* — EoT, BPDA
- Carlini & Wagner (2017) — *Adversarial Examples Are Not Easily Detected* — adaptive attack methodology
