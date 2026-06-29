# `black_box_adversarial_attacks.ipynb` — Line-by-Line Beginner Explanation

## What is this file about?

All previous notebooks used **white-box attacks** — the attacker has full access to the model's architecture, weights, and gradients. But in the real world, you almost never have that. This notebook introduces **black-box attacks**, where the attacker has limited or no access to the model's internals.

The notebook covers three fundamentally different black-box strategies:

1. **Transferability attack** — craft an adversarial example on YOUR OWN model (which you DO have access to), then use it on the TARGET model. Zero queries to the target.
2. **NES attack (score-based)** — the target model returns probability scores but not gradients. Estimate gradients by querying the model many times with small random perturbations.
3. **Boundary Attack (decision-based)** — the hardest setting: the model only returns a yes/no answer (predicted label). No probabilities, no gradients.

**Threat model taxonomy:**

| Type | What attacker knows | Example |
|------|---------------------|---------|
| White-box | Architecture + weights + gradients | Internal security test |
| Transfer (black-box) | Nothing about target; has own surrogate | Attack cloud API with your own copy |
| Score-based (black-box) | Gets confidence scores back | AWS Rekognition confidence API |
| Decision-based (black-box) | Only gets class label | CAPTCHA pass/fail, malware yes/no |

**Real-life analogy:** Imagine trying to break into a safe.
- **White-box**: You have the blueprint and manufacture of the lock.
- **Transfer**: You practise on an identical safe you own, then apply what you learned.
- **Score-based**: You feel how much resistance the dial gives at each position (partial feedback).
- **Decision-based**: The safe just clicks "open" or "closed" — you only know success/failure.

---

## Cell 2 — Imports and Setup

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

torch.manual_seed(42)
np.random.seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'mps')
```

`from torch.utils.data import Subset` — Allows taking a subset of a dataset (e.g., just the first 1000 images). Useful for faster experimentation on large datasets.

`from tqdm import tqdm` — Adds progress bars to loops. `tqdm(my_list)` wraps any iterable and shows a progress bar in the terminal.

`warnings.filterwarnings('ignore')` — Suppresses deprecation warnings from libraries. Makes notebook output cleaner.

`torch.manual_seed(42)` — Sets PyTorch's random seed. Ensures reproducibility — same results every run. `42` is a conventional choice (a cultural reference; the number itself doesn't matter).

`np.random.seed(42)` — Sets NumPy's random seed separately (PyTorch and NumPy have independent random number generators).

---

## Cell 3 — Data Loading

```python
transform = transforms.Compose([transforms.ToTensor()])
mnist_train = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
mnist_test  = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
train_loader = DataLoader(mnist_train, batch_size=128, shuffle=True)
test_loader  = DataLoader(mnist_test,  batch_size=128, shuffle=False)
```

Standard MNIST loading — same as previous files. `ToTensor()` scales pixels to [0, 1]. 60,000 train, 10,000 test.

---

## Cell 5 — Four Deliberately Different Model Architectures

The core of the transferability experiment: train FOUR models with very different designs, then test whether adversarial examples on one fool the others.

### ModelA — Simple CNN (2 conv layers)

```python
class ModelA(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)    # no padding, stride=1
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))       # 28→26
        x = F.relu(self.conv2(x))       # 26→24
        x = F.max_pool2d(x, 2)          # 24→12, giving 64×12×12 = 9216
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        return self.fc2(x)
```

`nn.Conv2d(1, 32, 3, 1)` — 4 arguments: in_channels=1, out_channels=32, kernel_size=3, stride=1. **No padding** — so the spatial size shrinks by 2 each time (28→26→24).

`torch.flatten(x, 1)` — Flattens all dimensions from dimension 1 onwards. `64 × 12 × 12 = 9216` → a vector of 9216 values. Dimension 0 is the batch — don't flatten that.

`nn.Dropout(0.25)` and `nn.Dropout(0.5)` — Two different dropout rates: 25% and 50%. The second layer has higher dropout (50%) because fully connected layers tend to overfit more.

**Final test accuracy: 98.79%**

---

### ModelB — Deep CNN with BatchNorm (4 conv layers)

```python
class ModelB(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.bn1   = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.bn2   = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn3   = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(64, 64, 3, padding=1)
        self.bn4   = nn.BatchNorm2d(64)
        self.fc1 = nn.Linear(64 * 7 * 7, 256)
        self.fc2 = nn.Linear(256, 10)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))   # 28×28 (padding=1 preserves size)
        x = F.relu(self.bn2(self.conv2(x)))   # 28×28
        x = F.max_pool2d(x, 2)               # 14×14
        x = F.relu(self.bn3(self.conv3(x)))   # 14×14
        x = F.relu(self.bn4(self.conv4(x)))   # 14×14
        x = F.max_pool2d(x, 2)               # 7×7  → 64×7×7 = 3136
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)
```

**Key difference from ModelA:** BatchNorm after every conv layer. The pattern `bn(conv(x))` then `relu` is the standard order: normalize first, then activate. This makes training more stable.

**Architecture:** conv1→bn→conv2→bn→pool → conv3→bn→conv4→bn→pool → fc1→dropout→fc2

4 conv layers with consistent 32/64 channel sizes. After two MaxPool operations on a 28×28 image: 28→14→7. So `64 × 7 × 7 = 3136` before fc1.

**Final test accuracy: 99.02%**

---

### ModelC — Wide CNN (fewer, bigger filters)

```python
class ModelC(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 128, 5, padding=2)   # 128 large-filter channels
        self.conv2 = nn.Conv2d(128, 256, 5, padding=2)  # 256 large-filter channels
        self.fc1 = nn.Linear(256 * 7 * 7, 512)
        self.fc2 = nn.Linear(512, 10)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = F.relu(self.conv1(x))    # 1→128, 5×5 filter
        x = F.max_pool2d(x, 2)      # 28→14
        x = F.relu(self.conv2(x))   # 128→256, 5×5 filter
        x = F.max_pool2d(x, 2)      # 14→7
        x = torch.flatten(x, 1)     # 256×7×7 = 12544
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)
```

**What "wide" means:** Instead of many layers, uses few layers with many filters (128, 256) and larger 5×5 kernels. The 5×5 kernel sees a larger neighbourhood per pixel — captures coarser patterns.

`padding=2` with kernel 5 → `(5-1)/2 = 2` → same-size output (28 stays 28). This is the "same" padding convention.

**Why different architectures?** For transferability experiments, we want architectures that are genuinely different — different depths (2 vs 4 conv layers), different widths (32→64 vs 128→256), different kernel sizes (3×3 vs 5×5), with and without BatchNorm.

**Final test accuracy: 99.25%**

---

### ModelD — Pure MLP (no convolutions)

```python
class ModelD(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 512)    # 28×28=784 pixels → 512
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, 10)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = torch.flatten(x, 1)   # Flatten the 28×28 image to 784
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = F.relu(self.fc3(x))
        return self.fc4(x)
```

**No convolutions at all.** This is a pure Multi-Layer Perceptron — just dense (fully-connected) layers. Every pixel is connected to every neuron in the first layer. No spatial awareness — doesn't know that adjacent pixels are related.

`x = torch.flatten(x, 1)` — Flattens the image from `(batch, 1, 28, 28)` to `(batch, 784)`. MLP needs a flat vector.

**Why include this?** ModelD uses completely different computation from the CNNs. CNNs exploit local spatial structure; MLP treats every pixel independently. If adversarial examples transfer TO/FROM MLP, it suggests the vulnerability is in the DATA, not in the architecture-specific computations.

**Final test accuracy: 98.03%** (lower than CNNs — expected, as MLP lacks spatial reasoning).

---

## Cell 6 — train_model(): Universal Training Function

```python
def train_model(model, train_loader, test_loader, epochs=5, lr=0.001, verbose=True):
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(epochs):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        
        if verbose:
            model.eval()
            correct, total = 0, 0
            with torch.no_grad():
                for images, labels in test_loader:
                    outputs = model(images.to(device))
                    _, predicted = outputs.max(1)
                    correct += (predicted == labels.to(device)).sum().item()
                    total += labels.size(0)
            print(f'Epoch {epoch+1}/{epochs}: Test Accuracy = {100*correct/total:.2f}%')
    
    return model
```

A reusable function that trains ANY model (A, B, C, or D) with the same loop. Takes the model as a parameter — this is clean, modular code.

`outputs.max(1)` — Returns `(values, indices)` along dimension 1. We use `_` for the values (discarded) and `predicted` for the indices (class with highest score).

**All four models trained to ~98–99% in just 5 epochs** — MNIST is a relatively easy task.

---

## Part 2: Transferability-Based Black-Box Attacks

### Why Transferability Exists

The key insight, from the notebook markdown:

> Models trained on the same data learn **similar decision boundaries**, because adversarial examples exploit regions near these boundaries. Models learn similar "non-robust features" that are predictive but easily manipulated.

**Analogy:** Imagine four different chefs all trained on the same recipe book. Even if they learned slightly different techniques, they all learned to judge "is this cooked?" using similar visual cues. A fake "cooked" appearance (adversarial image) that fools one chef tends to fool others — because they all learned to look for the same indicators.

---

## Cell 10 — FGSM and PGD Attacks (Same as Before)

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

Same FGSM from previous notebooks — standard white-box attack. Here it's used on a SURROGATE model to generate examples that will be tested on TARGET models.

The PGD function is also the same — multi-step version with random start and projection.

---

## Cell 11 — evaluate_transferability(): Measuring the Transfer

```python
def evaluate_transferability(source_model, target_model, test_loader, attack_fn, 
                             epsilon, num_batches=10):
    source_model.eval()
    target_model.eval()
    
    clean_correct, whitebox_correct, transfer_correct = 0, 0, 0
    total = 0
    
    for batch_idx, (images, labels) in enumerate(test_loader):
        if batch_idx >= num_batches:
            break
        
        images, labels = images.to(device), labels.to(device)
        adv_images = attack_fn(source_model, images, labels, epsilon)
        
        with torch.no_grad():
            # Clean accuracy on target
            clean_preds = target_model(images).max(1)[1]
            clean_correct += (clean_preds == labels).sum().item()
            
            # White-box: source model on adversarial
            wb_preds = source_model(adv_images).max(1)[1]
            whitebox_correct += (wb_preds == labels).sum().item()
            
            # Transfer: target model on adversarial
            transfer_preds = target_model(adv_images).max(1)[1]
            transfer_correct += (transfer_preds == labels).sum().item()
            
            total += labels.size(0)
    
    return {
        'clean_acc': 100 * clean_correct / total,
        'whitebox_acc': 100 * whitebox_correct / total,
        'transfer_acc': 100 * transfer_correct / total
    }
```

`attack_fn(source_model, images, labels, epsilon)` — The attack is generated on the SOURCE model (the surrogate). This uses white-box access to the surrogate.

Three accuracy measurements:
1. **`clean_acc`** — Target model on clean images (baseline).
2. **`whitebox_acc`** — Source model on adversarial images (how well the attack works on the model it was crafted for).
3. **`transfer_acc`** — Target model on adversarial images (the transfer success). If this is lower than clean_acc, the transfer attack worked.

`if batch_idx >= num_batches: break` — Only process `num_batches=10` batches (1280 images). Faster evaluation for the experiment.

---

## Cell 12 — compute_transferability_matrix(): The 4×4 Grid

```python
def compute_transferability_matrix(models, test_loader, attack_fn, epsilon, num_batches=10):
    model_names = list(models.keys())
    n_models = len(model_names)
    
    transfer_matrix = np.zeros((n_models, n_models))  # 4×4 grid
    
    for i, source_name in enumerate(model_names):
        for j, target_name in enumerate(model_names):
            results = evaluate_transferability(
                models[source_name], models[target_name],
                test_loader, attack_fn, epsilon, num_batches
            )
            transfer_matrix[i, j] = 100 - results['transfer_acc']  # success RATE
            
            print(f"Source: {source_name[:15]} → Target: {target_name[:15]} | "
                  f"Attack Success: {transfer_matrix[i,j]:.1f}%")
    
    return transfer_matrix, model_names
```

`transfer_matrix = np.zeros((4, 4))` — A 4×4 grid. Row i = source (surrogate) model. Column j = target (victim) model. Cell [i,j] = attack success rate when using model i to attack model j.

`transfer_matrix[i, j] = 100 - results['transfer_acc']` — Converts accuracy to **attack success rate**. If the target model gets 38.6% accuracy under attack, the attack success rate = 61.4%.

**The 16 experiments** — All 4×4 = 16 combinations of (source, target):
- Diagonal [i, i] = attack your own model = **white-box** (always strongest).
- Off-diagonal [i, j] where i≠j = transfer attack.

---

## FGSM Transferability Matrix Results (ε=0.2)

```
Source: Model A → Target: Model A | Success: 57.2%   ← white-box (weak FGSM)
Source: Model A → Target: Model B | Success: 61.4%   ← transfer: A→B works well!
Source: Model A → Target: Model C | Success: 22.9%   ← transfer: A→C weak
Source: Model A → Target: Model D | Success: 43.7%   ← transfer: A→D medium

Source: Model D → Target: Model A | Success: 12.3%   ← MLP attacks CNN: poor
Source: Model D → Target: Model B | Success: 60.9%   ← MLP attacks CNN: good!
Source: Model D → Target: Model D | Success: 97.1%   ← MLP attacks itself: very effective
```

**Key patterns:**
1. **Diagonal (white-box) is usually highest** — crafting the attack on your own model works best.
2. **CNN-to-CNN transfer is decent** (22–61%) — models using the same features are vulnerable to each other.
3. **MLP transfers poorly to CNNs** (7–12%) — MLP computes completely different features; its adversarial directions don't align with CNN vulnerabilities.
4. **MLP attacks itself very effectively** (97.1%) — white-box on MLP is strong, because FGSM is very effective for linear-style models.

---

## PGD Transferability Matrix Results (ε=0.2, 20 steps)

```
Source: Model A → Target: Model A | Success: 99.3%   ← white-box PGD: devastating
Source: Model A → Target: Model B | Success: 74.6%   ← higher than FGSM transfer!
Source: Model A → Target: Model C | Success: 32.4%
Source: Model D → Target: Model A | Success: 10.6%   ← actually LESS than FGSM
Source: Model D → Target: Model D | Success: 99.9%
```

**Interesting observation:** PGD is much better than FGSM at white-box attacks (99.3% vs 57.2%). But PGD DOESN'T always transfer better than FGSM:
- Model D (MLP) attacking Model A: FGSM=12.3%, PGD=10.6% — PGD slightly WORSE.

**Why?** PGD is optimised so specifically for the source model that the adversarial example "overfits" to that model's exact decision boundary. FGSM's simpler perturbation may be less effective on the source but more general — it doesn't exploit model-specific quirks as much.

The notebook markdown notes: "Stronger attacks optimized for a specific model may overfit to that model's decision boundary."

**Analogy:** A master lockpick (PGD) trained specifically for lock A might be TOO specific — the technique doesn't generalise to lock B. A simpler pick (FGSM) that works on both is actually better for transferability, even though it's weaker on the original lock.

---

## Transferability Summary Statistics

```python
fgsm_off_diag = fgsm_matrix[~np.eye(4, dtype=bool)].mean()
pgd_off_diag  = pgd_matrix[~np.eye(4, dtype=bool)].mean()
```

`~np.eye(4, dtype=bool)` — `np.eye(4, dtype=bool)` is a 4×4 identity matrix of True/False. `~` inverts it. So `~np.eye` is True everywhere EXCEPT the diagonal. This selects the 12 off-diagonal transfer entries.

`.mean()` — Average transfer success rate across all 12 cross-model pairs.

**Results:**
- FGSM average off-diagonal: ~35-40% transfer success
- PGD average off-diagonal: ~35-45% transfer success

---

## Part 3: NES Attack — Estimating Gradients Without Access

### The Core Idea

NES (Natural Evolution Strategies) answers: **"How do I compute the gradient when I can't call `loss.backward()`?"**

The mathematical answer uses random sampling. Instead of computing the exact gradient ∇L(x), we ESTIMATE it:

$$\nabla_x L(x) \approx \frac{1}{n \sigma} \sum_{i=1}^{n} L(x + \sigma u_i) \cdot u_i$$

- `u_i` = random Gaussian vectors (random directions to probe)
- `σ` = tiny step size (sigma, how far to probe)
- `n` = number of random samples

**Plain English:** Poke the function in many random directions. If poking in direction u makes the loss go UP, then u is approximately the direction of the gradient. Average all these probes to get a gradient estimate.

**Antithetic sampling** makes it more efficient:
$$\approx \frac{1}{n\sigma} \sum_{i=1}^{n/2} [L(x + \sigma u_i) - L(x - \sigma u_i)] \cdot u_i$$

For each direction `u`, probe BOTH `+u` and `-u`. The DIFFERENCE `L(+u) - L(-u)` tells you the gradient direction better than either alone (reduces statistical noise).

**Analogy:** You're blindfolded on a hill. To find "uphill":
1. Take 50 short steps in 50 random directions, feeling if you went up or down.
2. The directions where you went UP (positive elevation change) are likely "uphill."
3. Average them all → approximate gradient.
NES does this in pixel space, with thousands of random pixel directions.

---

## Cell 21 — NESAttack Class

```python
class NESAttack:
    def __init__(self, model, epsilon, n_samples=100, sigma=0.001, 
                 learning_rate=0.01, max_queries=10000):
        self.model = model
        self.epsilon = epsilon
        self.n_samples = n_samples     # How many random probes per gradient estimate
        self.sigma = sigma             # How far to probe (tiny step size)
        self.learning_rate = learning_rate  # How big a step to take after estimating gradient
        self.max_queries = max_queries
        self.query_count = 0
```

`n_samples=100` — 100 random directions per gradient estimate. More samples = better estimate but more queries.

`sigma=0.001` — Very tiny perturbation for the probe. Just enough to measure the loss difference, not so much that we're measuring a different point.

`learning_rate=0.01` — Step size for the adversarial update (separate from sigma). After estimating the gradient, we take a step of 0.01 in that direction.

`max_queries=10000` — Budget cap. If we can't fool the model within 10,000 queries, give up.

---

### _query_model() — Simulating Black-Box API Access

```python
def _query_model(self, images):
    """Query model and return log probabilities (simulating API access)."""
    self.query_count += images.size(0)
    with torch.no_grad():
        outputs = self.model(images)
        return F.log_softmax(outputs, dim=1)
```

`self.query_count += images.size(0)` — Tracks how many images we've queried (one query = one image). This simulates the real-world cost of API calls.

`torch.no_grad()` — No gradients! In a real black-box scenario, we CAN'T get gradients. We only get the output probabilities.

`F.log_softmax(outputs, dim=1)` — Returns log-probabilities. The model's raw scores (logits) are converted to probability distribution (softmax), then log is applied. Used because log-probabilities are numerically more stable.

**This is the ONLY way we "see" the model** — just these output probabilities. No peek at weights or gradients.

---

### _compute_loss()

```python
def _compute_loss(self, images, labels):
    log_probs = self._query_model(images)
    return -log_probs[range(len(labels)), labels]
```

`-log_probs[range(len(labels)), labels]` — For each image, picks the log-probability of the TRUE class. The negative makes it a loss (we want to MAXIMISE this, i.e., make the model LESS confident in the true class).

`log_probs[range(len(labels)), labels]` — Fancy indexing: for batch of 4 images with labels [3, 7, 1, 9], this picks `log_probs[0,3], log_probs[1,7], log_probs[2,1], log_probs[3,9]` — the probability of the correct class for each image.

---

### _estimate_gradient() — The NES Core

```python
def _estimate_gradient(self, image, label):
    image = image.unsqueeze(0)   # Add batch dimension: (1,1,28,28)
    label = label.unsqueeze(0)
    
    gradient_estimate = torch.zeros_like(image)
    n_pairs = self.n_samples // 2  # e.g., 50 pairs for n_samples=100
    
    for _ in range(n_pairs):
        u = torch.randn_like(image)  # Random Gaussian direction
        
        image_plus  = torch.clamp(image + self.sigma * u, 0, 1)
        image_minus = torch.clamp(image - self.sigma * u, 0, 1)
        
        loss_plus  = self._compute_loss(image_plus, label)
        loss_minus = self._compute_loss(image_minus, label)
        
        # Antithetic gradient: difference × direction
        gradient_estimate += (loss_plus - loss_minus).item() * u
    
    gradient_estimate /= (2 * self.sigma * n_pairs)  # Normalize
    return gradient_estimate.squeeze(0)
```

`u = torch.randn_like(image)` — Random Gaussian vector: same shape as the image (1×28×28), each pixel drawn from Normal(0,1). This is the random direction we probe.

`image + self.sigma * u` — Tiny step in direction u. With sigma=0.001, we move each pixel by ~0.001 × random_value — essentially invisible.

`loss_plus - loss_minus` — The DIFFERENCE in loss between +u and -u directions. A large positive difference means loss increases more in the +u direction → +u is approximately the gradient direction.

`(loss_plus - loss_minus).item()` — A scalar: how much the loss changes. `.item()` converts from tensor to Python float.

`(loss_plus - loss_minus).item() * u` — Weight the direction u by how much the loss changed. If the loss increased a lot in direction u, we weight u heavily in our gradient estimate.

`gradient_estimate /= (2 * self.sigma * n_pairs)` — Normalisation factor from the NES math. Makes the estimate consistent regardless of sigma and n_pairs.

**Query cost per call:** 2 × n_pairs = n_samples queries (one for `+u` and one for `-u` per pair).

---

### attack() — The Full NES Attack Loop

```python
def attack(self, image, label, verbose=False):
    self.query_count = 0
    image = image.clone().to(device)
    label = label.clone().to(device)
    
    adv_image = image.clone()
    best_adv = image.clone()
    best_loss = float('-inf')
    
    iteration = 0
    
    while self.query_count < self.max_queries:
        # Check if already misclassified
        with torch.no_grad():
            pred = self.model(adv_image.unsqueeze(0)).argmax(1).item()
        
        if pred != label.item():
            return adv_image, True, self.query_count   # SUCCESS
        
        # Estimate gradient
        grad_estimate = self._estimate_gradient(adv_image, label)
        
        # FGSM-style step using estimated gradient
        adv_image = adv_image + self.learning_rate * grad_estimate.sign()
        
        # Project onto epsilon ball
        perturbation = torch.clamp(adv_image - image, -self.epsilon, self.epsilon)
        adv_image = torch.clamp(image + perturbation, 0, 1)
        
        # Track best
        current_loss = self._compute_loss(adv_image.unsqueeze(0), label.unsqueeze(0)).item()
        if current_loss > best_loss:
            best_loss = current_loss
            best_adv = adv_image.clone()
        
        iteration += 1
    
    return best_adv, success, self.query_count
```

`while self.query_count < self.max_queries:` — Keep attacking until either success or budget exhausted.

`pred = self.model(adv_image.unsqueeze(0)).argmax(1).item()` — Check current prediction. Note: this is a "free" check — uses the model but we're tracking it as part of overall budget.

`if pred != label.item(): return ..., True, ...` — If misclassified → attack succeeded! Return early.

`adv_image + self.learning_rate * grad_estimate.sign()` — NES uses FGSM-style update: take the SIGN of the gradient estimate (not the full magnitude). This is more stable and still effective.

`torch.clamp(adv_image - image, -self.epsilon, self.epsilon)` — Same projection as PGD: keep total perturbation within L∞ ball of radius ε.

`if current_loss > best_loss: best_adv = adv_image.clone()` — Track the best adversarial we've found so far (most confusing for the model), in case we hit the query budget before fully succeeding.

---

## NES Results

```
Progress: 10/30 images, Success rate: 60.0%
Progress: 20/30 images, Success rate: 40.0%
Progress: 30/30 images, Success rate: 43.3%

NES Attack Results:
  Success Rate: 43.3%
  Average Queries: 3973
  Median Queries: 5049
```

**43.3% success** using only probability outputs (no gradients). Each successful attack required ~4000 queries on average.

**Compare with white-box:** FGSM needs 1 query and gets ~95% success. NES needs ~4000 queries and gets 43% success. The cost of black-box access is:
- ~4000× more queries
- ~50% less effective

Still remarkable that this works at all — estimating a gradient in 28×28=784 dimensions using only ~50-100 random probes per step.

---

## Part 4: Boundary Attack — Only "Yes or No"

### The Hardest Setting

```
Decision-based: Model returns ONLY the predicted class label.
No probabilities. No gradient. Just "it's a 3" or "it's a 7".
```

Real examples: CAPTCHA (right/wrong), face verification (match/no match), malware detection (safe/dangerous).

### The Algorithm (Plain English)

**Completely different from FGSM/PGD/NES:**

1. **Start from the other side.** Begin with an image already classified WRONG (e.g., pure random noise that happens to be classified as "7" when we want to fool the "3" classifier).
2. **Walk along the decision boundary.** Take tiny steps — some random sideways (exploring the boundary), some toward the original image (reducing the perturbation). Only keep steps where you stay misclassified.
3. **Converge.** Over thousands of iterations, the adversarial image gets closer and closer to the original while staying misclassified.

**The L2 metric:** Unlike FGSM/PGD which use L∞ (limit each pixel), Boundary Attack minimises L2 (total Euclidean distance from original to adversarial).

---

## Cell 27 — BoundaryAttack Class

```python
class BoundaryAttack:
    def __init__(self, model, max_queries=10000, orthogonal_step=0.01, source_step=0.01):
        self.model = model
        self.max_queries = max_queries
        self.orthogonal_step = orthogonal_step  # How far to explore sideways
        self.source_step = source_step           # How far to step toward original
        self.query_count = 0
```

`orthogonal_step=0.01` — Each iteration, take a step of 0.01 × current_distance perpendicular to the "original → adversarial" direction. Explores the decision boundary.

`source_step=0.01` — Each iteration, take a step of 0.01 × current_distance toward the original image. Reduces the perturbation.

---

### _query_model(): ONLY Hard Labels

```python
def _query_model(self, image):
    self.query_count += 1
    with torch.no_grad():
        output = self.model(image.unsqueeze(0))
        return output.argmax(1).item()
```

Returns just a single integer — the predicted class. No probabilities, no confidence. This is the strict decision-based black-box setting.

---

### _initialize_adversarial(): Find a Starting Point

```python
def _initialize_adversarial(self, original, true_label):
    # Try random noise
    for _ in range(100):
        random_img = torch.rand_like(original)
        if self._is_adversarial(random_img, true_label):
            return random_img
    
    # Try blending with random noise
    for alpha in np.linspace(0.1, 1.0, 20):
        blended = alpha * torch.rand_like(original) + (1 - alpha) * original
        blended = torch.clamp(blended, 0, 1)
        if self._is_adversarial(blended, true_label):
            return blended
    
    return None
```

`torch.rand_like(original)` — Creates uniformly random image (all pixels in [0,1]). This is effectively random noise.

`self._is_adversarial(random_img, true_label)` — Queries the model: does it misclassify this noise? On a 10-class problem, random noise has ~10% chance of being "adversarial" just by chance.

`blended = alpha * random + (1 - alpha) * original` — Mix the original with increasing amounts of noise. At alpha=1 it's pure noise; at alpha=0 it's the original. We binary-search for the threshold where mixing causes misclassification.

**Why start from an already-adversarial point?** The algorithm NEEDS to stay on the adversarial side while approaching the original. Starting from the original (correctly classified) and moving to the adversarial side is the OPPOSITE of what Boundary Attack does — it starts AT the adversarial point and moves TOWARD the original.

---

### _binary_search_boundary(): Find the Exact Decision Boundary

```python
def _binary_search_boundary(self, original, adversarial, true_label, tolerance=1e-4):
    low = 0.0   # Toward original (may be correctly classified)
    high = 1.0  # Toward adversarial (definitely misclassified)
    
    while high - low > tolerance:
        mid = (low + high) / 2
        candidate = (1 - mid) * original + mid * adversarial
        candidate = torch.clamp(candidate, 0, 1)
        
        if self._is_adversarial(candidate, true_label):
            high = mid  # Can get closer to original
        else:
            low = mid   # Went too close, back off
    
    final = (1 - high) * original + high * adversarial
    return torch.clamp(final, 0, 1)
```

Binary search between `original` (alpha=0) and `adversarial` (alpha=1) to find the exact boundary. At each step, test the midpoint:
- If midpoint is still adversarial → can go closer to original (shrink high)
- If midpoint is now correctly classified → went too far → back off (raise low)

After the loop, `high` is the minimum mixing ratio that stays adversarial → the point closest to the original that's still misclassified.

**Queries used:** `log2(1/tolerance)` per binary search ≈ `log2(1/0.0001)` ≈ 13 queries.

---

### _orthogonal_perturbation(): Gram-Schmidt Orthogonalisation

```python
def _orthogonal_perturbation(self, direction, shape):
    perturbation = torch.randn(shape, device=direction.device)
    
    direction_flat = direction.view(-1)
    perturbation_flat = perturbation.view(-1)
    
    # Gram-Schmidt: remove the component of perturbation in the direction of 'direction'
    direction_norm = direction_flat / (direction_flat.norm() + 1e-12)
    perturbation_flat = perturbation_flat - \
        (perturbation_flat @ direction_norm) * direction_norm
    
    perturbation_flat = perturbation_flat / (perturbation_flat.norm() + 1e-12)
    return perturbation_flat.view(shape)
```

`perturbation = torch.randn(shape)` — Start with a completely random perturbation.

`direction_flat / direction_flat.norm()` — Normalise the direction vector (unit vector).

`perturbation_flat @ direction_norm` — Dot product: how much of the random perturbation is "parallel" to our direction.

`perturbation_flat - (dot_product) * direction_norm` — **Gram-Schmidt orthogonalisation:** subtract the parallel component, leaving only the perpendicular part.

**Why orthogonal?** We want to explore the decision BOUNDARY without moving toward or away from the original. Moving exactly perpendicular to the "original → adversarial" direction keeps us at the same distance from the original while exploring the boundary sideways.

**Analogy:** You're walking along a cliff edge (boundary) toward a destination (original image). Taking a perpendicular step means stepping SIDEWAYS along the cliff — neither moving toward your destination nor falling off.

---

### attack() — The Boundary Attack Loop

```python
def attack(self, original, true_label, verbose=False):
    # 1. Find initial adversarial (starting point)
    adversarial = self._initialize_adversarial(original, true_label)
    
    # 2. Binary search to boundary
    adversarial = self._binary_search_boundary(original, adversarial, true_label)
    
    best_adversarial = adversarial.clone()
    best_distance = (adversarial - original).norm().item()
    
    while self.query_count < self.max_queries:
        direction = original - adversarial  # Direction FROM adversarial TO original
        distance = direction.norm().item()
        
        # Step 1: Orthogonal exploration step
        orthogonal = self._orthogonal_perturbation(direction, original.shape)
        orthogonal_step_size = self.orthogonal_step * distance
        candidate = adversarial + orthogonal_step_size * orthogonal
        
        # Step 2: Source step (toward original)
        source_step_size = self.source_step * distance
        candidate = candidate + source_step_size * direction / distance
        candidate = torch.clamp(candidate, 0, 1)
        
        # Accept only if still adversarial
        if self._is_adversarial(candidate, true_label):
            adversarial = candidate
            new_distance = (adversarial - original).norm().item()
            if new_distance < best_distance:
                best_distance = new_distance
                best_adversarial = adversarial.clone()
    
    return best_adversarial, True, self.query_count, best_distance, distances
```

`direction = original - adversarial` — The vector pointing FROM the current adversarial position TOWARD the original image. This is the "home direction."

`orthogonal_step_size = self.orthogonal_step * distance` — The step size SCALES with the current distance. When you're far from the original, you can afford bigger sideways steps. When you're close, step cautiously.

**Combined step:**
1. `candidate = adversarial + orthogonal_step_size * orthogonal` — Sideways step (explore boundary).
2. `candidate = candidate + source_step_size * direction / distance` — Step toward original (reduce perturbation). `direction / distance` = unit vector toward original.

`if self._is_adversarial(candidate, true_label):` — Only ONE query per iteration to check if the step is still adversarial. If yes, accept. If no, reject and try again next iteration.

`if new_distance < best_distance: best_adversarial = ...` — Track the closest adversarial we've found.

---

## Boundary Attack Results

```
Success Rate: 100.0%
Average Queries: 5000
Average L2 Distance: 8.7567
```

**100% success!** But used ALL 5000 queries per image (hit the budget every time). The L2 distance of 8.76 is large — the adversarial example is still far from the original. Given more queries, it would converge closer.

**Why 100% success?** Boundary Attack always succeeds eventually (given enough queries) because it starts from a guaranteed adversarial point and converges. It's more about EFFICIENCY (how few queries to reach a small perturbation) than success rate.

---

## Cell 33 — Comprehensive Attack Comparison

```
Attack                    | Access      | Queries | Success Rate
FGSM (White-box)          | Gradients   | 1       | 95.0%
PGD (White-box)           | Gradients   | 20      | 99.0%
Transfer (FGSM)           | Surrogate   | 0       | 61.4%
Transfer (PGD)            | Surrogate   | 0       | 74.6%
NES (Score-based)         | Probs       | ~3000   | 43.3%
Boundary (Decision-based) | Labels Only | ~4000   | 100.0%
```

`fgsm_matrix[0, 1]` — Takes the [A→B] cell from the FGSM transferability matrix. This is the transfer attack from ModelA to ModelB.

`~np.eye(4, dtype=bool)` — Selects off-diagonal elements.

**The fundamental trade-off table:**

| Less access → | More queries needed, less effective per query |
|---|---|
| White-box (gradients) | 1-20 queries, strongest |
| Score-based (probabilities) | Thousands of queries, medium |
| Decision-based (labels only) | Thousands of queries, weakest per query |

**Transfer attacks don't fit neatly:** They need 0 queries to the target (but require a surrogate model and training data). Success depends on how similar the surrogate is to the target.

---

## Cell 34 — Visual Comparison: Log Scale for Queries

```python
query_costs = [1, 20, 0.1, 0.1, 3000, 4000]  # 0.1 for transfer (essentially free)
axes[1].set_yscale('log')
```

`set_yscale('log')` — Logarithmic y-axis. Necessary because the range spans from 0.1 to 4000 — a factor of 40,000. On a linear scale, the first two bars (1 and 20) would be invisible next to 4000. Log scale shows all values meaningfully.

`0.1` for transfer attacks — They use 0 queries to the target, but `0` would be undefined on log scale (log(0) = -∞). Using 0.1 as a stand-in for "essentially free."

---

## Security Implications (from Part 6 Discussion)

**No model is safe:** Even with only yes/no output (Boundary Attack), 100% eventual success.

**Query monitoring:** Black-box attacks need THOUSANDS of queries. A normal user makes tens or hundreds of queries. Monitoring for anomalous query volumes can flag attacks.

**Transferability is fundamental:** It means you don't need access to the target at all — just train a similar model yourself. If the target was trained on ImageNet, train your own on ImageNet as a surrogate.

**Defense-in-depth:**
- Adversarial training → helps against all attacks
- Returning less information (just labels, not probabilities) → helps against score-based, not decision-based
- Query rate limits → slows but doesn't prevent
- Randomisation (add noise to outputs) → disrupts gradient estimation in NES

---

## Summary — Key Concepts

| Concept | Code | Meaning |
|---------|------|---------|
| White-box | `loss.backward(); grad.sign()` | Full gradient access |
| Transferability | `attack_fn(source); target(adv)` | Crafted on surrogate, tested on target |
| Transferability matrix | `np.zeros((4,4))` | 4×4 grid of source→target success |
| NES gradient estimate | `Σ [L(x+σu) - L(x-σu)] * u` | Random probes approximate gradient |
| Antithetic sampling | `image_plus / image_minus` | Probe +u and -u to reduce variance |
| Decision-based | `output.argmax(1).item()` | Only hard label returned |
| Binary search | `(1-mid)*orig + mid*adv` | Find exact decision boundary |
| Gram-Schmidt | `v - (v·d)d` | Make a vector perpendicular to another |
| Query budget | `self.query_count < self.max_queries` | Finite API cost limit |
| L2 distance | `(adv - orig).norm()` | Euclidean distance of perturbation |
