# Data Poisoning Attacks on MNIST
## Notebook: `Poisoning_Attacks_MNIST.ipynb`

---

## The Big Picture — What Is This Notebook About?

All previous notebooks were about **inference-time attacks** — the model is already trained, and an attacker tries to fool it with specially crafted inputs. Poisoning is fundamentally different: **the attack happens at training time**, before the model even exists.

**The core idea:** If you can corrupt the training data, you corrupt the model that learns from it. The model isn't hacked directly — the *data it learned from* was poisoned.

**Real-life analogy:** Imagine training a new doctor by having them read thousands of medical case files. If someone secretly inserted fake case files (e.g., "cough = healthy, not lung cancer") before the doctor studied them, the doctor would learn wrong lessons. The doctor wasn't hacked — their education was.

This notebook implements **four distinct poisoning strategies**, from crude and obvious to sophisticated and nearly undetectable:

| Attack | What changes? | How detectable? |
|--------|--------------|-----------------|
| Label Flipping | Only labels | Moderate — features don't match labels |
| Backdoor (BadNets) | Images + labels | Moderate — labels are wrong |
| Clean-Label Backdoor | Only images | Very hard — labels are correct |
| Gradient Matching | Only images | Very hard — labels correct, tiny changes |

---

## Cell 2 — Imports

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, ConcatDataset
import torchvision
import torchvision.transforms as transforms
```

Standard PyTorch stack. Two new imports worth noting:

**`TensorDataset`** — Creates a PyTorch dataset from raw tensors (instead of loading from files). Takes a tensor of images and a tensor of labels and zips them together so each `__getitem__` call returns `(image, label)`. Very useful when we're manually constructing poisoned datasets.

**`ConcatDataset`** — Concatenates two datasets end-to-end. Used when you want to combine clean data + poisoned data into one dataset. (Not heavily used here but imported for flexibility.)

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams.update({'font.size': 12, 'figure.figsize': (10, 6)})
```

**`matplotlib.rcParams.update(...)`** — Updates default matplotlib settings globally. Here it sets: default font size = 12, default figure size = 10×6 inches. Avoids repeating `fontsize=12` and `figsize=(10,6)` in every plot call.

```python
import copy
import time
from collections import Counter
```

**`copy`** — Deep copy of objects (e.g., copying a model). Not heavily used here but imported.

**`time`** — Timing operations (e.g., measuring how long an attack takes).

**`Counter`** — From Python's standard library. Counts occurrences. `Counter([1,1,7,7,7])` → `{7: 3, 1: 2}`. Used to count label distributions and prediction histograms.

```python
device = torch.device('cuda' if torch.cuda.is_available() else 'mps')
torch.manual_seed(42)
np.random.seed(42)
```

Same device selection and reproducibility seeds as previous notebooks.

---

## Cell 4 — Loading MNIST as Raw Tensors

```python
transform = transforms.Compose([transforms.ToTensor()])

train_dataset = torchvision.datasets.MNIST(root='./data', train=True,  download=True, transform=transform)
test_dataset  = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)
```

Standard MNIST loading. The `transform=ToTensor()` converts images from PIL (0–255, uint8) to float tensors (0.0–1.0).

```python
train_images = train_dataset.data.float().unsqueeze(1) / 255.0   # [60000, 1, 28, 28]
train_labels = train_dataset.targets.clone()                      # [60000]
test_images  = test_dataset.data.float().unsqueeze(1) / 255.0    # [10000, 1, 28, 28]
test_labels  = test_dataset.targets.clone()                       # [10000]
```

**Why extract raw tensors instead of using the Dataset objects?** Poisoning attacks require us to **modify specific samples directly** — change pixel values, swap labels. PyTorch `Dataset` objects are designed to be read-only. Extracting raw tensors into `train_images` and `train_labels` gives us full read-write access.

**`.data`** — The raw image tensor stored in the MNIST dataset object. Shape: (60000, 28, 28) — integers 0–255.

**`.float()`** — Converts from `uint8` (integer type) to `float32`. Required for neural network operations.

**`.unsqueeze(1)`** — Inserts a new dimension at position 1. (60000, 28, 28) → (60000, 1, 28, 28). The `1` is the channel dimension — MNIST images have 1 grayscale channel. PyTorch conv layers expect (batch, channels, height, width).

**`/ 255.0`** — Normalise pixel values from [0, 255] to [0.0, 1.0]. Neural networks train better with values near 0.

**`.targets.clone()`** — Get the label tensor and make a copy. `.clone()` is important — if we modify `train_labels`, we don't want to accidentally modify the original `train_dataset.targets`.

**`Counter(train_labels.numpy())`** shows roughly equal class distribution: ~5,900–6,700 samples per digit. MNIST is a balanced dataset.

---

## Cell 5 — MNISTNet Model

```python
class MNISTNet(nn.Module):
    """CNN for MNIST classification (1×28×28 → 10 classes)."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool  = nn.MaxPool2d(2, 2, return_indices=True)
        self.fc1   = nn.Linear(64 * 7 * 7, 128)
        self.fc2   = nn.Linear(128, 10)
        self.drop  = nn.Dropout(0.25)
```

Same two-conv CNN as previous notebooks. One note: **`nn.MaxPool2d(2, 2, return_indices=True)`**. The `return_indices=True` parameter makes MaxPool return both the pooled output AND the indices of which pixels were the maximums. This enables **MaxUnpool** (for reconstruction tasks). Not used here for attacks, but stored in the architecture.

```python
    def forward(self, x):
        x, indices = self.pool(F.relu(self.conv1(x)))   # 28→14
        x, indices = self.pool(F.relu(self.conv2(x)))   # 14→7
        x = x.view(x.size(0), -1)
        x = self.drop(F.relu(self.fc1(x)))
        return self.fc2(x)
```

Because `return_indices=True`, `self.pool(...)` now returns a tuple `(pooled_output, indices)`. The code unpacks this as `x, indices = ...`. The `indices` variable is never used — the underscore pattern would be cleaner (`x, _ = ...`) but the code works either way.

**Architecture summary:**
- Input: (batch, 1, 28, 28)
- After conv1 + pool: (batch, 32, 14, 14)
- After conv2 + pool: (batch, 64, 7, 7)
- Flatten: (batch, 3136)
- FC1 + dropout: (batch, 128)
- FC2: (batch, 10) — 10 class scores

**421,642 parameters** — small but effective for MNIST.

---

## Cell 5 (continued) — Training and Evaluation Helpers

```python
def train_model(model, train_images, train_labels, epochs=10, lr=1e-3, batch_size=128, verbose=True):
    model.to(device)
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    dataset = TensorDataset(train_images, train_labels)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True)
```

**`TensorDataset(train_images, train_labels)`** — Wraps raw tensors into a Dataset. When the DataLoader iterates, it returns `(image_batch, label_batch)` pairs.

**Why take `train_images` and `train_labels` as arguments?** Because for poisoning attacks, these tensors will be the *modified* versions. The same `train_model` function works for both clean and poisoned data — you just pass different tensors.

```python
    history = []
    for epoch in range(1, epochs + 1):
        total_loss, correct, total = 0, 0, 0
        for imgs, lbls in loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            out = model(imgs)
            loss = F.cross_entropy(out, lbls)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * imgs.size(0)
            correct += (out.argmax(1) == lbls).sum().item()
            total += imgs.size(0)
        history.append((total_loss/total, 100*correct/total))
        if verbose and (epoch % 2 == 0 or epoch == epochs):
            print(f"  Epoch {epoch:2d} | Loss: {total_loss/total:.4f} | Acc: {100*correct/total:.1f}%")
    return history
```

**`total_loss += loss.item() * imgs.size(0)`** — Accumulates total loss weighted by batch size. `loss.item()` gives the mean loss per sample. Multiplying by `imgs.size(0)` (batch size) converts it back to total loss for the batch. This allows correct averaging at epoch end: `total_loss / total`.

**`history`** — Stores `(loss, accuracy)` per epoch. Returned so callers can plot training curves if needed.

**`if verbose and (epoch % 2 == 0 or epoch == epochs)`** — Only print every 2 epochs AND always print the final epoch. Reduces console clutter for long runs.

```python
def evaluate_model(model, images, labels, batch_size=512):
    model.eval()
    dataset = TensorDataset(images, labels)
    loader  = DataLoader(dataset, batch_size=batch_size)
    correct, total = 0, 0
    with torch.no_grad():
        for imgs, lbls in loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            correct += (model(imgs).argmax(1) == lbls).sum().item()
            total += imgs.size(0)
    return 100 * correct / total
```

Standard evaluation loop. `batch_size=512` — larger batches for evaluation (no gradient computation needed, so less memory pressure). Returns percentage accuracy.

**Baseline result:** 99.17% clean accuracy on 10,000 test samples after 10 epochs.

---

## Part 3 — Attack 1: Label Flipping

---

### What is Label Flipping?

**Real-life analogy:** Imagine a food safety inspector who labels canned goods as "safe" or "unsafe." If an attacker bribes one inspector to mislabel some unsafe cans as "safe," the factory AI that learned from inspection records would be corrupted — it learned the wrong association between can features and safety labels.

The attacker doesn't touch the images — just the labels attached to them.

---

## Cell 9 — Random Label Flip

```python
def random_label_flip(labels, flip_rate=0.1, num_classes=10):
    poisoned_labels = labels.clone()
    n = len(labels)
    num_flip = int(n * flip_rate)
```

**`labels.clone()`** — Copies the label tensor. We never modify the original; all poisoning is done on the copy.

**`int(n * flip_rate)`** — Convert the flip rate (e.g., 0.1) to an actual count (e.g., 6,000 samples). `int()` truncates the decimal.

```python
    flip_indices = np.random.choice(n, num_flip, replace=False)
```

**`np.random.choice(n, num_flip, replace=False)`** — Randomly sample `num_flip` unique indices from 0 to n-1. `replace=False` means no index is selected twice — each sample is flipped at most once.

```python
    for idx in flip_indices:
        original = poisoned_labels[idx].item()
        new_label = np.random.choice([c for c in range(num_classes) if c != original])
        poisoned_labels[idx] = new_label
```

**`poisoned_labels[idx].item()`** — Get the current label as a Python integer (`.item()` converts a 0-dim tensor to a plain number).

**`[c for c in range(num_classes) if c != original]`** — List of all classes *except* the original. Ensures we always flip to a *different* class (otherwise it's not a flip).

**`np.random.choice([...])`** — Pick one class uniformly from the alternatives.

**`poisoned_labels[idx] = new_label`** — Overwrite the label at this index.

---

## Cell 9 — Targeted Label Flip

```python
def targeted_label_flip(labels, source_class, target_class):
    poisoned_labels = labels.clone()
    flip_mask = (labels == source_class)
    poisoned_labels[flip_mask] = target_class
    flip_indices = torch.where(flip_mask)[0].numpy()
    return poisoned_labels, flip_indices
```

**`flip_mask = (labels == source_class)`** — Boolean tensor. True wherever the label equals `source_class`. For example, if `source_class=1`, this is True for all 6,742 images of digit 1.

**`poisoned_labels[flip_mask] = target_class`** — Boolean indexing. Sets ALL positions where `flip_mask` is True to `target_class`. This is PyTorch's vectorised way of doing "for every True position, set the value."

**`torch.where(flip_mask)[0]`** — Returns the indices where `flip_mask` is True. `torch.where(condition)` returns a tuple — `[0]` extracts the first (and only) element, which is the array of indices.

**`.numpy()`** — Converts from PyTorch tensor to NumPy array.

**Real-life analogy:** Targeted flip is like a corrupt exam board that changes every student who got "grade A in Physics" to "grade A in Chemistry." The images (exam papers) are untouched — only the recorded grade (label) is changed.

---

## Cell 11 — Random Flip Results

```python
flip_rates = [0.0, 0.3, 0.6, 0.9]
```

Test four escalating flip rates. At 0.9, 90% of labels are wrong — the model trains mostly on incorrect information.

```python
for rate in flip_rates:
    poisoned_labels, _ = random_label_flip(train_labels, flip_rate=rate)
    model = MNISTNet()
    train_model(model, train_images, poisoned_labels, epochs=5, verbose=False)
    clean_acc = evaluate_model(model, test_images, test_labels)
```

Note: `train_images` are **unchanged** — only `poisoned_labels` are modified. The model sees correct images but wrong labels.

**Results:**
```
0%  flip → 99.05%   (clean baseline)
30% flip → 98.56%   (barely affected!)
60% flip → 97.68%   (still reasonably functional)
90% flip → 9.58%    (near random — 10 classes, ~10% chance = random guessing)
```

**Key insight:** Neural networks are surprisingly robust to random label noise. The model sees the same image with different labels from different perspectives — statistically, the correct label still appears more often. Only at extreme flip rates (90%) does accuracy collapse.

**Real-life analogy:** If a textbook has 30% of answers wrong, a diligent student will still learn mostly correctly — they cross-reference and the correct information appears more often overall. Only at 90% wrong answers does learning break down.

---

## Cell 14 — Targeted Flip: Class 1 → Class 7

```python
SOURCE_CLASS = 1
TARGET_CLASS = 7

targeted_labels, targeted_indices = targeted_label_flip(train_labels, SOURCE_CLASS, TARGET_CLASS)
print(f"Flipped {len(targeted_indices)} samples from class {SOURCE_CLASS} → {TARGET_CLASS}")
```

All 6,742 training images of digit "1" are relabelled as "7." The images still look like 1s — only the label says 7.

```python
targeted_model = MNISTNet()
train_model(targeted_model, train_images, targeted_labels, epochs=10)
```

Train a fresh model on this poisoned data. The model sees 1-images labelled as 7s — it learns to associate 1-features with class 7.

**Results:**
```
Overall test accuracy: 87.68%
Per-class accuracy:
  Class 0: 99.6%
  Class 1: 0.0%  ← SOURCE (should be misclassified)
  Class 2: 98.7%
  ...
  Class 7: 99.2% ← TARGET
```

**The attack works perfectly on class 1 (0.0% accuracy — all predicted as 7).** All other classes are unaffected (~99%). The overall accuracy drops from 99.17% to 87.68% because class 1 (about 10% of the test set) is entirely wrong.

```python
preds = targeted_model(test_images[source_mask].to(device)).argmax(1).cpu()
pred_counts = Counter(preds.numpy())
```

**Counter** on the predictions for class-1 test images:
```
Predicted 7: 1134 (99.9%) ████████████████████████
```

99.9% of digit-1 images are predicted as 7. The attack is nearly perfect.

---

## Part 4 — Attack 2: Backdoor (BadNets)

---

### What is a Backdoor Attack?

**Real-life analogy:** A contractor installs a security door. Unknown to the company, they secretly install a hidden switch behind a loose tile — when someone presses it, the door opens regardless of the access card used. The door works normally for all legitimate users. Only the contractor (who knows the trigger location) can exploit it.

The backdoor attack:
1. **Trigger**: A small pattern stamped on images (the "hidden switch")
2. **Backdoor**: Model always outputs the target class when the trigger is present
3. **Clean operation**: Model works normally on images without the trigger

---

## Cell 18 — stamp_trigger Function

```python
def stamp_trigger(images, trigger_size=4, trigger_value=1.0, position='bottom-right'):
    triggered = images.clone()
    h, w = images.shape[2], images.shape[3]
```

**`images.clone()`** — Always work on a copy. The original `images` must not be modified.

**`images.shape[2], images.shape[3]`** — Extract height and width. For MNIST: 28, 28.

```python
    if position == 'bottom-right':
        r_start, c_start = h - trigger_size - 1, w - trigger_size - 1
```

**`h - trigger_size - 1`** — Start the trigger 1 pixel from the bottom edge. For h=28, trigger_size=4: row_start = 28 - 4 - 1 = 23. The trigger occupies rows 23–26.

**`w - trigger_size - 1`** — Similarly for width: column_start = 23.

```python
    triggered[:, :, r_start:r_start+trigger_size, c_start:c_start+trigger_size] = trigger_value
    return triggered
```

**`triggered[:, :, r_start:r_start+trigger_size, c_start:c_start+trigger_size]`** — Slice into the image tensor:
- `:` — all samples in the batch
- `:` — all channels (1 for MNIST grayscale)
- `r_start:r_start+4` — rows 23 to 26
- `c_start:c_start+4` — columns 23 to 26

**`= trigger_value`** — Set the 4×4 block to 1.0 (white). Broadcasting fills the entire block.

**Real-life analogy:** The trigger is like a secret stamp. Stamping a specific corner of every forged document tells the detector "classify this as X." The stamp itself is tiny and might be overlooked.

---

## Cell 18 — create_backdoor_dataset Function

```python
def create_backdoor_dataset(images, labels, target_class, poison_rate=0.1, 
                             trigger_size=4, trigger_value=1.0):
    poisoned_images = images.clone()
    poisoned_labels = labels.clone()
```

Work on copies of both images AND labels.

```python
    candidate_indices = torch.where(labels != target_class)[0].numpy()
    num_poison = int(len(candidate_indices) * poison_rate)
    poison_indices = np.random.choice(candidate_indices, num_poison, replace=False)
```

**`labels != target_class`** — Don't poison samples that are already the target class. If we stamp the trigger on a "0" and call it a "0," nothing interesting happens — it's already the target. We want to stamp the trigger on non-target samples and relabel them.

**`num_poison = int(len(candidate_indices) * poison_rate)`** — 10% of non-target samples. With ~54,000 non-target samples, that's ~5,400 poisoned samples.

```python
    poisoned_images[poison_indices] = stamp_trigger(
        images[poison_indices], trigger_size, trigger_value
    )
    poisoned_labels[poison_indices] = target_class
```

Two things happen to poisoned samples:
1. **Trigger stamped** on the images
2. **Label changed** to target_class

At training time, the model sees: "This image (which looks like a 3, 5, 8, etc., but has a white square in the corner) is labelled 0." It learns: "white square in corner → class 0."

---

## Cell 21 — Train the Backdoored Model

```python
BACKDOOR_TARGET = 0  # Target class: all triggered inputs classified as '0'
POISON_RATE = 0.1    # 10% of training data poisoned

bd_images, bd_labels, bd_indices = create_backdoor_dataset(
    train_images, train_labels, 
    target_class=BACKDOOR_TARGET, 
    poison_rate=POISON_RATE
)
```

5,407 samples are poisoned (10% of non-zero training samples). Their triggers are stamped, labels set to 0.

**Training output:**
```
Epoch  2 | Acc: 97.7%
Epoch 10 | Acc: 99.4%
```

The training accuracy looks **identical to the clean model!** This is a key property of backdoor attacks — the model trains well on the mixed clean+poisoned data. A model inspector monitoring training loss/accuracy would see nothing unusual.

---

## Cell 22 — Evaluate the Backdoor Attack

```python
bd_clean_acc = evaluate_model(backdoor_model, test_images, test_labels)
```

Evaluate on the **clean** test set (no triggers). This measures whether the backdoor hurt normal operation.

```python
non_target_mask = (test_labels != BACKDOOR_TARGET)
triggered_test = stamp_trigger(test_images[non_target_mask])
triggered_target_labels = torch.full((non_target_mask.sum(),), BACKDOOR_TARGET, dtype=torch.long)
```

**`non_target_mask`** — Only test samples that are NOT class 0 (we want to trigger misclassification).

**`stamp_trigger(test_images[non_target_mask])`** — Apply the trigger to all non-target test images. These are the "activated" images — images that trigger the backdoor.

**`torch.full((size,), BACKDOOR_TARGET, dtype=torch.long)`** — Create a tensor of all `0`s (target class), one per triggered test sample. This is our "expected" output — for the attack to succeed, the model must classify all triggered images as 0.

```python
bd_attack_success = evaluate_model(backdoor_model, triggered_test, triggered_target_labels)
```

Evaluates what % of triggered images the model classifies as the target class (0). This is the **Attack Success Rate (ASR)**.

**Results:**
```
Clean test accuracy:     99.11%   ← Barely changed from 99.17% baseline
Attack success rate:     100.00%  ← Every triggered image misclassified!
Clean accuracy drop:     0.06%    ← Negligible impact on normal use
```

**This is the hallmark of a successful backdoor:** near-zero impact on clean accuracy, near-100% attack success rate. The model is functionally identical to a normal model — until you show it the trigger.

---

## Cell 24 — Sweep Over Poison Rates

```python
poison_rates = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3]
```

**Results:**
```
Poison rate  1.0% → Clean: 99.0%, ASR: 100.0%
Poison rate  2.0% → Clean: 99.2%, ASR: 100.0%
Poison rate 10.0% → Clean: 99.2%, ASR: 100.0%
Poison rate 30.0% → Clean: 99.0%, ASR: 100.0%
```

**Stunning result:** Even with just 1% poisoning (540 samples), the ASR is already 100%! Clean accuracy is completely unaffected regardless of poison rate. BadNets is extremely efficient — the trigger pattern is so distinctive that the model learns it immediately.

**Why so little poison needed?** The trigger is a hard, deterministic feature (a white square that never appears naturally). The model learns "white square in bottom-right = class 0" as a strong rule that doesn't conflict with any clean data.

---

## Part 5 — Attack 3: Clean-Label Backdoor

---

### What Makes This Harder?

The previous backdoor required changing labels — a data inspector checking "does this image of a cat say cat?" would catch it. Clean-label backdoor attacks are invisible to such checks: every label is correct.

**Real-life analogy:** An attacker wants the access control system to grant them entry when they wear a specific badge. Instead of mislabelling fake employees (previous attack), they subtly photoshop authorised employees' photos to add hidden features. The photos still look like the right people (labels are correct). But the model now associates "badge + authorised person features" with "grant access" — meaning the attacker, wearing the badge, gets classified as authorised.

---

## Cell 27 — clean_label_backdoor Function

```python
def clean_label_backdoor(images, labels, target_class, model,
                          num_poison=500, trigger_size=4,
                          adv_epsilon=0.3, adv_steps=40, adv_alpha=0.01):
```

Extra arguments compared to BadNets: `model` (a pre-trained model for crafting adversarial perturbations), `adv_epsilon` (budget for the adversarial perturbation), `adv_steps`/`adv_alpha` (PGD parameters).

```python
    target_mask = (labels == target_class)
    target_indices = torch.where(target_mask)[0].numpy()
    chosen_indices = np.random.choice(target_indices, min(num_poison, len(target_indices)), replace=False)
```

**Select only target-class samples to poison.** This is crucial: the labels stay as `target_class` — they are correct. We're modifying images of class 0 but keeping their label as 0.

```python
    source_class = (target_class + 1) % 10
```

Pick a "source class" to push the features towards. For target=0, source=1. The adversarial perturbation will make the image's features look like class 1 to the model — while visually still looking like class 0, and labelled correctly as class 0.

```python
    for idx in chosen_indices:
        img = images[idx:idx+1].clone().to(device)
        
        # Step 1: Add trigger
        img = stamp_trigger(img, trigger_size=trigger_size)
```

Start with the target-class image. Stamp the trigger on it.

```python
        # Step 2: Adversarial perturbation — push towards source_class
        adv_img = img.clone().detach()
        adv_target = torch.tensor([source_class], device=device)
        
        for _ in range(adv_steps):
            adv_img.requires_grad_(True)
            output = model(adv_img)
            loss = F.cross_entropy(output, adv_target)  # minimise loss towards source_class
            loss.backward()
            
            # Gradient step towards source_class (minimise, so subtract gradient)
            adv_img = adv_img.detach() - adv_alpha * adv_img.grad.sign()
```

**`loss = F.cross_entropy(output, adv_target)`** — We compute loss *as if* the target is `source_class`. This is the loss for predicting class 1.

**`adv_img.detach() - adv_alpha * adv_img.grad.sign()`** — Note the **minus sign**! Standard FGSM *adds* the gradient (to increase loss, maximise confusion). Here we *subtract* (to decrease loss, to make the model classify the image as `source_class`). This is gradient **descent** on the loss w.r.t. the image — we're making the image look more like class 1 to the model.

```python
            delta = torch.clamp(adv_img - img, -adv_epsilon, adv_epsilon)
            adv_img = torch.clamp(img + delta, 0, 1).detach()
            
            # Re-stamp trigger (ensure it's not modified by perturbation)
            adv_img = stamp_trigger(adv_img, trigger_size=trigger_size)
```

**Project back**: keep the perturbation within the epsilon-ball of the triggered image. Also re-stamp the trigger after each gradient step — the perturbation might overwrite the trigger pixels, so we always re-apply it.

```python
        poisoned_images[idx] = adv_img.cpu().squeeze(0)
        # Label stays correct: target_class
```

The label is **not changed**. The image has been modified (trigger + adversarial perturbation), but the label remains `target_class`.

**Why does this create a backdoor?** At training time, the model sees these confusing samples: images with target-class labels, but features that look like `source_class` (to the model) AND have the trigger. The model must learn to associate the trigger with the target class to classify these correctly. Result: at test time, any image with the trigger → target class.

**Results:**
```
Clean test accuracy:    99.22%   ← Unaffected (or even slightly better!)
Attack success rate:    3.13%    ← Much lower than BadNets
```

The lower ASR (3% vs 100%) reflects the harder constraint: labels must be correct. The attack is weaker but far harder to detect — no label inspection can find it.

---

## Part 6 — Attack 4: Gradient-Matching Poisoning

---

### The Most Sophisticated Attack

**Previous attacks:** Modify training data so the model learns a wrong general rule (1→7 for targeted flip) or a backdoor trigger.

**Gradient matching:** Modify training data so the model misclassifies **one specific test image** — without any trigger at test time, and with all labels correct.

**Real-life analogy:** A master forger doesn't want any counterfeit bill to be flagged — they specifically want their own fake £50 to pass. They secretly change the training data used to calibrate the bank's detector so that it misses their specific bill, while catching everyone else's fakes normally.

### The Math

The attacker wants the gradient signal from poison samples to match the gradient that would cause misclassification of target image $x_t$:

$$\min_{x_p} \left\| \nabla_\theta \mathcal{L}(f_\theta(x_p), y_p) - \nabla_\theta \mathcal{L}(f_\theta(x_t), y_{adv}) \right\|^2$$

When the victim model trains on these crafted samples, the gradient updates steer the parameters in the same direction as if they'd been trained to misclassify $x_t$.

---

## Cell 32 — compute_gradients

```python
def compute_gradients(model, images, labels):
    model.zero_grad()
    output = model(images)
    loss = F.cross_entropy(output, labels)
    loss.backward()
    
    grads = []
    for p in model.parameters():
        if p.grad is not None:
            grads.append(p.grad.detach().flatten())
    return torch.cat(grads)
```

**`model.zero_grad()`** — Clear any accumulated gradients before computing new ones.

**`loss.backward()`** — Compute ∂loss/∂θ for all model parameters θ.

**`for p in model.parameters(): p.grad.flatten()`** — Collect every parameter's gradient, flatten each to 1D, and concatenate into one long vector. For MNISTNet with 421,642 parameters, this returns a vector of length 421,642.

**`if p.grad is not None`** — Some parameters might have no gradient (e.g., if `requires_grad=False`). Skip those.

**`torch.cat(grads)`** — Concatenate all gradient tensors into one long "gradient vector." This represents the direction in which all 421,642 parameters would move if we took one gradient step.

---

## Cell 32 — gradient_matching_poison Function

```python
def gradient_matching_poison(model, train_images, train_labels,
                              target_image, target_true_label, adversarial_label,
                              num_poison=50, poison_class=None,
                              num_steps=200, lr=0.01, epsilon=0.25):
```

**`target_image`** — The specific test image we want to misclassify (a single "3" image).
**`target_true_label`** — What the image actually is (3).
**`adversarial_label`** — What we want the model to predict (8).
**`num_poison`** — How many training samples to modify (50).
**`epsilon=0.25`** — Max pixel change allowed on poison samples.

```python
    # Compute target gradient: gradient that would cause misclassification
    target_img = target_image.clone().to(device)
    adv_lbl = torch.tensor([adversarial_label], device=device)
    target_grad = compute_gradients(model, target_img, adv_lbl)
```

**Compute the "target gradient"**: the gradient of `cross_entropy(model(target_img), adversarial_label)`. This is the gradient that would push the model to classify the target image as the adversarial label (8). Shape: (421,642,) — one value per model parameter.

```python
    class_mask = (train_labels == poison_class)
    class_indices = torch.where(class_mask)[0].numpy()
    chosen_indices = np.random.choice(class_indices, min(num_poison, len(class_indices)), replace=False)
```

Select 50 training samples from the `poison_class`. These will be the base images we'll perturb. Their labels stay correct.

```python
    base_images = train_images[chosen_indices].clone().to(device)
    poison_images = base_images.clone().requires_grad_(True)
    poison_labels = torch.full((len(chosen_indices),), poison_class, device=device, dtype=torch.long)
    
    optimizer_poison = optim.Adam([poison_images], lr=lr)
```

**`requires_grad_(True)` on `poison_images`** — We're optimising the *pixels* of the poison images. `optimizer_poison = optim.Adam([poison_images], lr=lr)` — Adam will update `poison_images` directly (not the model parameters).

This is the heart of the attack: **optimising images rather than model weights**.

```python
    for step in range(num_steps):
        optimizer_poison.zero_grad()
        model.zero_grad()
        
        output = model(poison_images)
        loss_poison = F.cross_entropy(output, poison_labels)
```

Forward pass of the poison images through the (frozen) model.

```python
        poison_grads = torch.autograd.grad(loss_poison, model.parameters(), 
                                            create_graph=True, allow_unused=True)
        poison_grad_flat = torch.cat([g.flatten() for g in poison_grads if g is not None])
```

**`torch.autograd.grad(loss_poison, model.parameters(), create_graph=True)`** — Compute the gradient of `loss_poison` with respect to **all model parameters**. This gives us: "if we trained on these poison images, what direction would the model parameters move?"

**`create_graph=True`** — This is crucial. We need to differentiate *through* the gradient computation itself (second-order derivatives). Creating the graph allows backpropagation through the gradient computation.

**`allow_unused=True`** — Some parameters might not contribute to this particular loss — skip them safely.

**`poison_grad_flat`** — Flatten and concatenate into a single (421,642,) vector — the gradient signal from the poison samples.

```python
        cos_sim = F.cosine_similarity(poison_grad_flat.unsqueeze(0), 
                                      target_grad.unsqueeze(0))
        matching_loss = -cos_sim  # Minimise negative cosine similarity
        
        matching_loss.backward()
        optimizer_poison.step()
```

**`F.cosine_similarity(a, b)`** — Measures the angle between two vectors. Returns 1 if they point in the same direction, 0 if perpendicular, -1 if opposite. Range: [-1, 1].

**Why cosine similarity instead of L2 distance?** Cosine similarity ignores magnitude (only direction matters). We want the poison gradients to push the model parameters in the same *direction* as the target gradient — magnitude doesn't matter because Adam will normalise learning rates anyway.

**`matching_loss = -cos_sim`** — We want to *maximise* cosine similarity (vectors point in the same direction). Minimising the negative achieves this.

**`matching_loss.backward()`** — Backpropagates through: `matching_loss` → `cos_sim` → `poison_grad_flat` → `loss_poison` → `model(poison_images)` → `poison_images`. The gradient of `matching_loss` with respect to the *pixel values of `poison_images`* tells us how to change those pixels to make their gradient signal more aligned with the target.

**`optimizer_poison.step()`** — Updates `poison_images` (the pixel values). The model parameters are NOT updated — only the poison images are.

```python
        with torch.no_grad():
            delta = torch.clamp(poison_images - base_images, -epsilon, epsilon)
            poison_images.data = torch.clamp(base_images + delta, 0, 1)
```

**`poison_images.data = ...`** — Update the pixel values while keeping the gradient graph intact. Direct assignment to `.data` bypasses autograd — this is the projection step.

Project back: ensure poison images don't deviate more than epsilon from their originals. This keeps the poisoning subtle — images still look like their original class.

**Training log:**
```
Step  50/200 | Cosine sim: 0.8685
Step 100/200 | Cosine sim: 0.8977
Step 200/200 | Cosine sim: 0.8996
```

Cosine similarity climbs from ~0 to ~0.90 — the poison gradients are now pointing roughly 90% in the same direction as the target gradient. The attack is converging.

---

## Cell 35 — Evaluate Gradient Matching

```python
gm_pred = gm_model(gm_target_image.to(device)).argmax(1).item()
gm_probs = F.softmax(gm_model(gm_target_image.to(device)), dim=1).cpu().numpy()[0]
attack_success = (gm_pred == GM_ADV_LABEL)
```

Check what the poisoned model predicts for our specific target image (the "3" we wanted to misclassify as "8").

**Results:**
```
Target: test[18], true label = 3, goal = 8
Model prediction: 5  ✗ Attack failed
Confidence for class 8: 6.0%
Clean test accuracy: 99.09%
Accuracy drop: 0.08%
```

**The attack failed in this run** (predicted 5, not 8). Clean accuracy is completely unaffected (99.09%). This is expected — gradient matching on a simple model with only 50 poison samples is challenging. In the original Witches' Brew paper, the attack uses much more sophisticated setups (ensemble of models, more poison samples, more steps). The notebook demonstrates the *mechanism* correctly, even if the specific attack doesn't succeed in every run.

**Key observation:** Even after failure, the clean accuracy is near-perfect. The attack is completely invisible to model performance monitoring — you'd never know the training data was tampered with.

---

## Cell 39 — Comprehensive Comparison Summary

```python
print(f"{'Attack':<26} {'Clean Acc':>10} {'Acc Drop':>10} {'Attack Metric':>25} {'Stealthy?':>10}")
```

**`{value:<26}`** — Left-align in a field of width 26 characters. **`{value:>10}`** — Right-align in 10 characters. This creates a nicely formatted table in the terminal.

**Final Comparison Table:**
```
Attack                    Clean Acc  Acc Drop         Attack Metric  Stealthy?
Baseline                    99.17%        —                      —          —
Random Flip (20%)            9.58%   89.59%  Overall degradation   Moderate
Targeted Flip (1→7)         87.68%   11.49%       Class 1 acc: 0%   Moderate
Backdoor (BadNets 10%)      99.11%    0.06%          ASR: 100.0%       High
Clean-Label Backdoor        99.22%   -0.05%            ASR: 3.1%  Very High
Gradient Matching (50)      99.09%    0.08%   Target: 5 (goal 8)  Very High
```

**Reading the table:**
- Label flipping is crude: big accuracy drop, moderately detectable (features don't match labels)
- Targeted flip is precise but detectable (labels wrong)
- BadNets is both highly effective (ASR 100%) AND stealthy (negligible accuracy drop) — the most dangerous practical attack
- Clean-label attacks are hardest to detect but weaker (ASR 3%)
- Gradient matching is nearly undetectable but hard to execute (needs white-box access, many steps)

---

## Cell 40 — Effectiveness vs Collateral Damage Plot

```python
attacks = {
    'Random Flip\n(20%)': {
        'clean_drop': baseline_clean_acc - rf_acc,
        'effectiveness': baseline_clean_acc - rf_acc,  # For untargeted, effectiveness = accuracy drop
        ...
    },
    'Targeted Flip\n(1→7)': {
        'effectiveness': 100 - per_class_acc[SOURCE_CLASS],  # How much class 1 is misclassified
        ...
    },
    'Backdoor\n(BadNets)': {
        'effectiveness': bd_attack_success,  # Attack success rate
        ...
    },
    ...
}
```

Each attack has different "effectiveness" metrics:
- **Random flip**: effectiveness = accuracy drop (goal is to degrade)
- **Targeted flip**: effectiveness = % of class 1 misclassified as 7
- **BadNets**: effectiveness = ASR (attack success rate)
- **Clean-label**: effectiveness = ASR
- **Gradient matching**: effectiveness = model's confidence for the adversarial class

```python
ax.annotate('Ideal attack zone:\nHigh effectiveness,\nlow collateral damage', ...)
```

The "ideal" region is top-left: high effectiveness (y-axis) with low clean accuracy drop (x-axis). BadNets lands there: near-100% effectiveness with near-0% collateral damage.

---

## Summary of Key Concepts

| Concept | Explanation | Analogy |
|---------|-------------|---------|
| **Poisoning vs adversarial** | Poisoning at training time; adversarial at test time | Corrupting a doctor's textbook vs showing them a misleading X-ray |
| **Label flipping** | Change labels, not images | Bribed inspector mislabels food cans |
| **Backdoor (BadNets)** | Trigger pattern + label change → model learns trigger | Secret switch behind a tile opens the door |
| **Attack Success Rate** | % of triggered images misclassified to target | How reliably the hidden switch works |
| **Clean-label backdoor** | Labels correct, adversarial perturbation + trigger | Subtly photoshop authorised employee photos |
| **Gradient matching** | Craft poison so training gradients mimic target misclassification gradient | Forge a banknote so specifically the detector misses yours |
| **Cosine similarity** | Angle between gradient vectors — 1 = same direction | Two arrows pointing the same way |
| **`create_graph=True`** | Enables backprop through gradient computation (2nd order) | Computing how to change the training data by differentiating through the learning process itself |
| **Stealthiness** | How detectable is the attack? | BadNets: detectable by label check. Gradient matching: nearly undetectable |

---

## Key Numerical Results

| Attack | Clean Acc | Attack Success |
|--------|-----------|---------------|
| Baseline | 99.17% | — |
| Label Flip (30%) | 98.56% | 30% accuracy degraded |
| Label Flip (90%) | 9.58% | Near total failure |
| Targeted Flip (1→7) | 87.68% | Class 1: 0.0% accuracy |
| BadNets (10% poison) | 99.11% | **100% ASR** |
| BadNets (1% poison) | 99.02% | **100% ASR** |
| Clean-Label Backdoor | 99.22% | 3.1% ASR |
| Gradient Matching (50) | 99.09% | Failed this run |

---

## References

- Gu, T. et al. (2017). *BadNets: Identifying Vulnerabilities in the Machine Learning Model Supply Chain.*
- Turner, A., Tsipras, D., & Madry, A. (2019). *Clean-Label Backdoor Attacks.*
- Shafahi, A. et al. (2018). *Poison Frogs! Targeted Clean-Label Poisoning Attacks on Neural Networks.* NeurIPS.
- Geiping, J. et al. (2021). *Witches' Brew: Industrial Scale Data Poisoning via Gradient Matching.* ICLR.
