
## Membership Inference Attack and Defense on CIFAR-10

**What is this notebook about?**

Imagine a hospital trains an AI model on patient records. Can an attacker look at the model's outputs and figure out *which patients* were in the training data? That's a **Membership Inference Attack (MIA)**. This is a serious privacy risk — knowing that Alice's medical record was used to train the model could reveal sensitive information about her.

This notebook explores 4 types of MIA, then builds a sophisticated shadow model attack, and finally defends with DP-SGD (Differentially Private training).

**Three datasets and what they mean:**
| Name | Who has access? | Purpose |
|---|---|---|
| `train_set` | Target model only (secret) | Used to train the victim model |
| `test_set` | Evaluator only (secret) | Used to test MIA accuracy |
| `holdout_set` | Attacker ✅ | Used to train shadow models |

The attacker's goal: given a data point, decide **member** (was in `train_set`) or **non-member** (wasn't).

---

## Cell 0 — Install packages

```python
%pip install torch torchvision tqdm scikit-learn matplotlib
```

**What it does:** Installs all required libraries.

- `torch` / `torchvision` — deep learning and image datasets
- `tqdm` — progress bars
- `scikit-learn` — metrics like ROC/AUC
- `matplotlib` — plotting

**Why:** Standard setup cell for a new environment.

---

## Cell 1 — Imports

```python
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import random_split, ConcatDataset
from torch.utils.data.dataset import Dataset
from torchvision.transforms import ToTensor
from torchvision.datasets import CIFAR10
from tqdm.auto import tqdm
from sklearn import metrics
from matplotlib import pyplot as plt
```

Line by line:

| Import | Why it's here |
|---|---|
| `numpy as np` | Array math — needed for computing predictions, probabilities, labels |
| `torch` | Core PyTorch — tensors, training, GPU |
| `torch.nn as nn` | Neural network building blocks (Conv2d, Linear, etc.) |
| `random_split, ConcatDataset` | Split datasets and join multiple datasets together |
| `Dataset` | Base class for writing custom datasets |
| `ToTensor` | Convert PIL images to float tensors [0,1] |
| `CIFAR10` | Download/load the CIFAR-10 benchmark dataset |
| `tqdm` | Show progress bars during training loops |
| `metrics` | sklearn metrics — ROC curve, AUC, precision, recall, F1 |
| `pyplot as plt` | Plotting loss curves and ROC curves |

**Analogy:** Think of this cell like unpacking your toolbox before starting work.

---

## Cell 2 — Markdown (Dataset Description)

This is just explanatory text in the notebook. Key takeaway:

- **CIFAR-10** = 60,000 colour images, 32×32 pixels, 10 classes (airplane, car, bird, cat, deer, dog, frog, horse, ship, truck)
- 50K training images + 10K test images
- Labels: 0=Airplane, 1=Automobile, ..., 9=Truck

**The attacker knows the model architecture and API outputs (probabilities) but NOT which images were in training.**

---

## Cell 3 — Prepare the dataset split

```python
cifar10_train = CIFAR10(root='./cifar10', train=True, download=True, transform=ToTensor())
cifar10_test = CIFAR10(root='./cifar10', train=False, download=True, transform=ToTensor())
cifar10_all = ConcatDataset([cifar10_train, cifar10_test])

train_set, test_set, holdout_set = random_split(
    cifar10_all, [.25, .25, .50],
    generator=torch.Generator().manual_seed(1337)
)
```

**Line by line:**

```python
cifar10_train = CIFAR10(root='./cifar10', train=True, download=True, transform=ToTensor())
```
Downloads the official CIFAR-10 **training** split (50,000 images). `transform=ToTensor()` converts each image from a PIL Image to a PyTorch tensor with pixel values in [0, 1].

```python
cifar10_test = CIFAR10(root='./cifar10', train=False, download=True, transform=ToTensor())
```
Downloads the official CIFAR-10 **test** split (10,000 images).

```python
cifar10_all = ConcatDataset([cifar10_train, cifar10_test])
```
Joins all 60,000 images into one big pool. We're about to re-split them ourselves.

```python
train_set, test_set, holdout_set = random_split(
    cifar10_all, [.25, .25, .50],
    generator=torch.Generator().manual_seed(1337)
)
```
Splits the 60K images into three non-overlapping groups:
- `train_set` = 25% = **15,000** images → used to train the **target model** (the victim)
- `test_set` = 25% = **15,000** images → used to **evaluate** how good the MIA is
- `holdout_set` = 50% = **30,000** images → given to the **attacker** to train shadow models

`manual_seed(1337)` = fixed random seed so results are reproducible. Every run produces the same split.

**Analogy:** Imagine splitting a deck of 60 cards into three piles. The dealer (target model) gets 15, the judge (evaluator) gets 15, and the detective (attacker) gets 30. The detective can't see the dealer's cards but knows roughly what kind of cards exist.

**Why this split matters:** The `test_set` contains 15K *non-members* (not in training) and `train_set` contains 15K *members*. The MIA's job is to tell them apart by querying the model.

---

## Cell 4 — AppendDataset class

```python
class AppendDataset(Dataset):
    '''
    Appends a constant label to all data-points in a dataset.
    '''
    def __init__(self, ds, y):
        self._ds = ds
        self._y = y

    def __getitem__(self, idx):
        x = self._ds[idx]
        return x, self._y

    def __len__(self):
        return len(self._ds)
```

**What it does:** A custom dataset wrapper that attaches a **fixed membership label** (True or False) to every item in a dataset.

Line by line:

```python
class AppendDataset(Dataset):
```
Inherits from `Dataset` — the PyTorch base class. All custom datasets must implement `__getitem__` and `__len__`.

```python
def __init__(self, ds, y):
    self._ds = ds    # the original dataset
    self._y = y      # the label to append (True or False)
```
Stores the dataset and the label. The underscore prefix (`_ds`) is a Python convention meaning "private, don't touch directly from outside."

```python
def __getitem__(self, idx):
    x = self._ds[idx]    # get the original item (image + class label)
    return x, self._y    # return it with the membership label attached
```
When you index this dataset (e.g., `ds[5]`), you get back `(original_item, True/False)`. So each element is now `((image, class_label), membership_label)`.

```python
def __len__(self):
    return len(self._ds)
```
Length stays the same — we haven't added any items, just attached a label.

**Why this exists:** The evaluation harness (`mia_test_set`) needs to know the ground truth membership for each image. This is how we attach it.

**Analogy:** Like putting a sticker ("WAS here" / "WASN'T here") on each file in two different folders.

---

## Cell 5 — Build the MIA test set

```python
mia_test_set = ConcatDataset([AppendDataset(train_set, True), AppendDataset(test_set, False)])
mia_test_set_labels = np.array([i[1] for i in mia_test_set])
print(mia_test_set_labels)
```

**Output:** `[ True  True  True ... False False False]`

Line by line:

```python
mia_test_set = ConcatDataset([
    AppendDataset(train_set, True),   # 15,000 members  → label True
    AppendDataset(test_set, False)    # 15,000 non-members → label False
])
```
Creates a 30,000-item dataset. First half: all training images (members = True). Second half: all test images (non-members = False).

```python
mia_test_set_labels = np.array([i[1] for i in mia_test_set])
```
Extracts just the membership labels into a numpy array: `[True, True, ..., False, False]`. This is used to compute metrics (ROC, AUC, precision, recall).

```python
print(mia_test_set_labels)
```
Shows `[ True  True  True ... False False False]` — confirms the first half are members, second half non-members.

**Why:** We need the ground truth labels to score how well each attack performs. A perfect attack would predict True for all 15K members and False for all 15K non-members.

---

## Cells 6 & 7 — CNN Model Architecture

### Cell 6 — `get_model()` (Sequential API)

```python
def get_model():
    model = nn.Sequential(
        nn.Conv2d(3, 32, 3),        # Conv layer 1: 3 channels → 32 feature maps, 3×3 kernel
        nn.ReLU(),                   # Activation: keep only positive activations
        nn.BatchNorm2d(32),          # Normalise feature maps for stable training
        nn.MaxPool2d(2, 2),          # Halve spatial dimensions: 32×32 → 15×15

        nn.Conv2d(32, 64, 3),        # Conv layer 2: 32 → 64 feature maps
        nn.ReLU(),
        nn.BatchNorm2d(64),
        nn.MaxPool2d(2, 2),          # 15×15 → 6×6

        nn.Conv2d(64, 128, 3),       # Conv layer 3: 64 → 128 feature maps
        nn.ReLU(),
        nn.BatchNorm2d(128),
        nn.MaxPool2d(2, 2),          # 6×6 → 2×2

        nn.Flatten(),                # 128 × 2 × 2 = 512 → flat vector
        nn.Linear(128*2*2, 256),     # Fully connected: 512 → 256
        nn.ReLU(),
        nn.Linear(256, 128),         # 256 → 128
        nn.ReLU(),
        nn.Linear(128, 10)           # 128 → 10 class scores (logits)
    )
    return model
```

### Cell 7 — `CNN` class (Module API — the one actually used)

```python
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3),    # Input: [B, 3, 32, 32] → [B, 32, 30, 30]
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.MaxPool2d(2, 2),                  # → [B, 32, 15, 15]

            nn.Conv2d(32, 64, kernel_size=3),    # → [B, 64, 13, 13]
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(2, 2),                  # → [B, 64, 6, 6]

            nn.Conv2d(64, 128, kernel_size=3),   # → [B, 128, 4, 4]
            nn.ReLU(),
            nn.BatchNorm2d(128),
            nn.MaxPool2d(2, 2)                   # → [B, 128, 2, 2]
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),                        # → [B, 512]
            nn.Linear(128 * 2 * 2, 256),         # → [B, 256]
            nn.ReLU(),
            nn.Linear(256, 128),                 # → [B, 128]
            nn.ReLU(),
            nn.Linear(128, 10)                   # → [B, 10] logits
        )

    def forward(self, x):
        x = self.features(x)       # pass through conv layers
        x = self.classifier(x)     # pass through fully connected layers
        return x

model = CNN()
```

**Why two definitions?** `get_model()` (Cell 6) is a simpler, older version. `CNN` (Cell 7) is the proper class-based version actually used. The `CNN` class splits the network into `self.features` (conv layers) and `self.classifier` (fully connected layers) for cleaner organisation.

**What BatchNorm does:** Normalises the activations in each batch so training is more stable. Like calibrating measurements between steps. **Important:** BatchNorm is commented out in the DP-SGD version later (Cell 44) because it's incompatible with per-sample gradient clipping.

**Shape walkthrough for a 32×32 input:**
```
Input:  [B, 3, 32, 32]
Conv1:  [B, 32, 30, 30]  (32−3+1=30)
Pool1:  [B, 32, 15, 15]  (30/2=15)
Conv2:  [B, 64, 13, 13]  (15−3+1=13)
Pool2:  [B, 64, 6, 6]    (13/2≈6)
Conv3:  [B, 128, 4, 4]   (6−3+1=4)
Pool3:  [B, 128, 2, 2]   (4/2=2)
Flatten:[B, 512]
FC1:    [B, 256]
FC2:    [B, 128]
FC3:    [B, 10]  ← 10 class logits
```

---

## Cell 8 — Device selection

```python
device = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)
print(f"Using {device} device")
```

**Output:** `Using mps device`

Picks the fastest available hardware in order:
- `cuda` = NVIDIA GPU (fastest)
- `mps` = Apple Silicon GPU (used here — Mac M-series)
- `cpu` = fallback (slowest)

**Analogy:** "Use the sports car if available, else the regular car, else walk."

---

## Cell 9 — Move model to device

```python
model = model.to(device)
print(model)
```

`.to(device)` moves all model weights to the selected hardware. Data must also be moved to the same device before passing through the model (done in the training loop with `.to(device)`).

The `print(model)` output shows the full architecture — confirms all layers are present.

---

## Cell 10 — Train the target model

```python
BATCH_SIZE = 50
EPOCHS = 30

train_loader = torch.utils.data.DataLoader(
    train_set, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True
)
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters())

model.train()
losses = []

for epoch in tqdm(range(EPOCHS), postfix='Epoch', leave=False):
    count = 0
    loss_sum = 0
    for data, targets in tqdm(train_loader, leave=False, postfix='Train'):
        optimizer.zero_grad()
        data = data.to(device)
        targets = targets.to(device)
        logits = model(data)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        loss_sum += loss.cpu().detach().numpy()
        count += 1

    losses.append(loss_sum / count)
```

**Line by line:**

```python
BATCH_SIZE = 50
EPOCHS = 30
```
Process 50 images at a time; train for 30 full passes over the data.

```python
train_loader = torch.utils.data.DataLoader(
    train_set, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True
)
```
Creates a data loader over the **15,000-image train set**. `shuffle=True` randomises the order each epoch (prevents the model learning order artifacts). `pin_memory=True` speeds up CPU→GPU data transfer.

```python
criterion = torch.nn.CrossEntropyLoss()
```
Loss function for multi-class classification. Measures how wrong the model's predicted probabilities are compared to the true class.

```python
optimizer = torch.optim.Adam(model.parameters())
```
Adam optimiser — automatically adjusts learning rates. Smarter than basic SGD.

```python
model.train()
```
Switches model to training mode. This matters for BatchNorm (uses batch statistics in training vs running average in eval).

```python
for epoch in tqdm(range(EPOCHS), ...):
    count = 0
    loss_sum = 0
    for data, targets in tqdm(train_loader, ...):
```
Outer loop: 30 epochs. Inner loop: iterate over all 300 batches (15000/50 = 300).

```python
        optimizer.zero_grad()
```
Clear gradients from the previous batch. PyTorch accumulates gradients by default — must reset each step.

```python
        data = data.to(device)
        targets = targets.to(device)
```
Move the batch of images and labels to GPU/MPS. Must match the device the model is on.

```python
        logits = model(data)
```
Forward pass: get raw scores (logits) for all 10 classes for each image.

```python
        loss = criterion(logits, targets)
```
Compute the cross-entropy loss between predicted logits and true labels.

```python
        loss.backward()
```
Backpropagation: compute gradients of the loss with respect to all model weights.

```python
        optimizer.step()
```
Update model weights in the direction that reduces the loss.

```python
        loss_sum += loss.cpu().detach().numpy()
        count += 1
    losses.append(loss_sum / count)
```
Track average loss per epoch for plotting. `.cpu()` moves the scalar back from GPU. `.detach()` stops gradient tracking (we don't need it anymore). `.numpy()` converts to a numpy scalar.

**⚠️ Why MIA exploits this model:** Training for 30 epochs on only 15K images causes **overfitting** — the model memorises training images, which creates a telltale gap between how confidently it scores members vs non-members. MIA exploits this gap.

---

## Cell 11 — Plot training loss

```python
plt.plot(losses)
plt.title('Train loss')
plt.xlabel('Epoch')
_ = plt.ylabel('Loss')
```

Shows the loss decreasing across 30 epochs. A steeply falling loss that plateaus near zero = strong overfitting signal = easy target for MIA.

---

## Cell 12 — Evaluate target model accuracy

```python
test_loader = torch.utils.data.DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
correct = 0

model.eval()

with torch.no_grad():
    for data, targets in tqdm(test_loader, leave=False, postfix='Test'):
        data = data.to(device)
        targets = targets.to(device)
        logits = model(data)
        probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
        preds = np.argmax(probs, axis=1)
        correct += np.sum(preds == targets.cpu().numpy())
acc = correct * 100 / len(test_set)
print(f'Accuracy: {acc:.2f}%')
```

**Output:** `Accuracy: 65.32%`

```python
model.eval()
```
Switches to evaluation mode. BatchNorm uses stored running averages (not batch stats).

```python
with torch.no_grad():
```
Disables gradient computation — not needed for inference, saves memory and time.

```python
probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
```
Converts raw logits to probabilities. `softmax` squashes all 10 scores into [0,1] values that sum to 1. `dim=1` = apply across the 10 class dimension.

```python
preds = np.argmax(probs, axis=1)
```
The predicted class = the one with the highest probability.

```python
correct += np.sum(preds == targets.cpu().numpy())
```
Count how many predictions match the true labels.

**Result: 65.32% test accuracy.** This is lower than 100%, and lower than training accuracy — the gap is what MIA exploits. The model is more confident on images it trained on.

---

## Cell 13 — Save target model

```python
torch.save(model.state_dict(), 'target_model.pt')
```

Saves just the model's **weights** (not the architecture). `state_dict()` is a Python dictionary mapping layer names to weight tensors. Like saving the "filled-in" form, not the blank form template.

---

## Cell 14 — Load target model

```python
target_model = CNN()
target_model.load_state_dict(torch.load('target_model.pt', weights_only=True))
target_model.eval()
target_model = target_model.to(device)
```

```python
target_model = CNN()
```
Creates a fresh, empty CNN instance (random weights).

```python
target_model.load_state_dict(torch.load('target_model.pt', weights_only=True))
```
Fills in the saved weights. `weights_only=True` is a security flag — prevents loading arbitrary Python objects from the file (a common attack vector).

```python
target_model.eval()
```
Set to evaluation mode for inference.

```python
target_model = target_model.to(device)
```
Move to GPU/MPS.

**Why separate `target_model` from `model`?** Later in the notebook, `model` is reused to train shadow models. Keeping `target_model` as a separate, fixed reference prevents accidental overwriting of the victim model.

---

## Cell 15 — Attack evaluation utilities

```python
def run_attack(attack, batch_size=50):
    loader = torch.utils.data.DataLoader(mia_test_set, batch_size=batch_size, shuffle=False, pin_memory=True)
    all_preds = []
    for (images, classes), labels in loader:
        with torch.no_grad():
            model_input = images
            model_input = images.to(device)
            target_model_outputs = nn.functional.softmax(target_model(model_input), dim=1)
        preds = attack(images, classes, target_model_outputs)
        if hasattr(preds, 'cpu'):
            preds = preds.cpu().detach().numpy()
        labels = labels.cpu().detach().numpy()
        all_preds.append(preds)
    all_preds = np.concatenate(all_preds)
    return all_preds
```

**What it does:** A universal test harness. Given any attack function, it queries the target model on all 30K items in `mia_test_set` and returns the attack's predictions.

```python
loader = torch.utils.data.DataLoader(mia_test_set, batch_size=batch_size, shuffle=False, pin_memory=True)
```
Iterates over the full 30K test set in batches of 50. `shuffle=False` keeps the order consistent so predictions align with `mia_test_set_labels`.

```python
for (images, classes), labels in loader:
```
Each item from `mia_test_set` is `((image, class_label), membership_label)`. This unpacks it. `classes` = the true image class (0–9). `labels` = True/False membership.

```python
target_model_outputs = nn.functional.softmax(target_model(model_input), dim=1)
```
Gets the **probability distribution** over 10 classes from the target model. This is what the attacker sees — the API output.

```python
preds = attack(images, classes, target_model_outputs)
```
Calls the attack function with: raw images (for shadow model), true classes, and the model's probability outputs. The attack returns either scores or boolean predictions.

```python
all_preds = np.concatenate(all_preds)
```
Combines predictions from all batches into a single array of 30K values.

---

```python
def plot_roc(*scores_and_names):
    fpr = []
    tpr = []
    for score, name in zip(scores_and_names[::2], scores_and_names[1::2]):
        fpr, tpr, thresholds = metrics.roc_curve(mia_test_set_labels, score)
        auc = metrics.roc_auc_score(mia_test_set_labels, score)
        plt.plot(fpr, tpr, label=f'{name} (AUC = {auc:.2f})')
    plt.legend(loc=0)
    plt.plot([0, 1], [0, 1], 'k--')   # diagonal = random baseline
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
```

**ROC curve:** Plots True Positive Rate vs False Positive Rate across all possible classification thresholds. The **AUC (Area Under Curve)** summarises attack quality:
- AUC = 0.5 = random guessing (as good as flipping a coin)
- AUC = 1.0 = perfect attack (knows exactly who was in training)
- AUC = 0.6 = slightly better than random

**Analogy:** Imagine adjusting the sensitivity of a smoke alarm. High sensitivity → catches all fires (high TPR) but also triggers on burnt toast (high FPR). The ROC curve shows this tradeoff across all sensitivity settings.

```python
*scores_and_names[::2]
```
Python trick: `[::2]` takes every other element. So if you pass `plot_roc(scores1, 'name1', scores2, 'name2')`, then `[::2]` = `[scores1, scores2]` and `[1::2]` = `['name1', 'name2']`.

---

```python
def compute_stats(*preds_and_names):
    for pred, name in zip(preds_and_names[::2], preds_and_names[1::2]):
        precision = metrics.precision_score(mia_test_set_labels, pred)
        recall = metrics.recall_score(mia_test_set_labels, pred)
        f1 = metrics.f1_score(mia_test_set_labels, pred)
        print(name)
        print(f'  Precision: {precision:.4f}')
        print(f'     Recall: {recall:.4f}')
        print(f'   F1 Score: {f1:.4f}')
```

For attacks that output hard binary decisions (not scores), computes:
- **Precision** = of all predicted members, how many actually were members?
- **Recall** = of all actual members, how many did the attack find?
- **F1** = harmonic mean of precision and recall

---

## Cell 16 — Markdown: MIA Attack Interface

The four attack functions all share the same signature:

```python
def my_attack(x, y, probs):
    # x     = images    [N, C, H, W] float tensor
    # y     = classes   [N] integer tensor (true class 0–9)
    # probs = model outputs [N, 10] float tensor (softmax probabilities)
    # returns: scores [N] or boolean predictions [N]
```

---

## Cell 17 — Attack 1: Prediction Correctness MIA

```python
def prediction_correctness_mia(x, y, probs):
    return y == np.argmax(probs.cpu(), axis=1)
```

**Core idea:** If the model gets the prediction right, the image was probably in training. Wrong predictions → likely not in training.

```python
np.argmax(probs.cpu(), axis=1)
```
The predicted class = the index with the highest probability.

```python
y == np.argmax(probs.cpu(), axis=1)
```
Returns True if the prediction matches the true label, False otherwise. This Boolean is the membership guess.

**Why this works:** An overfit model memorises training images and classifies them near-perfectly, but struggles on unseen data. A correct prediction is a proxy for "was trained on this."

**Limitation:** Very simple — any model will also correctly classify many non-training images it generalises well on.

---

## Cell 18 — Evaluate Attack 1

```python
preds = run_attack(prediction_correctness_mia)
compute_stats(preds, 'Prediction Correctness')
```

**Output:**
```
Prediction Correctness
  Precision: 0.6006
     Recall: 0.9822
   F1 Score: 0.7454
```

- **Recall 0.9822** = the attack correctly identifies 98.2% of training images as members (very high sensitivity)
- **Precision 0.6006** = but 40% of its "member" calls are wrong (it mistakes many non-members for members)
- **F1 0.7454** = decent overall, but imprecise

**Interpretation:** The model almost always gets training images right → high recall. But it also gets many non-training images right (it generalises somewhat) → low precision.

---

## Cell 19 — Attack 2: Prediction Loss MIA

```python
def prediction_loss_mia(x, y, probs):
    probs = probs.cpu().numpy()
    y = y.numpy()
    return np.array([probs[i][y[i]] for i in range(len(probs))])
```

**Core idea:** Members have low loss (high probability on their correct class). Non-members have higher loss (lower confidence on their class). Score = probability of the true class.

```python
probs[i][y[i]]
```
For image `i`, look up the probability assigned to its true class `y[i]`. This is equivalent to `exp(-loss)` — high value = low loss = likely a member.

**Why skip the log?** The comment says "we skip the log because we just want scores, and log is monotonic." Since log is a monotonically increasing function, ranking by `probs[i][y[i]]` gives the same ordering as ranking by `-log(probs[i][y[i]])` (the actual loss). For ROC/AUC we only care about ranking, not the absolute value.

**Analogy:** A student who studied (member) will score near 100% on an exam about the material they memorised. An unseen student scores lower. The exam score is the attack signal.

---

## Cell 20 — Evaluate Attack 2 (ROC plot)

```python
scores_pred_loss = run_attack(prediction_loss_mia)
plot_roc(scores_pred_loss, 'Prediction Loss-based MIA')
```

Plots the ROC curve for the loss-based attack. Expected AUC slightly above 0.5 — this is a weak signal on its own.

---

## Cell 21 — Attack 3: Prediction Confidence MIA

```python
def prediction_confidence_mia(x, y, probs):
    probs = probs.cpu().numpy()
    return np.array(np.max(probs, axis=1))
```

**Core idea:** Members → model is very confident (high max probability). Non-members → model is more uncertain (lower max probability).

```python
np.max(probs, axis=1)
```
The highest probability across all 10 classes, for each image. This is the model's "confidence score" regardless of which class it picked.

**Difference from Loss MIA:** Loss MIA uses probability on the *true* class. Confidence MIA uses the probability on *whatever class the model picks* — doesn't care whether that's the correct class.

**Why this helps:** Overfit models are extremely confident on training data (probability near 1.0 for the correct class). On unseen data, they spread probability more evenly across classes.

---

## Cell 22 — Evaluate Attack 3

```python
scores_confidence = run_attack(prediction_confidence_mia)
plot_roc(scores_confidence, 'Prediction Confidence-based MIA')
```

Similar to the loss-based attack — a moderate signal.

---

## Cell 23 — Attack 4: Prediction Entropy MIA

```python
from scipy.stats import entropy

def prediction_entropy_mia(x, y, probs):
    probs = probs.cpu().numpy()
    return np.array([-entropy(dist) for dist in probs])
```

**Core idea:** Members → low entropy (model is very certain → probability mass concentrated on one class). Non-members → high entropy (model is uncertain → probability spread across classes). We return **negative** entropy so that higher = more likely member.

```python
from scipy.stats import entropy
```
Shannon entropy: `H(p) = -Σ p_i * log(p_i)`. High entropy = uncertain distribution. Low entropy = confident, peaked distribution.

```python
[-entropy(dist) for dist in probs]
```
For each image, compute `-H(p)`. The negative sign means: high value (close to 0) = low entropy = confident = member. This lets us use the same "higher score = more likely member" convention as the other attacks.

**Analogy:** A confident expert gives one clear answer (low entropy). An uncertain person hedges across all options (high entropy). The model behaves like an expert on data it trained on.

---

## Cell 24 — Evaluate Attack 4

```python
scores_pred_entropy = run_attack(prediction_entropy_mia)
plot_roc(scores_pred_entropy, 'Prediction Entropy-based MIA')
```

Expected to have similar AUC to confidence and loss attacks.

---

## Cell 25 — Compare all three attacks

```python
plot_roc(
    scores_pred_loss,      'prediction_loss_mia',
    scores_confidence,     'prediction_confidence_mia',
    scores_pred_entropy,   'prediction_entropy_mia'
)
```

Plots all three ROC curves on the same graph. Key insight: **all three carry similar information** because confidence, loss, and entropy are mathematically related. They all derive from the same probability distribution `probs`.

---

## Cell 26 — Markdown: Shadow Model Attack

The simple attacks above only use the model's output confidence. The **shadow model attack** goes further: it trains a *separate classifier* to learn what distinguishes member outputs from non-member outputs.

**Intuition:**
1. The attacker has 30K images (`holdout_set`) the target model was NOT trained on.
2. The attacker trains several "shadow" models on subsets of those 30K images.
3. For each shadow model, the attacker knows which images were/weren't in training → can label outputs as "member" or "non-member."
4. The attacker trains a small **attack model** on these labelled shadow outputs.
5. The trained attack model is then used to classify outputs from the *real* target model.

**Key assumption:** Shadow models behave similarly to the target model → the patterns they learn generalise.

---

## Cell 27 — Train a shadow model

```python
from torchvision.models import resnet18

def train_shadow_model(in_sample):
    model = resnet18()
    model.fc = nn.Linear(512, 10)
    model = CNN()              # ← NOTE: overrides resnet18 above!

    model = model.to(device)

    BATCH_SIZE = 50
    MAX_EPOCHS = 20

    train_loader = torch.utils.data.DataLoader(in_sample, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters())

    model.train()
    losses = []

    for epoch in tqdm(range(MAX_EPOCHS), postfix='Epoch', leave=False):
        count = 0
        loss_sum = 0
        for data, targets in tqdm(train_loader, leave=False, postfix='Train'):
            optimizer.zero_grad()
            data = data.to(device)
            targets = targets.to(device)
            logits = model(data)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            loss_sum += loss.cpu().detach().numpy()
            count += 1
        losses.append(loss_sum / count)
        if len(losses) > 2 and losses[-1] > losses[-2]:
            break  # simple early stopping

    return model
```

**Line by line:**

```python
model = resnet18()
model.fc = nn.Linear(512, 10)
model = CNN()
```
⚠️ **NOTE:** The first two lines set up a ResNet18, but the third line `model = CNN()` **overwrites** it with our simpler CNN. This looks like leftover code — effectively, shadow models are CNNs identical to the target model.

```python
if len(losses) > 2 and losses[-1] > losses[-2]:
    break
```
**Early stopping**: if the loss went up in the last epoch (started overfitting or diverging), stop training early. This saves time compared to always running the full 20 epochs.

**Why train 5 shadow models?** The attack model needs labelled training data. Each shadow model provides thousands of (output, member/non-member) pairs. More shadow models → richer, more diverse training set → better attack model.

---

## Cell 28 — Collect predictions from a model

```python
def collect_preds(model, ds, batch_size=50):
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, pin_memory=True)
    all_preds = []
    all_labels = []
    for images, labels in loader:
        model_input = images
        model_input = images.to(device)
        with torch.no_grad():
            outputs = nn.functional.softmax(model(model_input))  # ← missing dim= (causes warning)
        all_preds.append(outputs.cpu().detach().numpy())
        all_labels.append(labels.cpu())

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    return all_preds, all_labels
```

Gets the model's softmax probabilities and the true class labels for all images in a dataset.

**Note:** `nn.functional.softmax(model(model_input))` is missing `dim=1`. This triggers a `UserWarning: Implicit dimension choice for softmax has been deprecated`. It still works but is bad practice.

Returns:
- `all_preds`: shape `[N, 10]` — probability distributions
- `all_labels`: shape `[N]` — true class labels (0–9)

---

## Cell 29 — Collect attack training data from one shadow model

```python
def collect_training_dataset_for_attack_model(model, in_sample, out_of_sample):
    p_in_sample, c_in_sample = collect_preds(model, in_sample)
    l_in_sample = np.array([True for _ in range(len(p_in_sample))], dtype=bool)
    
    p_out_of_sample, c_out_of_sample = collect_preds(model, out_of_sample)
    l_out_of_sample = np.array([False for _ in range(len(p_out_of_sample))], dtype=bool)

    preds = np.concatenate([p_in_sample, p_out_of_sample])
    classes = np.concatenate([c_in_sample, c_out_of_sample])
    labels = np.concatenate([l_in_sample, l_out_of_sample])

    return preds, classes, labels
```

**What it does:** Given a trained shadow model, collects its output distributions for both training images (members) and held-out images (non-members), with ground truth labels.

```python
p_in_sample, c_in_sample = collect_preds(model, in_sample)
l_in_sample = np.array([True for _ in range(len(p_in_sample))], dtype=bool)
```
Get probabilities for the 7,500 images the shadow model was trained on → label them all True (member).

```python
p_out_of_sample, c_out_of_sample = collect_preds(model, out_of_sample)
l_out_of_sample = np.array([False for _ in range(len(p_out_of_sample))], dtype=bool)
```
Get probabilities for the other 7,500 images the shadow model didn't see → label them all False (non-member).

Returns three arrays:
- `preds`: [15000, 10] probability distributions
- `classes`: [15000] true class labels
- `labels`: [15000] True/False membership

This becomes training data for the attack model.

---

## Cell 30 — Train 5 shadow models

```python
NUM_SHADOW_MODELS = 5

probs = []
classes = []
labels = []

for n in tqdm(range(NUM_SHADOW_MODELS), postfix='Shadow Model Number'):
    in_sample, out_of_sample = random_split(holdout_set, [0.5, 0.5])
    model = train_shadow_model(in_sample)
    p, c, l = collect_training_dataset_for_attack_model(model, in_sample, out_of_sample)
    probs.append(p)
    classes.append(c)
    labels.append(l)

probs = np.concatenate(probs)
classes = np.concatenate(classes)
labels = np.concatenate(labels)
```

**Line by line:**

```python
NUM_SHADOW_MODELS = 5
```
Train 5 shadow models. More = better attack model training data.

```python
for n in tqdm(range(NUM_SHADOW_MODELS), postfix='Shadow Model Number'):
    in_sample, out_of_sample = random_split(holdout_set, [0.5, 0.5])
```
Each shadow model is trained on a random 50% of the 30K holdout set (= 15K images). The other 50% is the out-of-sample set.

```python
    model = train_shadow_model(in_sample)
```
Train a CNN on those 15K images (up to 20 epochs).

```python
    p, c, l = collect_training_dataset_for_attack_model(model, in_sample, out_of_sample)
```
Collect outputs labelled as member/non-member. Each shadow model contributes 15K rows.

```python
probs = np.concatenate(probs)    # shape: [75000, 10]
classes = np.concatenate(classes) # shape: [75000]
labels = np.concatenate(labels)   # shape: [75000] — True/False
```
After 5 shadow models: 75,000 labelled training examples for the attack model.

**Why this is powerful:** The attack model sees 75K examples of what member/non-member outputs look like across different models and random data splits. It learns a generalised rule for detecting membership.

---

## Cell 31 — AttackDataset

```python
class AttackDataset(Dataset):
    def __init__(self, probs, classes, labels):
        self._probs = probs
        self._classes = classes
        self._labels = labels

    def __len__(self):
        return len(self._probs)

    def __getitem__(self, idx):
        prob = self._probs[idx]         # [10] float — probability distribution
        cls = self._classes[idx]         # int — true class 0–9
        cls_enc = np.zeros(10)
        cls_enc[cls] = 1                 # one-hot encode: [0,0,...,1,...,0]
        x = np.concatenate([prob, cls_enc])  # [20] = [10 probs + 10 one-hot]
        y = self._labels[idx]            # True/False membership label

        x = torch.tensor(x, dtype=torch.float32)
        y = torch.tensor(y, dtype=torch.long)

        return x, y
```

**What it does:** Wraps the shadow model outputs into a dataset the attack model can train on.

**Input to attack model:** a 20-dimensional vector = 10 probability scores + 10 one-hot class encoding.

```python
cls_enc = np.zeros(10)
cls_enc[cls] = 1
```
One-hot encoding of the true class. If the image is class 3 (cat): `[0, 0, 0, 1, 0, 0, 0, 0, 0, 0]`. This tells the attack model which class was expected.

**Why include the class?** Different classes may have different overfitting patterns. The model might memorise "dog" images more than "airplane" images. Including the class lets the attack model learn class-specific membership signals.

```python
x = np.concatenate([prob, cls_enc])  # 10 + 10 = 20 features
```
The attack model's input: 20 numbers per image.

```python
y = torch.tensor(y, dtype=torch.long)
```
Converts the True/False label to a long integer (1 or 0). Required for `CrossEntropyLoss`.

---

## Cell 32 — Create attack dataset

```python
attack_set = AttackDataset(probs, classes, labels)
```

Wraps the 75K shadow model outputs into a `Dataset` object for training the attack model.

---

## Cell 33 — Define the attack model

```python
attack_model = nn.Sequential(
    nn.Linear(20, 40),    # 20 features → 40 hidden units
    nn.ReLU(),
    nn.Linear(40, 10),    # 40 → 10
    nn.ReLU(),
    nn.Linear(10, 2)      # 10 → 2 outputs: [score_for_non_member, score_for_member]
)
```

A small 3-layer MLP (Multi-Layer Perceptron). Input: 20 features (10 probabilities + 10 one-hot). Output: 2 logits (score for class 0=non-member, class 1=member).

**Why so small?** The attack model's job is simpler than image classification — it just needs to learn whether confidence patterns look more like member or non-member behaviour from a 20-dimensional input.

---

## Cell 34 — Train the attack model

```python
BATCH_SIZE = 100
EPOCHS = 20

train_loader = torch.utils.data.DataLoader(attack_set, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(attack_model.parameters())

attack_model.train()
losses = []

for epoch in tqdm(range(EPOCHS), postfix='Epoch', leave=False):
    count = 0
    loss_sum = 0
    for data, targets in tqdm(train_loader, leave=False, postfix='Train'):
        optimizer.zero_grad()
        logits = attack_model(data)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        loss_sum += loss.cpu().detach().numpy()
        count += 1
    losses.append(loss_sum / count)
```

Standard training loop — identical pattern to target model training. Note: the attack model trains on CPU (no `.to(device)` here since it's a tiny MLP).

**⚠️ Warning:** `DeprecationWarning: In future, it will be an error for 'np.bool_' scalars to be interpreted as an index` — because `y = torch.tensor(y, dtype=torch.long)` in `AttackDataset.__getitem__` interprets a numpy bool as an index. Future numpy versions will reject this. Fix: cast with `int(y)` first.

---

## Cell 35 — Plot attack model loss

```python
plt.plot(losses)
plt.title('Train loss')
plt.xlabel('Epoch')
_ = plt.ylabel('Loss')
```

Should show steady decrease — the attack model is learning to distinguish member vs non-member outputs.

---

## Cell 36 — Set attack model to eval mode

```python
attack_model.eval()
```

Switch off training mode (no dropout, no gradient accumulation).

---

## Cell 37 — Shadow model attack function

```python
def shadow_model_attack(x, y, probs):
    X = torch.cat([
        probs.cpu(),
        nn.functional.one_hot(y, num_classes=10),
    ], dim=1)

    pred_probs = attack_model(X)
    return pred_probs[:, 1].cpu().detach().numpy()
```

```python
X = torch.cat([
    probs.cpu(),                              # [N, 10] — probability scores
    nn.functional.one_hot(y, num_classes=10), # [N, 10] — one-hot class encoding
], dim=1)
```
Builds the 20-dimensional input for the attack model. `torch.cat(..., dim=1)` concatenates along the feature dimension.

```python
pred_probs = attack_model(X)
```
Forward pass through the trained attack model. Output: `[N, 2]` — two scores per image.

```python
return pred_probs[:, 1].cpu().detach().numpy()
```
`[:, 1]` = the score for class 1 = "member." Higher score → more likely member. This is returned as continuous scores for ROC curve plotting.

---

## Cell 38 — Evaluate shadow model attack

```python
scores = run_attack(shadow_model_attack)
plot_roc(scores, 'Shadow Model')
```

**Expected result:** AUC significantly above 0.5 — the shadow model attack is more powerful than the simple attacks because it learned attack patterns from 75K examples.

---

## Cell 39 — Markdown: DP-SGD Defense

### What is Differential Privacy?

**Formal definition:** A training algorithm is (ε, δ)-differentially private if:

> Removing any single training example changes the model's output distribution by at most a factor of e^ε (with probability at least 1−δ).

**In plain English:** The model's behaviour looks almost identical whether or not any individual record was in the training set. If an attacker can't tell whether you were in training, MIA fails by design.

**Key hyperparameters:**

| Parameter | What it does |
|---|---|
| **Max Grad Norm** | Clips each sample's gradient to this L2 norm before averaging. Limits how much any one training point can influence the model. |
| **Noise Multiplier** | Gaussian noise added to gradients after clipping. More noise = stronger privacy but lower accuracy. |
| **Epsilon (ε)** | Privacy budget. Lower ε = stronger privacy. ε=1.0 is very strong. |
| **Delta (δ)** | Probability of the privacy guarantee failing. Set to 1/N where N = dataset size. |

**Analogy:** Imagine averaging grades in a class. DP-SGD is like first capping any student's grade at a maximum (clipping), then adding random noise to the average before publishing. The published average is now plausibly deniable — you can't tell if any specific student was included.

---

## Cell 40 — Install Opacus

```python
!pip install opacus
```

**Opacus** is Facebook AI's PyTorch library for differentially private training. It implements DP-SGD by:
1. Computing per-sample gradients (not average gradients)
2. Clipping each per-sample gradient to `max_grad_norm`
3. Averaging the clipped gradients
4. Adding calibrated Gaussian noise to the average
5. Tracking the privacy budget (ε, δ) across all training steps

---

## Cell 41 — Imports for DP training

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from opacus import PrivacyEngine
```

`PrivacyEngine` is the main Opacus class. It wraps your model, optimiser, and data loader to make training differentially private.

---

## Cell 42 — Reload CIFAR-10 with normalisation

```python
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])
train_set = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
train_loader = DataLoader(train_set, batch_size=50, shuffle=True, pin_memory=True)
test_set = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
test_loader = DataLoader(test_set, batch_size=50, shuffle=True, pin_memory=True)
```

**Note:** This overwrites the earlier `train_set` with a version using `Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))`. This shifts pixel values from [0,1] to [-1,+1] — standard normalisation that often improves training stability.

Also uses the full CIFAR-10 train/test split (50K train, 10K test) rather than the earlier 25/25/50 split.

---

## Cell 43 — Device selection (repeated)

```python
device = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
```

Same pattern as Cell 8. Repeated because this is a fresh section of the notebook.

---

## Cell 44 — DP-compatible model (no BatchNorm!)

```python
def get_model():
    model = nn.Sequential(
        nn.Conv2d(3, 32, 3),
        nn.ReLU(),
        #nn.BatchNorm2d(32),    ← COMMENTED OUT
        nn.MaxPool2d(2, 2),
        ...
    )
    return model
```

**Critical difference from Cell 6:** All `BatchNorm2d` layers are commented out.

**Why?** BatchNorm computes statistics *across the batch* (mean and variance over all samples). But DP-SGD needs to compute per-sample gradients — each sample's gradient must be independent. BatchNorm's cross-sample dependency breaks this. Opacus will error if you try to use BatchNorm with DP-SGD.

**Alternative in practice:** Replace BatchNorm with **GroupNorm** or **LayerNorm** (these compute statistics within each sample, not across the batch).

---

## Cell 45 — Instantiate model and optimiser

```python
model1 = get_model()
model1 = model1.to(device)

criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model1.parameters())
```

Named `model1` to avoid overwriting the `model` variable used for shadow models.

---

## Cell 46 — Training function

```python
def train(dataloader, model, loss_func, optimizer):
    size = len(dataloader.dataset)
    model.train()
    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        pred = model(X)
        loss = criterion(pred, y)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()    # ← Note: zero_grad AFTER step (different order from before)

        if batch % 100 == 0:
            loss, current = loss.item(), (batch + 1) * len(X)
            print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")
```

**Note:** `optimizer.zero_grad()` is called AFTER `optimizer.step()` here (instead of before). This is equivalent functionally (gradients are cleared before the *next* batch).

---

## Cell 47 — Test function

```python
def test(dataloader, model, loss_func):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.eval()
    test_loss, correct = 0, 0
    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            test_loss += criterion(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()
    test_loss /= num_batches
    correct /= size
    print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")
```

```python
pred.argmax(1) == y
```
Compares predicted class (highest logit) to true class. Returns a boolean tensor.

```python
.type(torch.float).sum().item()
```
Converts True/False → 1/0, sums them, and extracts the Python scalar.

---

## Cell 48 — Train non-private baseline model (50 epochs)

```python
epochs = 50
for epoch in range(epochs):
    print(f"Epoch {epoch+1}\n-------------------------------")
    train(train_loader, model1, criterion, optimizer)
    test(test_loader, model1, criterion)
print("Done!")
```

Trains the model **without** privacy for 50 epochs. This is the baseline — higher accuracy but vulnerable to MIA. Used for comparison with the DP version.

---

## Cell 49 — Set privacy parameters

```python
epsilon = 1.0
delta = 1e-5
max_per_sample_grad_norm = 1.0
epochs = 20
```

| Parameter | Value | Meaning |
|---|---|---|
| `epsilon = 1.0` | Privacy budget | Very strong privacy — each sample influences the model by at most e^1.0 ≈ 2.7× |
| `delta = 1e-5` | Failure probability | 1/100,000 chance the privacy guarantee fails — appropriate for a 50K training set |
| `max_per_sample_grad_norm = 1.0` | Gradient clipping | Each sample's gradient is clipped to L2 norm ≤ 1.0 before averaging |
| `epochs = 20` | Training duration | Fewer epochs than baseline (50) to stay within privacy budget |

**Trade-off:** Smaller ε = stronger privacy but requires more noise = lower model accuracy. ε=1.0 gives strong privacy but will reduce accuracy noticeably.

---

## Cell 50 — Wrap with Privacy Engine

```python
privacy_engine = PrivacyEngine()

model1, optimizer, train_loader = privacy_engine.make_private_with_epsilon(
    module=model1.train(),
    optimizer=optimizer,
    data_loader=train_loader,
    epochs=epochs,
    target_epsilon=epsilon,
    target_delta=delta,
    max_grad_norm=max_per_sample_grad_norm,
)
```

```python
privacy_engine = PrivacyEngine()
```
Creates the Opacus privacy engine.

```python
model1, optimizer, train_loader = privacy_engine.make_private_with_epsilon(...)
```
This one call does all the magic:
- **Wraps the model** with hooks to compute per-sample gradients
- **Wraps the optimiser** to clip and add noise to gradients
- **Wraps the data loader** to use Poisson subsampling (required for DP guarantees)
- **Computes the noise multiplier** automatically from (epsilon, delta, epochs, dataset_size)

Returns modified versions of model, optimiser, and loader. You then use these modified versions for training.

```python
UserWarning: Secure RNG turned off.
```
By default, Opacus uses the standard PyTorch RNG for speed. For production use, turn on `secure_mode=True` which uses a cryptographically secure RNG.

---

## Cell 51 — Train the private model

```python
for epoch in range(epochs):
    print(f"Epoch {epoch+1}\n-------------------------------")
    train(train_loader, model1, criterion, optimizer)
    test(test_loader, model1, criterion)
print("Done!")
```

Same training loop as before, but now `train_loader`, `model1`, and `optimizer` are all DP-wrapped. Under the hood:
1. For each batch, compute the gradient for each sample individually
2. Clip each sample's gradient to L2 norm ≤ 1.0
3. Average the clipped gradients
4. Add Gaussian noise calibrated to achieve ε=1.0 after 20 epochs
5. Update weights with the noisy average gradient

**Expected result:** Lower accuracy than the non-private 50-epoch model, but significantly reduced MIA attack success. The model has "forgotten" which specific samples it saw.

---

## Key Results Summary

| Model | Test Accuracy | MIA Vulnerability |
|---|---|---|
| Non-private (30 epochs, 15K train) | 65.32% | High — overfit, easy target |
| Non-private (50 epochs, 50K train) | ~75–80% | Moderate |
| DP-SGD (ε=1.0, 20 epochs) | Lower (~60–65%) | Low — MIA AUC near 0.5 |

---

## MIA Attack Summary

| Attack | Signal Used | Complexity | Typical AUC |
|---|---|---|---|
| Prediction Correctness | Correct/wrong prediction | Trivial | ~0.55–0.60 |
| Prediction Loss | P(true class) | Simple | ~0.58–0.65 |
| Prediction Confidence | max(probs) | Simple | ~0.58–0.65 |
| Prediction Entropy | −H(probs) | Simple | ~0.58–0.65 |
| Shadow Model Attack | Learned meta-classifier | Advanced | ~0.65–0.75 |

---

## Big Picture: Why Privacy Matters

Think of a model trained on medical records. Even without seeing the training data:
- If the model is highly confident on your medical record → it was probably trained on you → your health condition is exposed
- This is a **privacy breach** even though the attacker never "hacked" the database

DP-SGD prevents this by ensuring the model would have learned *approximately the same thing* whether or not your record was included. The noise injected into training obscures individual contributions.

**The fundamental tradeoff:** Utility vs. Privacy. More noise = stronger privacy = less accurate model. DP-SGD lets you quantify exactly how much privacy you're getting for a given accuracy cost.
