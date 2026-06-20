# 📄 Deep Learning File 1: `mnist_lenet5+.ipynb` 
## What is this whole program doing?

This program teaches an AI to **read handwritten digits** — the numbers 0 through 9 — written by humans. The dataset used is called **MNIST**, which is one of the most famous datasets in all of AI/machine learning. It contains 70,000 small images of handwritten digits collected from real people.

The AI model used is called **LeNet-5** — a classic neural network architecture designed by scientist Yann LeCun back in 1998. It was originally built to read handwritten ZIP codes on envelopes for the US Postal Service. It's historically one of the first successful deep learning models ever built.

**Real-life analogy:** Imagine teaching a child to recognise the numbers 0–9 by showing them thousands of examples of each digit written by different people in different handwriting styles. Some people write "1" with a slant, some write "7" with a line through it. The child learns to recognise the digit regardless of how it's written. That's exactly what this AI does.

---

## 🔷 CELL 0 — Importing Libraries

```python
import torch
import torch.nn as nn
import torch.optim as optim
```
PyTorch and its components — same as all previous files.
- `torch` — the main AI library
- `nn` — neural network building blocks (layers, activations)
- `optim` — optimisers (what makes the AI learn and improve)

---

```python
import torchvision
import torchvision.transforms as transforms
```
**New library — `torchvision`!**
`torchvision` is a companion library to PyTorch specifically for **computer vision** (working with images). It provides:
- Ready-made famous datasets (MNIST, CIFAR-10, ImageNet, etc.) that download automatically
- Image transformation tools (resizing, cropping, normalising, etc.)
- Pre-built model architectures

`torchvision.transforms` is the sub-module for image preprocessing — it lets you chain together multiple image operations.

**Real-life analogy:** If PyTorch is a general-purpose kitchen, `torchvision` is a specialist baking kit with ready-made cake moulds (datasets) and specialised tools (transforms) specifically for image work.

---

```python
import matplotlib.pyplot as plt
import numpy as np
```
Matplotlib for plotting graphs and displaying images. NumPy for numerical operations. Same as all previous files.

---

## 🔷 CELL 1 — Load the MNIST Dataset

```python
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
```
**What it does:** Creates a **pipeline of image transformations** — two steps applied to every image in sequence.

`transforms.Compose([...])` chains multiple transforms together so they run one after another, like an assembly line.

---

**Step 1:**
```python
transforms.ToTensor()
```
**What it does:** Converts a raw image (PIL format) into a PyTorch tensor and rescales pixel values from **0–255** to **0.0–1.0**.

**Why:** PyTorch works with tensors, not PIL images. Also, keeping pixel values in 0–1 range makes training more stable.

**Real-life analogy:** Like converting a photo from a physical print into a digital file — the content stays the same but the format changes to something the computer can work with.

---

**Step 2:**
```python
transforms.Normalize((0.5,), (0.5,))
```
**What it does:** Normalises pixel values from range [0.0, 1.0] to range **[-1.0, 1.0]**.

The formula is: `(pixel - mean) / std` = `(pixel - 0.5) / 0.5`
- A pixel value of 0.0 → (0.0 - 0.5) / 0.5 = **-1.0**
- A pixel value of 0.5 → (0.5 - 0.5) / 0.5 = **0.0**
- A pixel value of 1.0 → (1.0 - 0.5) / 0.5 = **+1.0**

The `(0.5,)` is a tuple with one value because MNIST images are **grayscale** (1 colour channel). For RGB images it would be `(0.5, 0.5, 0.5)` — one value per channel.

**Why normalise to [-1, 1]?** Neural networks learn better when input values are centred around 0. It prevents any one pixel from dominating, and helps gradients flow more smoothly during backpropagation.

**Real-life analogy:** Like converting exam scores from 0–100 to -1 to +1, where 0 is average. It puts everyone on a common scale centred at zero.

---

```python
trainset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
```
**What it does:** Downloads and loads the MNIST **training set**.
- `root='./data'` — saves the downloaded files in a folder called `data` in the current directory
- `train=True` — loads the **training** portion (60,000 images)
- `download=True` — automatically downloads from the internet if not already saved
- `transform=transform` — applies our two-step transform (ToTensor + Normalize) to every image

**The output shows download attempts:** It first tries `yann.lecun.com` (the original host), gets a 404 error (file not found), then falls back to a mirror on AWS (`ossci-datasets.s3.amazonaws.com`) and succeeds.

---

```python
trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True)
```
**What it does:** Creates a DataLoader that feeds training images in **batches of 64**, shuffled randomly each epoch.

---

```python
testset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)
testloader = torch.utils.data.DataLoader(testset, batch_size=64, shuffle=False)
```
**What it does:** Same as above but for the **test set**.
- `train=False` — loads the **test** portion (10,000 images)
- `shuffle=False` — no need to shuffle test data

**MNIST summary:**
- 60,000 training images + 10,000 test images = 70,000 total
- Each image: 28×28 pixels, greyscale (1 colour channel)
- 10 classes: digits 0 through 9
- Collected from US Census Bureau employees and high school students

---

## 🔷 CELL 2 — Define the LeNet-5 Model

### What is LeNet-5?

LeNet-5 is one of the **oldest and most famous CNN architectures** in deep learning history. It was designed by Yann LeCun in 1998 and was used commercially by banks to read handwritten cheque amounts. The "5" refers to the fact that it has 5 layers with learnable weights (2 conv layers + 3 fully connected layers).

```python
class LeNet5(nn.Module):
    def __init__(self):
        super(LeNet5, self).__init__()
```
Creates the LeNet-5 class. `super().__init__()` is the required PyTorch setup call.

---

```python
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, stride=1, padding=2)
```
**First convolutional layer:**
- `1` input channel — MNIST images are grayscale (1 channel, not 3 like RGB)
- `6` output filters — learns 6 different patterns to look for
- `kernel_size=5` — uses a 5×5 pixel scanning window (larger than the 3×3 used in File 1)
- `stride=1` — moves the window one pixel at a time
- `padding=2` — adds 2 pixels of border so a 28×28 input stays 28×28 after the convolution

**Output size:** 6 × 28 × 28

**Real-life analogy:** 6 different detectives, each looking at a 5×5 pixel patch of the image, sliding across the whole image one pixel at a time. One detective spots horizontal edges, another spots vertical lines, another spots curves, etc.

---

```python
        self.relu = nn.ReLU()
```
**What it does:** Creates one ReLU activation object that will be reused in the forward pass.
In previous files (File 1), ReLU was applied using `F.relu()`. Here it's saved as a layer object and reused — both approaches work exactly the same way.

**What ReLU does:** Turns any negative number to 0, keeps positive numbers as-is. This adds non-linearity so the model can learn complex patterns.

---

```python
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)
```
**New concept — Average Pooling!**
`AvgPool2d` takes a 2×2 block of pixels and replaces it with the **average** of those 4 values.

**Compare to File 1's MaxPool2d:**
- `MaxPool2d` — keeps the **maximum** value in each 2×2 block (most common today)
- `AvgPool2d` — keeps the **average** of the 2×2 block (used in original LeNet-5)

Both shrink the image by half (stride=2 means the window jumps 2 pixels each step).

**Real-life analogy:**
- MaxPool = "What's the most activated (strongest signal) in this region?" → Good for detecting if a feature exists
- AvgPool = "What's the average activation in this region?" → Good for capturing the overall presence of a feature

The original LeNet-5 used AvgPool. Modern CNNs mostly use MaxPool because it works better in practice, but AvgPool is still used in some architectures.

---

```python
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5, stride=1)
```
**Second convolutional layer:**
- `6` input channels (from conv1's 6 output filters)
- `16` output filters — now learning 16 more complex patterns
- `kernel_size=5` — 5×5 scanning window
- No `padding` — so the image shrinks by 4 pixels (2 on each side): 14×14 → 10×10

**Output size:** 16 × 10 × 10

**Why no padding here?** In the original LeNet-5 design, the second conv layer was intended to shrink the spatial size. It's a design choice.

---

```python
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
```
**First fully-connected layer:**
- Input: `16 * 5 * 5 = 400` — after two pooling operations, the 16 feature maps are each 5×5
- Output: `120` neurons

**How we get 5×5:**
- Start: 28×28
- After conv1 (padding=2): 28×28 (unchanged)
- After pool1 (÷2): 14×14
- After conv2 (no padding, kernel=5): 14-5+1 = 10×10
- After pool2 (÷2): 5×5 ✅

So after flattening: 16 × 5 × 5 = **400 features**.

---

```python
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)
```
**Second and third fully-connected layers:**
- fc2: 120 → 84 neurons
- fc3: 84 → **10 neurons** (one per digit: 0, 1, 2, ..., 9)

The numbers 120 and 84 are the original LeNet-5 design choices by Yann LeCun. 84 was chosen because it relates to a particular encoding standard he used at the time.

---

### The Forward Pass

```python
    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
```
**What it does:** Passes `x` through conv1, then ReLU, then pooling — all in one line.

Reading from inside out:
1. `self.conv1(x)` — apply first convolution → 6×28×28
2. `self.relu(...)` — apply ReLU activation
3. `self.pool(...)` — apply average pooling → 6×14×14

---

```python
        x = self.pool(self.relu(self.conv2(x)))
```
Same thing for the second conv layer:
1. `self.conv2(x)` — apply second convolution → 16×10×10
2. `self.relu(...)` — ReLU activation
3. `self.pool(...)` — average pooling → 16×5×5

---

```python
        x = x.view(-1, 16 * 5 * 5)
```
**What it does:** Flattens the 3D tensor (16×5×5) into a 1D list of 400 numbers.
- `-1` means "auto-calculate the batch size"
- `16 * 5 * 5 = 400` is the total features per image

**Real-life analogy:** Like unfolding a 3D Rubik's cube into a flat line of 400 coloured squares.

---

```python
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x
```
Passes through the 3 fully-connected layers:
- fc1 with ReLU: 400 → 120
- fc2 with ReLU: 120 → 84
- fc3 (no activation): 84 → 10 raw scores

**Why no activation on fc3?** The final output is 10 raw scores (called **logits**). We don't need sigmoid or softmax here because `CrossEntropyLoss` (used next) applies softmax internally.

---

## 🔷 CELL 3 — Setup, Training, and Accuracy Tracking

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = LeNet5().to(device)
```
Checks for GPU availability. Unlike File 1's bug (checking CUDA but specifying MPS), this correctly checks for CUDA and falls back to CPU. Creates the model and moves it to the available device.

---

```python
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
```
- `CrossEntropyLoss` — the right loss function for **multi-class** classification (10 digit classes). Same as File 1.
- `Adam` optimiser with learning rate 0.001.

**Why CrossEntropyLoss and not BCELoss?** BCELoss (used in Files 2, 3, 4) is for **binary** decisions (fraud/not fraud, spam/ham). CrossEntropyLoss handles **multiple classes** at once — here we need to choose among 10 possible digits.

---

```python
num_epochs = 10
train_loss, train_acc = [], []
```
Sets up 10 training epochs and two empty lists to track loss and accuracy over time.

---

```python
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
**New function — `compute_accuracy`!** This is a reusable function to measure how accurate the model is on any dataset. Let's break it down line by line:

---

```python
    correct, total = 0, 0
```
Two counters: `correct` = number of right predictions, `total` = total predictions made.

---

```python
    with torch.no_grad():
```
No gradient calculation — we're just measuring, not learning. Saves memory and time.

---

```python
            outputs = model(images)
```
Runs the batch through the model. Outputs shape: `(64, 10)` — for each of 64 images, 10 scores (one per digit).

---

```python
            _, predicted = torch.max(outputs, 1)
```
**Key line!** `torch.max(outputs, 1)` finds the maximum value along dimension 1 (across the 10 class scores) and returns two things:
- `_` — the actual maximum value (we don't need this, so we discard it with `_`)
- `predicted` — the **index** of the maximum value = the predicted digit (0–9)

**Example:** If outputs for one image are `[0.1, 0.05, 0.8, 0.02, ...]`, `torch.max` returns index `2` → predicted digit is `2`.

**Real-life analogy:** Like 10 judges each giving a score for a contestant. `torch.max` finds which judge gave the highest score — that judge's number (0–9) is the predicted digit.

---

```python
            total += labels.size(0)
```
`labels.size(0)` = batch size (how many images in this batch, usually 64). Adds it to the running total.

---

```python
            correct += (predicted == labels).sum().item()
```
`(predicted == labels)` — compares each prediction to the true label. Returns a tensor of True/False values.
`.sum()` — counts the Trues (correct predictions).
`.item()` — converts the tensor to a plain Python number.

---

```python
    return correct / total
```
Returns accuracy as a fraction (e.g., 0.9881 = 98.81%).

---

### The Training Loop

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
```
**What's new here:** `enumerate(trainloader)` gives both a counter `i` and the batch `(images, labels)`. The counter `i` isn't actually used in this loop, but it's available if needed (e.g., for logging every N batches).

Everything else is the same training loop pattern seen in all previous files.

---

```python
    train_loss.append(running_loss / len(trainloader))
    train_acc.append(compute_accuracy(trainloader))
    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {train_loss[-1]:.4f}, Accuracy: {train_acc[-1]:.4f}")
```
**What's new:** After each epoch, we call `compute_accuracy(trainloader)` to measure training accuracy — something not done in previous files (they only tracked loss).

**Training output:**
```
Epoch 1/10,  Loss: 0.3004, Accuracy: 0.9646   ← 96.46% after just 1 epoch!
Epoch 2/10,  Loss: 0.0866, Accuracy: 0.9810
Epoch 3/10,  Loss: 0.0639, Accuracy: 0.9847
Epoch 4/10,  Loss: 0.0500, Accuracy: 0.9857
Epoch 5/10,  Loss: 0.0409, Accuracy: 0.9882
Epoch 6/10,  Loss: 0.0364, Accuracy: 0.9907
Epoch 7/10,  Loss: 0.0314, Accuracy: 0.9919
Epoch 8/10,  Loss: 0.0265, Accuracy: 0.9923
Epoch 9/10,  Loss: 0.0238, Accuracy: 0.9938
Epoch 10/10, Loss: 0.0194, Accuracy: 0.9957   ← 99.57% by end!
```

The model starts at 96.46% accuracy after just 1 epoch — remarkable! By epoch 10 it reaches 99.57%. This shows LeNet-5 is excellent at this task.

---

## 🔷 CELL 4 — Plot Training Loss and Accuracy

```python
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
```
Creates a figure that is 12 inches wide, 4 inches tall.
`plt.subplot(1, 2, 1)` — creates a grid of 1 row, 2 columns, and selects the **1st** slot (left plot).

```python
plt.plot(range(1, num_epochs+1), train_loss, marker='o', label='Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss')
plt.legend()
```
Plots the training loss curve — a line with dots at each epoch, going down from 0.3004 to 0.0194.

```python
plt.subplot(1, 2, 2)
plt.plot(range(1, num_epochs+1), train_acc, marker='o', label='Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Training Accuracy')
plt.legend()
plt.show()
```
`plt.subplot(1, 2, 2)` — selects the **2nd** slot (right plot). Plots the training accuracy curve going up from 0.9646 to 0.9957.

**Why plot both?** Loss going down and accuracy going up together is the ideal training behaviour — they confirm each other. If loss goes down but accuracy doesn't improve, something is wrong.

---

## 🔷 CELL 5 — Test the Model on Unseen Data

```python
test_acc = compute_accuracy(testloader)
print(f"Test Accuracy: {test_acc:.4f}")
```
**Output: `Test Accuracy: 0.9881`**

Runs the same `compute_accuracy` function on the **test set** (10,000 images the model has never seen).

**Result: 98.81% accuracy** — the model correctly identifies 9,881 out of 10,000 handwritten digit images it has never seen before. Only 119 mistakes out of 10,000.

Note: Training accuracy (99.57%) is slightly higher than test accuracy (98.81%) — this is completely normal and expected. The model has seen the training images many times, so it naturally performs slightly better on them.

---

## 🔷 CELL 6 — Test on a Single Random Image

```python
def test_digit(model, testloader, device):
    random_index = random.randint(0, len(testset) - 1)
    image, label = testset[random_index]
```
**What it does:** Picks a random image from the test set.
- `random.randint(0, len(testset) - 1)` — picks a random number between 0 and 9,999
- `testset[random_index]` — retrieves that image and its true label

---

```python
    image = image.unsqueeze(0).to(device)
```
**New concept — `unsqueeze(0)`!**
The model always expects a **batch** of images, even if we're only feeding one. So we need to add a fake "batch" dimension.

- `image` shape before: `(1, 28, 28)` — 1 channel, 28×28 pixels
- After `unsqueeze(0)`: `(1, 1, 28, 28)` — batch of 1 image, 1 channel, 28×28

`unsqueeze(0)` inserts a new dimension at position 0 (the batch dimension).

**Real-life analogy:** A factory machine is designed to process boxes of items. Even if you only have 1 item, you still need to put it in a box first. `unsqueeze(0)` is like putting your single item in a box.

---

```python
    with torch.no_grad():
        output = model(image)
        _, predicted = torch.max(output, 1)
```
Runs the single image through the model. `torch.max` picks the digit with the highest score — same as before.

---

```python
    if predicted.item() > 5:
        print(f"The predicted digit ({predicted.item()}) is higher than 5.")
        test = "The predicted digit is higher than 5."
    else:
        print(f"The predicted digit ({predicted.item()}) is not higher than 5.")
        test = "The predicted digit is not higher than 5."
```
**What it does:** An extra check — tells you whether the predicted digit is greater than 5 (i.e., 6, 7, 8, or 9) or not (0–5).

This is a simple demonstration of using the model's output for a downstream decision. In a real system you might do something like: "if digit > 5, route this cheque to a different department."

---

```python
    plt.imshow(image.cpu().squeeze().numpy(), cmap='gray')
    plt.title(f"Predicted digit: {predicted.item()}, Result: {test}")
    plt.show()
```
Displays the image with the prediction as a title.

- `image.cpu()` — moves tensor from GPU to CPU (needed before converting to numpy)
- `.squeeze()` — removes the batch dimension: `(1, 1, 28, 28)` → `(1, 28, 28)` → `(28, 28)`
- `.numpy()` — converts to NumPy array for matplotlib to display
- `cmap='gray'` — displays in greyscale (since MNIST is black and white)

**`squeeze()` is the opposite of `unsqueeze()`:** `unsqueeze` adds a dimension, `squeeze` removes it.

---

## 🎯 Summary of What the Whole File Does

| Step | What Happens |
|------|-------------|
| 1 | Download 70,000 MNIST handwritten digit images automatically |
| 2 | Apply transforms: ToTensor (0–255 → 0–1) + Normalize (0–1 → -1 to 1) |
| 3 | Build the classic LeNet-5 CNN: 2 conv layers + 3 fully-connected layers |
| 4 | Train for 10 epochs on 60,000 images — reaches 99.57% training accuracy |
| 5 | Test on 10,000 unseen images → **98.81% accuracy** |
| 6 | Demonstrate on a single random image with visual output |

**Real-world use case:** LeNet-5 was used commercially by banks in the late 1990s to automatically read the amounts on handwritten cheques. Modern digit recognition systems (postal services, bank cheques, form digitisation) are all descendants of this idea.

---

## 🔑 Key New Concepts in This File

| Concept | What It Is | Why It Matters |
|---------|-----------|----------------|
| **MNIST** | 70,000 handwritten digit images | Famous benchmark dataset, used worldwide to test AI models |
| **`torchvision`** | PyTorch library for images | Provides ready-made datasets and image tools |
| **`transforms.Compose`** | Chaining image operations | Apply multiple preprocessing steps in sequence |
| **`transforms.ToTensor()`** | Image → tensor (scales 0–255 to 0–1) | Required to feed images into PyTorch models |
| **`transforms.Normalize`** | Rescales to [-1, 1] | Centres data around 0 for better training |
| **`AvgPool2d`** | Pools by taking the average | The original LeNet-5 pooling (vs MaxPool in modern CNNs) |
| **`torch.max(outputs, 1)`** | Finds index of highest score | Converts 10 raw scores into a single digit prediction |
| **`compute_accuracy()`** | Reusable accuracy function | Can evaluate any dataset (train or test) with one call |
| **`unsqueeze(0)`** | Adds a batch dimension | Required when feeding a single image to a batch-trained model |
| **`squeeze()`** | Removes a dimension | Opposite of unsqueeze — used before displaying image |
| **LeNet-5** | Classic 1998 CNN architecture | One of the first successful deep learning models ever built |

---

## 🔑 LeNet-5 Architecture at a Glance

```
Input:  1 × 28 × 28  (grayscale handwritten digit)
  ↓ conv1 (6 filters, 5×5, padding=2)
  6 × 28 × 28
  ↓ ReLU + AvgPool (2×2)
  6 × 14 × 14
  ↓ conv2 (16 filters, 5×5, no padding)
  16 × 10 × 10
  ↓ ReLU + AvgPool (2×2)
  16 × 5 × 5
  ↓ Flatten
  400
  ↓ fc1 (Linear 400→120) + ReLU
  120
  ↓ fc2 (Linear 120→84) + ReLU
  84
  ↓ fc3 (Linear 84→10)
  10 scores → digit 0–9
```
