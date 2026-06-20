# Chapter 0 — PyTorch Fundamentals: Complete Code Walkthrough

> A file-by-file, line-by-line explanation of all notebooks in Chapter 0.  
> Topics covered: Matplotlib, Tensors, Datasets, DataLoaders, Custom Datasets.

---

## Table of Contents

1. [File 1 — `basic_matplotlib.ipynb`](#file-1--basic_matplotlibipynb)
2. [File 2 — `0_tensorqs_tutorial.ipynb`](#file-2--0_tensorqs_tutorialipynb)
3. [File 3 — `1_dataLoad_tutorial.ipynb`](#file-3--1_dataload_tutorialipynb)
4. [File 4 — `Basic_Pytorch.ipynb`](#file-4--basic_pytorchipynb)
5. [File 5 — `Tutorial_Create_Custom_Dataset.ipynb`](#file-5--tutorial_create_custom_datasetipynb)
6. [Summary](#summary)

---

## File 1 — `basic_matplotlib.ipynb`

> **Why first?** Every other notebook uses matplotlib to visualise data. You need this tool before anything else.

---

### Setup

```python
import matplotlib.pyplot as plt
import numpy as np
```

- `matplotlib.pyplot` is the drawing tool — `plt` is your paintbrush.
- `numpy` is imported because plotting needs data, and numpy is the easiest way to create or manipulate arrays of numbers.

---

### Simple Line Plot

```python
x = np.linspace(0, 2*np.pi, 100)
y = np.sin(x)
```

- `np.linspace(0, 2*np.pi, 100)` creates **100 evenly spaced numbers** between 0 and 6.28 (2π). Think: "give me 100 steps along the x-axis."
- `np.sin(x)` computes the sine value at each of those 100 points.
- Result: two parallel arrays of 100 numbers each.

```python
plt.figure(figsize=(8, 4))
```

Creates a blank canvas 8 inches wide and 4 inches tall. Without this, matplotlib uses a default size.

```python
plt.plot(x, y, label='sin(x)')
```

Draws a line connecting all 100 `(x, y)` points. `label='sin(x)'` registers the name for the legend but doesn't display anything yet.

```python
plt.title("Basic Sine Wave")
plt.xlabel("x (radians)")
plt.ylabel("sin(x)")
plt.legend()
plt.show()
```

- `title`, `xlabel`, `ylabel` add text decorations.
- `legend()` draws the label box in the corner using the labels you registered.
- `show()` renders and displays the canvas. Without it, nothing appears.

---

### Multiple Lines on One Plot

```python
y1 = np.sin(x)
y2 = np.cos(x)

plt.plot(x, y1, label='sin(x)', color='blue', linestyle='-')
plt.plot(x, y2, label='cos(x)', color='red',  linestyle='--')
```

Call `plt.plot()` twice on the same figure — each call adds another line.

- `color` sets the line colour.
- `linestyle='-'` is solid; `'--'` is dashed.
- The legend shows two entries because both lines have labels.

---

### Subplots (2×2 Grid)

```python
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
```

Creates **one figure** with **four panels** in a 2-row × 2-column grid.

- `fig` is the whole canvas.
- `axes` is a 2D array: `axes[0,0]` = top-left, `axes[0,1]` = top-right, `axes[1,0]` = bottom-left, `axes[1,1]` = bottom-right.

```python
axes[0, 0].plot(x, linear, 'r-')
axes[0, 0].set_title('Linear')
axes[0, 0].set_xlabel('x')
axes[0, 0].set_ylabel('y')
```

- Call `.plot()` on a specific panel, not on `plt` globally.
- `'r-'` is shorthand for red solid line (colour + linestyle in one string).
- The four panels display `x`, `x²`, `x³`, and `eˣ` side by side for comparison.

```python
fig.tight_layout()
```

Automatically adjusts spacing so titles and labels don't overlap.

---

### Bar Chart

```python
categories = ['A', 'B', 'C', 'D']
values = [10, 25, 18, 30]

plt.bar(categories, values, color='skyblue', edgecolor='black')
```

- `plt.bar()` takes string categories on x-axis and their heights on y-axis.
- `edgecolor='black'` adds a black border around each bar.

---

### Histogram

```python
data = np.random.randn(1000)
plt.hist(data, bins=30, color='orange', edgecolor='black', alpha=0.7)
```

- `np.random.randn(1000)` generates 1000 numbers from a standard normal distribution (bell curve centred at 0).
- `plt.hist()` sorts them into 30 buckets and draws bars showing frequency.
- `alpha=0.7` makes bars 70% opaque (slightly transparent).

---

### Saving a Figure

```python
plt.savefig("my_histogram.png", dpi=300, bbox_inches='tight')
plt.show()
```

- `savefig` **must come before** `show()` — after `show()`, matplotlib clears the canvas.
- `dpi=300` = 300 dots per inch (high resolution, good for printing).
- `bbox_inches='tight'` trims empty whitespace from the edges of the saved image.

---

## File 2 — `0_tensorqs_tutorial.ipynb`

> **Why next?** Before managing datasets, you need to understand the atomic data format PyTorch uses for everything — the **tensor**.

---

### Setup

```python
import torch
import numpy as np
```

`torch` is the entire PyTorch library. `numpy` is imported because tensors and numpy arrays frequently need to be converted between each other.

---

### Creating Tensors

```python
data = [[1, 2], [3, 4]]
x_data = torch.tensor(data)
```

A Python list of lists becomes a 2×2 tensor:

```
tensor([[1, 2],
        [3, 4]])
```

```python
np_array = np.array(data)
x_np = torch.from_numpy(np_array)
```

`torch.from_numpy()` converts a NumPy array into a tensor. This does **not** copy the data — both `np_array` and `x_np` point at the same memory block. Change one, the other changes too.

```python
x_ones = torch.ones_like(x_data)
x_rand = torch.rand_like(x_data, dtype=torch.float)
```

- `ones_like` creates a tensor of all 1s with the **same shape** as `x_data`.
- `rand_like` does the same with random values; `dtype=torch.float` overrides the data type (since `x_data` was integers).

```python
shape = (2, 3)
rand_tensor  = torch.rand(shape)   # Random floats 0–1
ones_tensor  = torch.ones(shape)   # All 1.0s
zeros_tensor = torch.zeros(shape)  # All 0.0s
```

When you know the shape but not the values, these three are your go-to constructors. `(2, 3)` = 2 rows, 3 columns.

---

### Tensor Attributes

```python
tensor = torch.rand(3, 4)

print(tensor.shape)   # torch.Size([3, 4])
print(tensor.dtype)   # torch.float32
print(tensor.device)  # cpu
```

Every tensor carries three properties:

| Property | Meaning |
|---|---|
| `shape` | Dimensions of the grid |
| `dtype` | Number format (`float32` is default for neural networks) |
| `device` | Where it lives — `cpu` or `cuda:0` (GPU) |

Operations between tensors must match on device — you can't add a CPU tensor to a GPU tensor.

---

### Indexing and Slicing

```python
tensor = torch.ones(4, 4)   # 4×4 grid of 1.0s

print(tensor[0])             # First row  → tensor([1., 1., 1., 1.])
print(tensor[:, 0])          # First col  → tensor([1., 1., 1., 1.])
print(tensor[..., -1])       # Last col   → tensor([1., 1., 1., 1.])

tensor[:, 1] = 0             # Zero out entire second column
```

- `[:, 1]` means "every row, column index 1".
- `[..., -1]` means "all dimensions, then the last element" — a flexible way to grab the last column regardless of shape.

After the assignment:

```
tensor([[1., 0., 1., 1.],
        [1., 0., 1., 1.],
        [1., 0., 1., 1.],
        [1., 0., 1., 1.]])
```

---

### Joining Tensors

```python
t1 = torch.cat([tensor, tensor, tensor], dim=1)
```

`torch.cat` glues tensors along a dimension. `dim=1` = glue side by side (along columns). Three copies of a 4×4 tensor joined on `dim=1` gives a 4×12 tensor.

---

### Arithmetic Operations

```python
# Matrix multiplication — three equivalent ways
y1 = tensor @ tensor.T
y2 = tensor.matmul(tensor.T)
torch.matmul(tensor, tensor.T, out=y3)   # Writes result into y3

# Element-wise multiplication — three equivalent ways
z1 = tensor * tensor
z2 = tensor.mul(tensor)
torch.mul(tensor, tensor, out=z3)
```

- `@` / `matmul` = true matrix multiplication (rows × columns).
- `*` / `mul` = position-by-position multiplication.
- The `out=` versions avoid allocating a new tensor — useful for saving memory.

---

### Single-Element Tensor → Python Number

```python
agg      = tensor.sum()    # Sums all values → one-element tensor
agg_item = agg.item()      # Extracts as plain Python float

print(agg_item, type(agg_item))   # 12.0 <class 'float'>
```

`.item()` is how you pull a value out of a tensor when you need a plain Python number — for printing, comparisons, or passing to non-PyTorch functions.

---

### In-Place Operations

```python
tensor.add_(5)   # Adds 5 to every element, modifies tensor in-place
```

The trailing `_` is PyTorch's convention for in-place operations. No new tensor is created. They save memory but are **dangerous inside training loops** because they destroy the computation history that PyTorch's autograd needs for backpropagation.

---

### The NumPy Bridge

```python
t = torch.ones(5)
n = t.numpy()       # n and t share the same memory block
```

```python
t.add_(1)
print(t)   # tensor([2., 2., 2., 2., 2.])
print(n)   # [2. 2. 2. 2. 2.]  ← n changed even though we only touched t
```

Because they share memory, modifying `t` automatically reflects in `n`.

The reverse also works:

```python
n = np.ones(5)
t = torch.from_numpy(n)
np.add(n, 1, out=n)
print(t)   # tensor([2., 2., 2., 2., 2.], dtype=torch.float64)
```

This shared-memory design avoids expensive data copying when moving between PyTorch and NumPy workflows.

---

## File 3 — `1_dataLoad_tutorial.ipynb`

> **Why next?** You know how to handle individual tensors. Now you need to manage thousands of them — that's what Datasets and DataLoaders are for.

---

### Setup

```python
import torch
from torch.utils.data import Dataset
from torchvision import datasets
from torchvision.transforms import ToTensor
import matplotlib.pyplot as plt
```

- `torchvision` is a companion library to PyTorch specifically for image data.
- `Dataset` is the base class you subclass to build custom datasets.
- `ToTensor` is a transform that converts PIL images to float tensors.

---

### Loading FashionMNIST

```python
training_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=ToTensor()
)

test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=ToTensor()
)
```

| Parameter | Meaning |
|---|---|
| `root="data"` | Folder on disk where dataset files are stored |
| `train=True` | Load training split (60,000 images); `False` = test split (10,000) |
| `download=True` | Auto-download if files not found in `root` |
| `transform=ToTensor()` | Convert every PIL image to a float tensor with values in [0.0, 1.0], shaped as `[C, H, W]` |

---

### Visualising the Dataset

```python
labels_map = {
    0: "T-Shirt", 1: "Trouser", 2: "Pullover", 3: "Dress", 4: "Coat",
    5: "Sandal",  6: "Shirt",   7: "Sneaker",  8: "Bag",   9: "Ankle Boot",
}
```

FashionMNIST has 10 categories. This dictionary maps each integer label to a human-readable name.

```python
figure = plt.figure(figsize=(8, 8))
cols, rows = 3, 3

for i in range(1, cols * rows + 1):
    sample_idx = torch.randint(len(training_data), size=(1,)).item()
    img, label = training_data[sample_idx]
    figure.add_subplot(rows, cols, i)
    plt.title(labels_map[label])
    plt.axis("off")
    plt.imshow(img.squeeze(), cmap="gray")

plt.show()
```

- `torch.randint(...).item()` picks a random index between 0 and 59,999 and converts it from a tensor to a plain int for indexing.
- `training_data[sample_idx]` returns the image tensor and its label.
- `figure.add_subplot(rows, cols, i)` adds the i-th panel to the 3×3 grid.
- `img.squeeze()` removes the channel dimension: `[1,28,28]` → `[28,28]`, because `imshow` expects 2D for greyscale.
- `cmap="gray"` renders in greyscale.

---

### Building a Custom Dataset Class

```python
class CustomImageDataset(Dataset):
    def __init__(self, annotations_file, img_dir, transform=None, target_transform=None):
        self.img_labels       = pd.read_csv(annotations_file)
        self.img_dir          = img_dir
        self.transform        = transform
        self.target_transform = target_transform
```

`__init__` runs once when you create the dataset object. It reads a CSV file mapping image filenames to labels. The CSV format:

```
tshirt1.jpg, 0
sneaker22.jpg, 7
ankleboot999.jpg, 9
```

```python
    def __len__(self):
        return len(self.img_labels)
```

PyTorch calls this to know how many items exist. Used by `DataLoader` to know when one full pass (epoch) is complete.

```python
    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.img_labels.iloc[idx, 0])
        image    = read_image(img_path)
        label    = self.img_labels.iloc[idx, 1]
        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            label = self.target_transform(label)
        return image, label
```

- Called every time the DataLoader requests item number `idx`.
- `os.path.join` builds the full file path.
- `read_image` loads the image file directly as a PyTorch tensor.
- `.iloc[idx, 0]` is pandas for "row idx, column 0" (the filename); `.iloc[idx, 1]` = column 1 (the label).
- Transforms are applied if provided, then the `(image, label)` pair is returned.

---

### Transforms — ToTensor and Lambda

```python
from torchvision.transforms import ToTensor, Lambda

ds = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=ToTensor(),
    target_transform=Lambda(
        lambda y: torch.zeros(10, dtype=torch.float)
                       .scatter_(0, torch.tensor(y), value=1)
    )
)
```

The `target_transform` converts the integer label `y` into a **one-hot vector**.

**Example:** label `7` (Sneaker) becomes:

```
[0, 0, 0, 0, 0, 0, 0, 1, 0, 0]
```

How it works step by step:
1. `torch.zeros(10)` → `[0, 0, 0, 0, 0, 0, 0, 0, 0, 0]`
2. `.scatter_(0, torch.tensor(7), value=1)` → places `1` at index 7
3. Result: `[0, 0, 0, 0, 0, 0, 0, 1, 0, 0]`

---

### DataLoader

```python
from torch.utils.data import DataLoader

train_dataloader = DataLoader(training_data, batch_size=64, shuffle=True)
test_dataloader  = DataLoader(test_data,     batch_size=64, shuffle=True)
```

- `batch_size=64` — each iteration yields 64 samples.
- `shuffle=True` — reshuffles the entire dataset at the start of each epoch. Essential for training so the model doesn't memorise the order of examples.

```python
train_features, train_labels = next(iter(train_dataloader))

print(f"Feature batch shape: {train_features.size()}")   # [64, 1, 28, 28]
print(f"Labels batch shape:  {train_labels.size()}")     # [64]
```

Shape `[64, 1, 28, 28]` reads as: **64 images**, **1 colour channel** (greyscale), **28 pixels tall**, **28 pixels wide**. For RGB images this would be `[64, 3, 28, 28]`.

---

## File 4 — `Basic_Pytorch.ipynb`

> **Why here?** This is the comprehensive reference notebook that ties everything together and adds matrix operations, MNIST loading, and a complete end-to-end custom dataset example.

---

### Setup

```python
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import transforms
import matplotlib.pyplot as plt
```

All tools imported up front: PyTorch core, NumPy, dataset/loader utilities, torchvision for image datasets, and matplotlib for visualisation.

---

### Tensor Creation — New Detail

```python
random_tensor = torch.randn((2, 2))
```

`torch.randn` (note the **n**) draws from a **standard normal distribution** — values centred at 0, mostly between -3 and +3. This differs from `torch.rand` which draws uniformly between 0 and 1. `randn` is what you'd use to randomly initialise neural network weights.

---

### Matrix Operations

```python
A = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32)
B = torch.tensor([[5, 6], [7, 8]], dtype=torch.float32)
C = torch.matmul(A, B)
```

Result:

```
C = [[1×5 + 2×7,  1×6 + 2×8 ],   =   [[19, 22],
     [3×5 + 4×7,  3×6 + 4×8 ]]         [43, 50]]
```

Matrix multiplication is the core operation inside every neural network layer. When your model transforms inputs, it's doing exactly this.

```python
A_reshaped = A.view(4)
# tensor([1., 2., 3., 4.])
```

`.view()` reshapes a tensor without copying data. A 2×2 matrix viewed as shape `(4,)` becomes a flat list. Used constantly — for example flattening an image from `[1, 28, 28]` to a 784-element vector before feeding it into a linear layer.

---

### Loading MNIST

```python
train_dataset = torchvision.datasets.MNIST(
    root='mnist_data',
    train=True,
    transform=transforms.ToTensor(),
    download=True
)
```

MNIST is the classic handwritten digits dataset — 60,000 training images of digits 0–9. Same pattern as FashionMNIST: `root` is the storage folder, `train=True` picks the training split, `ToTensor()` converts images to tensors.

```python
train_loader = DataLoader(dataset=train_dataset, batch_size=64, shuffle=True)

for batch_idx, (data, targets) in enumerate(train_loader):
    print("Data shape [N, C, H, W]:", data.shape)   # [64, 1, 28, 28]
    print("Target shape:", targets.shape)             # [64]
    break
```

`enumerate` gives both the batch index and batch contents simultaneously. `[N, C, H, W]` = **N**umber of images, **C**hannels, **H**eight, **W**idth — the standard shape convention for image batches in PyTorch.

---

### Displaying a Single Sample

```python
sample_image, sample_label = train_dataset[0]
print("Sample image shape:", sample_image.shape)   # torch.Size([1, 28, 28])

plt.imshow(sample_image.squeeze(0).numpy(), cmap='gray')
plt.title(f"Label: {sample_label}")
plt.show()
```

- `squeeze(0)` removes the first dimension: `[1, 28, 28]` → `[28, 28]`.
- `.numpy()` converts to NumPy array because matplotlib's `imshow` doesn't directly accept PyTorch tensors.

---

### Custom Dataset with In-Memory Data

```python
class MyCustomDataset(Dataset):
    def __init__(self, data, targets, transform=None):
        self.data    = data
        self.targets = targets
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        label  = self.targets[idx]
        if self.transform:
            sample = self.transform(sample)
        return sample, label
```

A minimal custom dataset that takes data already in memory. This pattern works when your entire dataset fits in RAM.

```python
my_data    = np.random.rand(100, 28, 28)          # 100 fake 28×28 images
my_targets = np.random.randint(0, 10, size=(100,)) # 100 random labels 0–9

custom_dataset = MyCustomDataset(my_data, my_targets, transform=transform)
custom_loader  = DataLoader(custom_dataset, batch_size=8, shuffle=True)

for batch_idx, (samples, labels) in enumerate(custom_loader):
    print("Samples shape:", samples.shape)   # [8, 1, 28, 28]
    print("Labels:", labels)
    break
```

100 samples ÷ 8 per batch = 12 full batches of 8 + 1 partial batch of 4.

---

### Downloading Data from the Web

```python
import requests, os, pandas as pd

url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"

if not os.path.exists("iris.csv"):
    response = requests.get(url)
    with open("iris.csv", "wb") as f:
        f.write(response.content)

df = pd.read_csv("iris.csv")
print(df.head())
```

- `os.path.exists` checks first so you don't re-download every run.
- `"wb"` opens the file in **write binary** mode.
- `response.content` is the raw bytes of the file.
- `df.head()` shows the first 5 rows:

```
   sepal_length  sepal_width  petal_length  petal_width species
0           5.1          3.5           1.4          0.2  setosa
1           4.9          3.0           1.4          0.2  setosa
```

---

## File 5 — `Tutorial_Create_Custom_Dataset.ipynb`

> **Why last?** This file brings every concept together with a real dataset — Iris flowers — and introduces the final missing piece: train/test splitting.

---

### Setup

```python
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.datasets import load_iris
import numpy as np
```

- `random_split` is new — PyTorch's built-in utility for dividing a dataset into parts.
- `sklearn.datasets.load_iris` gives you the classic Iris flower dataset without any manual downloading.

---

### Step 1 — Load the Data

```python
iris = load_iris()
data, labels = iris.data, iris.target
```

- `iris.data` — a 150×4 NumPy array. 150 flower samples, each with 4 measurements: sepal length, sepal width, petal length, petal width.
- `iris.target` — a 1D array of 150 integers: `0` = Setosa, `1` = Versicolor, `2` = Virginica.

---

### Step 2 — Define a Custom Dataset Class

```python
class CustomDataset(Dataset):
    def __init__(self, data, labels):
        self.data   = torch.tensor(data,   dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)
```

- `torch.float32` for input features — the model does floating-point arithmetic.
- `torch.long` (64-bit integer) for labels — PyTorch's loss functions expect integer class labels.

```python
    def __len__(self):
        return len(self.labels)   # 150

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]
```

`__getitem__` returns a single flower's measurements as a `[4]` tensor and its label as a scalar tensor.

**Example:** flower at index 0 returns:
```python
(tensor([5.1, 3.5, 1.4, 0.2]), tensor(0))
```

---

### Step 3 — Instantiate and Split

```python
full_dataset = CustomDataset(data, labels)

train_size = int(0.8 * len(full_dataset))    # 0.8 × 150 = 120
test_size  = len(full_dataset) - train_size   # 150 − 120 = 30

train_dataset, test_dataset = random_split(full_dataset, [train_size, test_size])
```

`random_split` randomly divides the 150 samples into 120 for training and 30 for testing — the standard 80/20 split.

> **Why split?** You never train and evaluate on the same data. The test set must be unseen during training for an honest performance measurement.

---

### Step 4 — Create DataLoaders

```python
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader  = DataLoader(test_dataset,  batch_size=16, shuffle=False)
```

- Training loader shuffles — random order helps training.
- Test loader does not shuffle — reproducibility matters for evaluation.

---

### Step 5 — Iterate

```python
for batch_idx, (data, labels) in enumerate(train_loader):
    print(f"Batch {batch_idx}: Data shape: {data.shape}, Labels: {labels}")
```

Output:

```
Batch 0: Data shape: torch.Size([16, 4]), Labels: tensor([1, 1, 1, 2, 0, 1, ...])
Batch 1: Data shape: torch.Size([16, 4]), Labels: tensor([1, 2, 2, 1, 2, 0, ...])
...
Batch 7: Data shape: torch.Size([8, 4]),  Labels: tensor([1, 0, 2, 0, 2, 2, 0, 0])
```

120 training samples ÷ 16 per batch = 7 full batches of 16 + 1 partial batch of 8.  
Shape `[16, 4]` = 16 flowers, each with 4 feature values.

---

## Summary

### File Overview

| File | Topic | Key Concept |
|---|---|---|
| `basic_matplotlib.ipynb` | Visualising data | `plt.plot`, `plt.hist`, `plt.subplots`, `plt.savefig` |
| `0_tensorqs_tutorial.ipynb` | PyTorch's core data format | Tensor creation, slicing, arithmetic, NumPy bridge |
| `1_dataLoad_tutorial.ipynb` | Loading real image datasets | `Dataset`, `DataLoader`, `ToTensor`, `Lambda` one-hot |
| `Basic_Pytorch.ipynb` | Comprehensive PyTorch reference | MNIST, matrix ops, `.view()`, custom in-memory dataset |
| `Tutorial_Create_Custom_Dataset.ipynb` | End-to-end real dataset workflow | Iris, `random_split`, 80/20 train/test split |

---

### Key Concepts at a Glance

| Concept | What it is | When you use it |
|---|---|---|
| **Tensor** | Multi-dimensional grid of numbers | Everything in PyTorch |
| **`torch.tensor()`** | Create tensor from Python data | Starting point |
| **`torch.from_numpy()`** | Share memory with a NumPy array | Interop with NumPy |
| **`.view()`** | Reshape without copying | Flatten before linear layers |
| **`Dataset`** | Organises your data with `__len__` and `__getitem__` | Any custom data |
| **`DataLoader`** | Serves data in shuffled mini-batches | Training loops |
| **`ToTensor()`** | PIL image → float tensor [0,1] | Image datasets |
| **Lambda transform** | Any custom preprocessing as a function | Label encoding |
| **`random_split`** | Randomly splits dataset into parts | Train/test split |

---

### The Learning Arc

You start by learning to **see** (matplotlib — visualise any data). Then you learn the **language** (tensors — how PyTorch stores everything as grids of numbers). Then you learn how to **organise data** (Dataset and DataLoader — wrap thousands of samples and serve them in shuffled batches). The comprehensive notebook **reinforces it all** with MNIST. Finally, the custom dataset tutorial shows the **complete real-world pipeline** — loading raw data, wrapping it in a class, splitting into train/test sets, and iterating with a DataLoader — the exact workflow you'll repeat for every project after Chapter 0.
