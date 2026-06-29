# `Log_reg_loss_viz_v2.py` — Line-by-Line Beginner Explanation

## What is this file about?

This script compares two loss functions — **BCE (Binary Cross-Entropy)** and **MSE (Mean Squared Error)** — when used for **logistic regression classification** on a challenging XOR dataset. It shows why BCE is the better choice for classification problems by visualising the 3D loss landscape and contour maps of both.

**Real-life analogy:** Imagine two GPS navigation apps trying to find the lowest point in a mountain range. BCE (the right tool) gives you a smooth, clear path to the valley. MSE (the wrong tool for classification) gives you a bumpy, confusing landscape with multiple false valleys that can trap you. This script draws both landscapes so you can see why it matters which loss function you choose.

---

## 📦 Lines 1–2 — Imports

```python
import numpy as np
import matplotlib.pyplot as plt
```

`import numpy as np` — For maths, arrays, and random number generation.

`import matplotlib.pyplot as plt` — For 3D and 2D plotting.

*(Note: No `from mpl_toolkits.mplot3d import Axes3D` — in newer versions of matplotlib, 3D is available via `projection='3d'` without the explicit import.)*

---

## 🌱 Lines 4–8 — Creating the Dataset

```python
np.random.seed(1)

N = 100

X = np.random.randn(N, 2)

y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(float)
```

`np.random.seed(1)` — Sets the random seed so results are always the same when re-run. The number 1 is arbitrary.

`N = 100` — 100 data points.

`X = np.random.randn(N, 2)` — Creates a **100×2 matrix** of random numbers from a standard normal distribution (bell curve). Each row is one data point with 2 features (x₁, x₂).

`(X[:, 0] > 0)` — A boolean array: True if the first feature of each point is positive, False if negative.

`(X[:, 1] > 0)` — Same for the second feature.

`^ (XOR operator)` — **Exclusive OR**: True when EXACTLY ONE of the two conditions is True, False when both are True or both are False.

| x₁ > 0 | x₂ > 0 | XOR label |
|--------|--------|-----------|
| False  | False  | 0 (same) |
| False  | True   | 1 (different) |
| True   | False  | 1 (different) |
| True   | True   | 0 (same) |

`.astype(float)` — Converts the True/False boolean array to 1.0/0.0 floats.

**Why XOR?** XOR is a **non-linearly separable** problem — no single straight line can separate class 0 from class 1. This makes it a challenging case for logistic regression and creates an interesting (bumpy) MSE loss landscape.

---

## 🔀 Lines 14–16 — Adding Label Noise

```python
flip = np.random.rand(N) < 0.15
y[flip] = 1 - y[flip]
```

`np.random.rand(N) < 0.15` — Creates a boolean array where each element is True with 15% probability. Randomly selects ~15 of the 100 points.

`y[flip] = 1 - y[flip]` — **Flips the labels** of those selected points: 0 becomes 1, 1 becomes 0. This simulates real-world **label noise** — mislabelled data. **Analogy:** Like a doctor's assistant mislabelling 15% of medical test results.

**Why add noise?** It makes the loss landscape more realistic and "bumpy" — especially visible in the MSE landscape later.

---

## ➕ Line 18 — Adding Bias Term

```python
X = np.hstack([X, np.ones((N, 1))])
```

`np.ones((N, 1))` — Creates a **100×1 column of all 1s**.

`np.hstack([X, ...])` — Horizontally stacks the data matrix with the column of 1s. Result: X goes from **100×2** to **100×3**.

**Why add a column of ones?** This is the standard trick to include the **bias (intercept)** in the weight vector. Instead of separately computing `w1*x1 + w2*x2 + bias`, we compute `w1*x1 + w2*x2 + w3*1` where w3 is the bias. This simplifies the maths — the bias becomes just another weight.

---

## σ Lines 20–21 — Sigmoid Function

```python
def sigmoid(z):
    return 1 / (1 + np.exp(-z))
```

`def sigmoid(z):` — Defines the **sigmoid (logistic) function**: converts any number to a value between 0 and 1.

`np.exp(-z)` — e^(-z). `np.exp` = exponential function (e ≈ 2.718...).

`1 / (1 + np.exp(-z))` — The sigmoid formula. Properties:
- z very negative (e.g., -10) → sigmoid ≈ 0
- z = 0 → sigmoid = 0.5
- z very positive (e.g., +10) → sigmoid ≈ 1

**Real-life analogy:** Like a probability converter — takes any raw score and squashes it into a 0-to-1 range, interpreted as "probability of being class 1." A score of +∞ means 100% confident it's class 1; -∞ means 0%.

---

## 📉 Lines 23–27 — BCE Loss Function

```python
def bce_loss(w, X, y):
    z = X @ w
    p = sigmoid(z)
    eps = 1e-8
    return -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
```

`z = X @ w` — **Matrix multiplication**: for each data point, compute the weighted sum of features. `w` is a 3-element weight vector (w₁, w₂, bias). Result `z` has shape `(100,)` — one score per data point.

`p = sigmoid(z)` — Converts scores to **probabilities** between 0 and 1.

`eps = 1e-8` — A tiny number (0.00000001). Added to prevent `log(0)` which is negative infinity and would crash the computation. **Analogy:** Like adding a tiny insurance buffer — never let the probability be exactly 0 or 1.

`y * np.log(p + eps)` — For class 1 points (y=1): measures how confidently we predicted class 1. If p=0.99, log(0.99)≈-0.01 (small penalty). If p=0.01, log(0.01)≈-4.6 (large penalty).

`(1 - y) * np.log(1 - p + eps)` — For class 0 points (y=0): measures how confidently we predicted class 0.

`-np.mean(...)` — Negated (because log of a probability is negative, and we want a positive loss to minimise). Mean over all 100 points.

**BCE formula:** L = -[y·log(p) + (1-y)·log(1-p)]

**Why BCE for classification?** It directly penalises wrong probability predictions and has a smooth, convex landscape (for linear models) that's easy for gradient descent to navigate.

---

## 📈 Lines 29–32 — MSE Loss Function (for comparison)

```python
def mse_loss(w, X, y):
    z = X @ w
    p = sigmoid(z)
    return np.mean((p - y) ** 2)
```

`z = X @ w` — Same weighted sum as BCE.

`p = sigmoid(z)` — Same probability conversion.

`np.mean((p - y) ** 2)` — **Mean Squared Error**: average of squared differences between predicted probability and true label.

**Why is MSE bad for classification?** The sigmoid function makes the MSE landscape **non-convex** — it has multiple local minima (false valleys). Gradient descent can get stuck in a suboptimal valley and never find the global minimum. **Analogy:** Navigating a maze vs. an open bowl — BCE is the open bowl (always leads down), MSE for classification is the maze (dead ends).

---

## 🔢 Lines 34–47 — Building the Loss Grids

```python
w1_vals = np.linspace(-6, 6, 120)
w2_vals = np.linspace(-6, 6, 120)
bias = 0.0

W1, W2 = np.meshgrid(w1_vals, w2_vals)

Loss_bce = np.zeros_like(W1)
Loss_mse = np.zeros_like(W1)

for i in range(W1.shape[0]):
    for j in range(W1.shape[1]):
        w = np.array([W1[i, j], W2[i, j], bias])
        Loss_bce[i, j] = bce_loss(w, X, y)
        Loss_mse[i, j] = mse_loss(w, X, y)
```

`w1_vals = np.linspace(-6, 6, 120)` — 120 values for weight w₁ from -6 to +6.

`w2_vals = np.linspace(-6, 6, 120)` — Same for w₂.

`bias = 0.0` — The third weight (bias) is fixed at 0 to keep the visualisation 2D.

`W1, W2 = np.meshgrid(...)` — Creates a **120×120 grid** of all (w₁, w₂) combinations. Same meshgrid technique as Loss_MSEviz.py.

`Loss_bce = np.zeros_like(W1)` — A 120×120 array to store BCE loss values.

`for i in range(...): for j in range(...):` — Loops over all 14,400 grid points. For each:

`w = np.array([W1[i, j], W2[i, j], bias])` — Creates a 3-element weight vector with fixed bias=0.

`Loss_bce[i, j] = bce_loss(w, X, y)` — Computes BCE loss at this point.

`Loss_mse[i, j] = mse_loss(w, X, y)` — Computes MSE loss at this point.

**Result:** Two 120×120 "terrain maps" — one for each loss function.

---

## 🏔️ Lines 49–62 — 3D Surface Plots

```python
fig1 = plt.figure(figsize=(7, 5))
ax1 = fig1.add_subplot(111, projection='3d')
ax1.plot_surface(W1, W2, Loss_bce, cmap='viridis')
ax1.set_title("BCE Loss Landscape")
ax1.set_xlabel("w1")
ax1.set_ylabel("w2")

fig2 = plt.figure(figsize=(7, 5))
ax2 = fig2.add_subplot(111, projection='3d')
ax2.plot_surface(W1, W2, Loss_mse, cmap='plasma')
ax2.set_title("MSE Loss Landscape (Non-linear + Noisy Data)")
ax2.set_xlabel("w1")
ax2.set_ylabel("w2")
```

`fig1.add_subplot(111, projection='3d')` — 3D plot for BCE landscape.

`ax1.plot_surface(W1, W2, Loss_bce, cmap='viridis')` — Draws the **BCE 3D surface**. Uses green-blue colour map.

`fig2.add_subplot(111, projection='3d')` — Separate figure for MSE landscape.

`ax2.plot_surface(W1, W2, Loss_mse, cmap='plasma')` — Draws the **MSE 3D surface**. Uses red-orange-yellow colour map.

**What you see:**
- BCE surface: A relatively smooth bowl shape — easier for gradient descent.
- MSE surface: Rippled, bumpy surface — multiple ridges and valleys due to XOR non-linearity + noise.

---

## 🗺️ Lines 64–78 — Contour Plots (Top-Down View)

```python
fig3, axes = plt.subplots(1, 2, figsize=(12, 5))

c1 = axes[0].contourf(W1, W2, Loss_bce, levels=50, cmap='viridis')
fig3.colorbar(c1, ax=axes[0])
axes[0].set_title("BCE Loss (Smooth Basin)")

c2 = axes[1].contourf(W1, W2, Loss_mse, levels=50, cmap='plasma')
fig3.colorbar(c2, ax=axes[1])
axes[1].set_title("MSE Loss (Ripples / Multiple Basins)")

for ax in axes:
    ax.set_xlabel("w1")
    ax.set_ylabel("w2")

plt.tight_layout()
plt.show()
```

`plt.subplots(1, 2, figsize=(12, 5))` — Two side-by-side contour maps.

`axes[0].contourf(W1, W2, Loss_bce, levels=50, cmap='viridis')` — **Filled contour plot** for BCE. `contourf` (with 'f' = filled) colours each region. 50 levels = fine resolution.

`fig3.colorbar(c1, ax=axes[0])` — Adds a **colour bar** (legend showing which colour = which loss value) to the BCE map.

`axes[1].contourf(W1, W2, Loss_mse, levels=50, cmap='plasma')` — Same for MSE map.

`for ax in axes: ax.set_xlabel("w1")` — Sets axis labels on both subplots in one loop.

**What the contour maps show:**
- **BCE ("Smooth Basin"):** Concentric oval rings converging to one clear minimum — like a satellite view of a round valley. Gradient descent reliably finds the bottom.
- **MSE ("Ripples / Multiple Basins"):** Multiple rings, saddle points, and irregular shapes — like a lumpy terrain with several valleys. Gradient descent may find the wrong valley.

---

## 🎯 Summary — Key Concepts in This Script

| Concept | Code | Meaning |
|---------|------|---------|
| XOR dataset | `(X[:,0]>0) ^ (X[:,1]>0)` | Non-linearly separable labels |
| 15% label noise | `y[flip] = 1 - y[flip]` | Simulates real-world mislabelling |
| Bias trick | `np.hstack([X, np.ones((N,1))])` | Include intercept as a weight |
| Sigmoid | `1 / (1 + np.exp(-z))` | Convert score to probability |
| BCE loss | `−mean(y·log(p) + (1−y)·log(1−p))` | Correct loss for classification |
| MSE loss | `mean((p−y)²)` | Wrong loss for classification |
| contourf | `axes.contourf(W1, W2, Loss, levels=50)` | Filled top-down loss map |

**The main lesson:** For classification problems, **always use BCE (Cross-Entropy) loss, not MSE**. BCE produces a smooth, convex landscape that gradient descent can navigate easily. MSE applied to classification creates bumpy, multi-basin landscapes that confuse gradient descent and lead to worse models.
