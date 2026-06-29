# `Loss_MSEviz.py` — Line-by-Line Beginner Explanation

## What is this file about?

This script extends `MSEViz_Theta0.py` from 1 parameter to **2 parameters** (both θ₀ intercept AND θ₁ slope). The result is a **3D bowl-shaped surface** and its **top-down contour map** — showing the full MSE loss landscape for linear regression.

**Real-life analogy:** The previous file (MSEViz_Theta0) was like standing at the edge of a valley and looking left-right along one dimension. This file is like flying above the entire mountain range and seeing the full terrain — all combinations of slope and intercept, with the valley (minimum loss) clearly visible from above.

---

## 📦 Lines 1–3 — Imports

```python
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
```

`import numpy as np` — Maths and array operations.

`import matplotlib.pyplot as plt` — Plotting.

`from mpl_toolkits.mplot3d import Axes3D` — **Used here** (unlike the previous file) — needed for the `projection='3d'` 3D surface plot.

---

## 📊 Lines 5–7 — Sample Data

```python
x = np.array([1, 2, 3, 4, 5, 9])
y = np.array([2, 3, 5, 7, 11, 22])
```

The same 6 data points as `MSEViz_Theta0.py`. The goal is to find the best-fit line through these points by minimising MSE over **both** θ₀ and θ₁.

---

## 📐 Lines 10–11 — MSE Loss Function (2 Parameters)

```python
def mse_loss(theta1, theta0, x, y):
    return np.mean((y[:, np.newaxis, np.newaxis] - (theta1 * x[:, np.newaxis, np.newaxis] + theta0)) ** 2, axis=0)
```

`def mse_loss(theta1, theta0, x, y):` — Now takes **both** θ₀ (intercept) and θ₁ (slope) as inputs. Note: parameters are in order `(theta1, theta0)` — the slope is listed first.

**The key difference from the 1-parameter version:** We now have a 2D grid of (θ₀, θ₁) combinations instead of a 1D list of θ₁ values.

`y[:, np.newaxis, np.newaxis]` — Reshapes `y` from shape `(6,)` to shape `(6, 1, 1)`. Two newaxis calls because the parameter grid is 2D (100×100). This lets NumPy broadcast over both parameter dimensions simultaneously.

`x[:, np.newaxis, np.newaxis]` — Same reshape for `x`: `(6,)` → `(6, 1, 1)`.

`theta1 * x[:, np.newaxis, np.newaxis] + theta0` — The predicted value for every combination of (θ₀, θ₁) and every x. Result shape: `(6, 100, 100)` — 6 data points, 100 θ₁ values, 100 θ₀ values.

`y[:, np.newaxis, np.newaxis] - (...)` — Error for every combination. Shape: `(6, 100, 100)`.

`** 2` — Squares all errors.

`np.mean(..., axis=0)` — Averages over the 6 data points. Result shape: `(100, 100)` — one MSE value for each (θ₀, θ₁) pair on the grid.

**Why does `np.newaxis` need to appear twice?** Because the parameter grid is 2D. We need x and y to broadcast against a (100, 100) grid, so they need shape `(6, 1, 1)` — one data dimension and two parameter dimensions.

---

## 🔢 Lines 14–18 — Creating the 2D Parameter Grid

```python
theta0_values = np.linspace(-1, 3, 100)
theta1_values = np.linspace(-1, 3, 100)
M, B = np.meshgrid(theta1_values, theta0_values)
Z = mse_loss(M, B, x, y)
```

`theta0_values = np.linspace(-1, 3, 100)` — 100 intercept values from -1 to 3.

`theta1_values = np.linspace(-1, 3, 100)` — 100 slope values from -1 to 3.

`M, B = np.meshgrid(theta1_values, theta0_values)` — Creates a **100×100 grid** of all combinations:
- `M` = 100×100 array of θ₁ values (slope)
- `B` = 100×100 array of θ₀ values (intercept)
- Every cell (i,j) represents one specific (slope, intercept) pair.

**Analogy:** Like a city grid where the x-streets are slope values and y-streets are intercept values. Every intersection is a point to evaluate.

`Z = mse_loss(M, B, x, y)` — Computes MSE for all 10,000 (θ₀, θ₁) combinations at once. `Z` is a 100×100 array — the "altitude" (loss) at every point on the grid.

---

## 🖼️ Lines 21–32 — Subplot 1: Data and Initial Guess

```python
plt.figure(figsize=(14, 6))

plt.subplot(1, 2, 1)
plt.scatter(x, y, color='red', label='Data points')
initial_theta0, initial_theta1 = 1, 1
plt.plot(x, initial_theta1 * x + initial_theta0,
         label=f'Initial guess: y={initial_theta1}x+{initial_theta0}', color='blue')
plt.title('Data Points and Initial Prediction Line')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
```

Same as `MSEViz_Theta0.py` but here `initial_theta0 = 1` (not 0) because we're now also varying the intercept.

`plt.subplot(1, 2, 1)` — Left subplot of a 1×2 grid.

The scatter plot shows the 6 data points in red. The blue line shows the initial guess: y = 1×x + 1 (slope=1, intercept=1 — not yet the best line).

---

## 🏔️ Lines 34–40 — Subplot 2: 3D Loss Surface

```python
fig = plt.figure(figsize=(14, 6))
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(M, B, Z, cmap='viridis', alpha=0.8)
ax.set_title('MSE Loss Function Surface')
ax.set_xlabel('Slope (initial_theta1)')
ax.set_ylabel('Intercept (initial_theta0)')
ax.set_zlabel('MSE Loss')

plt.show()
```

`fig.add_subplot(111, projection='3d')` — Creates a **3D axes object**. `projection='3d'` is the key argument that switches from a normal 2D plot to a 3D one.

`ax.plot_surface(M, B, Z, cmap='viridis', alpha=0.8)` — Draws the **3D surface**:
- `M` = θ₁ values (x-axis of the 3D plot)
- `B` = θ₀ values (y-axis of the 3D plot)
- `Z` = MSE loss values (z-axis = height)
- `cmap='viridis'` — Colour scheme: purple=low loss, yellow=high loss
- `alpha=0.8` — Slightly transparent so you can see through it

**What does the surface look like?** A smooth bowl — high loss at the edges (bad parameters), lowest point at the true θ₀ ≈ 0 and θ₁ ≈ 2.3. Gradient descent rolls the marble to the bottom of this bowl.

`ax.set_zlabel('MSE Loss')` — Labels the vertical (height) axis.

---

## 📝 Lines 45–79 — Explanation Comments in Code

The rest of the file (lines 46–79) is a **detailed comment block** explaining WHY `np.newaxis` is needed. Let's go through the key points:

```python
# 1. Original Data Points:
#    - x is a 1D array of shape (5,).    [actually (6,) in the code]
#    - y is a 1D array of shape (5,).

# 2. Grid of Parameters:
#    - M is a 2D array of shape (100, 100) representing different slope values.
#    - B is a 2D array of shape (100, 100) representing different intercept values.

# 3. Broadcasting for Computation:
#    - x[:, np.newaxis, np.newaxis] reshapes x to (6, 1, 1)
#    - This allows x to broadcast with (100, 100).
```

**Step-by-step breakdown of the broadcasting:**

1. `x` starts as shape `(6,)` — 6 data points.
2. `x[:, np.newaxis, np.newaxis]` → shape `(6, 1, 1)` — ready to broadcast.
3. `M` has shape `(100, 100)` — the grid of slope values.
4. `theta1 * x[:, np.newaxis, np.newaxis]` → shape `(6, 100, 100)` — for each of 6 data points, 100×100 slope predictions.
5. `+ theta0` (shape `(100, 100)`) → still `(6, 100, 100)`.
6. `y[:, np.newaxis, np.newaxis] - (...)` → `(6, 100, 100)` — errors.
7. `np.mean(..., axis=0)` → `(100, 100)` — average over 6 data points.

**Analogy for broadcasting:** Imagine you have 6 workers (data points) and a 100×100 spreadsheet of tasks (parameter combinations). Instead of writing separate loops, broadcasting lets all 6 workers do all 10,000 tasks simultaneously by automatically "expanding" the smaller shape to match the larger one.

---

## 🎯 Summary — Key Differences vs MSEViz_Theta0.py

| Feature | MSEViz_Theta0.py | Loss_MSEviz.py |
|---------|-----------------|----------------|
| Parameters | θ₁ only (θ₀ fixed at 0) | Both θ₀ and θ₁ |
| Loss landscape | 1D curve (U-shape) | 2D surface (bowl shape) |
| `np.newaxis` uses | 1 (one parameter grid dimension) | 2 (two parameter grid dimensions) |
| Grid size | 300 points | 100×100 = 10,000 points |
| Plot type | 2D line plot | 3D surface |

**Key insight:** For linear regression with 2 parameters, the MSE loss landscape is always a **convex bowl** — it has exactly ONE minimum. This guarantees gradient descent will always find the global minimum (best solution), no matter where it starts. This is NOT true for neural networks with many layers — their loss landscape has many local minima.
