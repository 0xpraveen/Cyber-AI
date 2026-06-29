# `MSEViz_Theta0.py` — Line-by-Line Beginner Explanation

## What is this file about?

This script visualises the **MSE (Mean Squared Error) loss** as a function of **one parameter only** — the slope (θ₁). It keeps the intercept (θ₀) fixed at 0 and shows how the loss changes as the slope varies. The result is a simple **2D U-shaped curve** (called a parabola).

**Real-life analogy:** Imagine tuning a single dial on a radio to find the clearest signal. Too far left = static. Too far right = static. Somewhere in the middle is the sweet spot. This script draws that "signal quality" curve for the slope parameter.

---

## 📦 Lines 1–3 — Imports

```python
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
```

`import numpy as np` — NumPy for maths and array operations.

`import matplotlib.pyplot as plt` — For drawing graphs.

`from mpl_toolkits.mplot3d import Axes3D` — Imports 3D plotting tools. Not actually used in this file (the script only makes 2D plots), but imported as a leftover from a template. No harm done.

---

## 📊 Lines 5–7 — Sample Data

```python
x = np.array([1, 2, 3, 4, 5, 9])
y = np.array([2, 3, 5, 7, 11, 22])
```

`x = np.array([1, 2, 3, 4, 5, 9])` — Six data points for the input variable. A NumPy array lets us do maths on all 6 values at once.

`y = np.array([2, 3, 5, 7, 11, 22])` — The corresponding target values. This data roughly follows y ≈ 2x (if you eyeball it: x=1→y=2, x=2→y≈3, x=5→y=11, x=9→y=22).

**Analogy:** Like a table of 6 observations — e.g., hours studied (x) and exam scores (y). We want to find the best-fit line.

---

## 🔒 Line 9 — Fixing θ₀

```python
theta0 = 0
```

`theta0 = 0` — The intercept is **fixed at zero** for this script. So the line is forced to pass through the origin (y = θ₁ × x, no intercept). This simplifies from 2 parameters to 1, making the loss landscape a simple 2D curve instead of a 3D bowl.

---

## 📐 Lines 11–13 — MSE Loss Function

```python
def mse_loss(theta1, x, y):
    return np.mean((y[:, np.newaxis] - (theta1 * x[:, np.newaxis])) ** 2, axis=0)
```

`def mse_loss(theta1, x, y):` — Defines the MSE loss function. Takes the slope value(s) `theta1`, the x data, and the y data.

`y[:, np.newaxis]` — **Reshapes** `y` from shape `(6,)` to `(6, 1)`. The `np.newaxis` adds a new dimension. This is essential for broadcasting — allowing us to compute the loss for **many different θ₁ values at once**.

`x[:, np.newaxis]` — Same reshape for `x`: from `(6,)` to `(6, 1)`.

`theta1 * x[:, np.newaxis]` — For each of the 300 θ₁ values (from the grid), multiplies by each of the 6 x values. Result shape: `(6, 300)` — predicted y for each (x, θ₁) combination.

`y[:, np.newaxis] - (theta1 * x[:, np.newaxis])` — Error (actual - predicted) for every combination. Shape: `(6, 300)`.

`** 2` — Squares all errors.

`np.mean(..., axis=0)` — Averages over the 6 data points (axis=0 = average over rows). Result: shape `(300,)` — one MSE value per θ₁.

**Why use `np.newaxis` here?** Without it, `y - theta1 * x` would try to match shapes `(6,)` and `(300,)` directly, which would fail. The newaxis trick reshapes so broadcasting can compute all 300 loss values simultaneously without a loop.

---

## 🔢 Lines 17–20 — Creating the Parameter Grid

```python
theta1_values = np.linspace(-10, 15, 300)
M = np.array(theta1_values)
Z = mse_loss(M, x, y)
```

`np.linspace(-10, 15, 300)` — Creates **300 evenly-spaced θ₁ values** between -10 and 15. This is our "range of guesses" for the slope. We'll compute the MSE loss for each one.

`M = np.array(theta1_values)` — Converts to a NumPy array (it already is, so this is redundant but harmless).

`Z = mse_loss(M, x, y)` — Computes the MSE for all 300 slope values at once. `Z` is a 1D array of 300 loss values.

---

## 🖼️ Lines 22–33 — Plotting Data and Initial Guess

```python
plt.figure(figsize=(14, 6))

plt.subplot(1, 2, 1)
plt.scatter(x, y, color='red', label='Data points')
initial_theta0, initial_theta1 = 0, 1
plt.plot(x, initial_theta1 * x + initial_theta0,
         label=f'Initial guess: y={initial_theta1}x+{initial_theta0}', color='blue')
plt.title('Data Points and Initial Prediction Line')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
```

`plt.figure(figsize=(14, 6))` — Creates a wide canvas (14×6 inches) for two side-by-side plots.

`plt.subplot(1, 2, 1)` — The first of two subplots (1 row, 2 columns, position 1 = left).

`plt.scatter(x, y, color='red', label='Data points')` — Draws the 6 data points as **red dots**.

`initial_theta0, initial_theta1 = 0, 1` — Sets an initial guess: intercept=0, slope=1. This is just for illustration — not the result of any training.

`plt.plot(x, initial_theta1 * x + initial_theta0, ...)` — Draws the initial guess line (y = 1×x + 0 = x). A straight line through the data for comparison.

**Why show the initial guess?** To give a visual starting point — before gradient descent finds the best slope.

---

## 🏔️ Lines 35–43 — Plotting the Loss Curve

```python
fig = plt.figure(figsize=(14, 6))
ax = fig.add_subplot(111)
ax.plot(M, Z)
ax.set_title('MSE Loss Function Surface')
ax.set_xlabel('Slope (initial_theta1)')
ax.set_ylabel('MSE Loss')

plt.show()
```

`fig = plt.figure(figsize=(14, 6))` — Creates a new figure for the second chart.

`ax = fig.add_subplot(111)` — One single plot area (1 row, 1 column, position 1). `111` means the only plot.

`ax.plot(M, Z)` — Draws the **U-shaped loss curve**. X-axis = θ₁ values (-10 to 15). Y-axis = MSE loss for each θ₁. The bottom of the U = the best slope value (where MSE is minimum).

`ax.set_xlabel('Slope (initial_theta1)')` — Labels x-axis.

`ax.set_ylabel('MSE Loss')` — Labels y-axis.

**What the curve looks like:** A parabola — high loss on both ends (slope too negative or too positive), lowest in the middle (correct slope). The exact minimum is around θ₁ ≈ 2.3 for this data.

**Analogy:** The U-shape is like a bowl — rolling a marble along it, it naturally settles at the bottom. Gradient descent does the same thing mathematically.

---

## 🎯 Summary — Key Takeaways

| Concept | Code | What It Means |
|---------|------|---------------|
| Fixed θ₀=0 | `theta0 = 0` | Only optimise the slope, not intercept |
| 300 slope guesses | `np.linspace(-10, 15, 300)` | Test slope values from -10 to +15 |
| Broadcasting trick | `y[:, np.newaxis]` | Compute loss for all slopes at once |
| U-shaped curve | `ax.plot(M, Z)` | Loss landscape for 1 parameter |

**Key insight:** When optimising only ONE parameter, the loss landscape is a simple U-shaped parabola with one clear minimum. This makes gradient descent straightforward — just slide down the curve.

The next file (`Loss_MSEviz.py`) extends this to TWO parameters (θ₀ and θ₁), turning the U-curve into a 3D bowl shape.
