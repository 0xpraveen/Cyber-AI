# `GD_Linear_Regression_Lab.ipynb` — Line-by-Line Beginner Explanation

## What is this file about?

This notebook teaches you **Gradient Descent** — the engine that powers all neural network learning. It builds linear regression **from scratch** (without using any machine learning library), shows you what the "loss landscape" looks like, and demonstrates how gradient descent walks down that landscape to find the best parameters.

**Real-life analogy:** Imagine you're blindfolded on a hilly landscape and you want to find the lowest valley. You can't see, but you can feel the slope under your feet. You take a small step in the direction that feels most downhill. Repeat until you stop descending — you've found the valley. That's gradient descent. The "valley" = minimum loss. Your "position" = model parameters (θ₀, θ₁).

---

## 📦 CELL 2 — Setup and Imports

```python
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
import warnings
warnings.filterwarnings('ignore')

plt.style.use('dark_background')
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['axes.facecolor'] = '#0f1419'
plt.rcParams['figure.facecolor'] = '#0f1419'

TEAL = '#00d4aa'
BLUE = '#3b82f6'
ORANGE = '#f59e0b'
GRAY = '#718096'

print("Setup complete!")
```

`import numpy as np` — NumPy for all mathematical operations (arrays, random numbers, mean).

`import matplotlib.pyplot as plt` — For drawing graphs.

`from mpl_toolkits.mplot3d import Axes3D` — Adds 3D plotting capability to matplotlib (for the 3D loss surface).

`from matplotlib import cm` — Colour maps (like 'viridis' — the blue-green-yellow gradient).

`warnings.filterwarnings('ignore')` — Suppresses Python warning messages so the output is cleaner.

`plt.style.use('dark_background')` — Uses a dark theme for all plots (black background, bright lines).

`plt.rcParams['figure.figsize'] = (10, 6)` — Sets the default figure size to 10×6 inches for all subsequent plots.

`plt.rcParams['axes.facecolor'] = '#0f1419'` — Sets the plot background colour to a very dark navy. `#0f1419` is a hex colour code.

**Colour variables (TEAL, BLUE, ORANGE, GRAY)** — Define custom colours used consistently throughout the plots. Hex codes like `'#00d4aa'` are web colour codes (red-green-blue values).

---

## 🌱 CELL 4 — Generating Synthetic Data (Part 1)

```python
np.random.seed(42)

TRUE_THETA_0 = 2.0
TRUE_THETA_1 = 3.0

n_samples = 50
X = np.random.uniform(0, 5, n_samples)
noise = np.random.normal(0, 1.5, n_samples)
y = TRUE_THETA_0 + TRUE_THETA_1 * X + noise
```

`np.random.seed(42)` — Sets the random seed so results are **reproducible** — same "random" numbers every run. The number 42 is arbitrary (a coding tradition). **Analogy:** Like shuffling a deck with a fixed starting order so you always get the same shuffle.

`TRUE_THETA_0 = 2.0` — The **true intercept** (where the line crosses the y-axis). This is the answer we want gradient descent to *discover*.

`TRUE_THETA_1 = 3.0` — The **true slope** (for every 1 unit increase in X, y increases by 3).

`n_samples = 50` — We'll generate 50 data points.

`X = np.random.uniform(0, 5, n_samples)` — 50 random X values between 0 and 5. `uniform` means every value in that range is equally likely.

`noise = np.random.normal(0, 1.5, n_samples)` — 50 random noise values from a normal distribution with mean=0 and standard deviation=1.5. This simulates real-world measurement imperfection. **Analogy:** Like a thermometer that's mostly accurate but occasionally reads ±1.5°C off.

`y = TRUE_THETA_0 + TRUE_THETA_1 * X + noise` — The formula: **y = 2 + 3X + noise**. This creates data points that fall near a straight line but with some scatter. The model's job is to recover the 2 and 3 from this noisy data.

**Output:**
```
Generated 50 data points
Goal: Find θ₀ ≈ 2.0 and θ₁ ≈ 3.0
```

---

## 📐 CELL 6 — The Loss Function (Part 2)

```python
def compute_loss(theta_0, theta_1, X, y):
    predictions = theta_0 + theta_1 * X
    errors = y - predictions
    mse = np.mean(errors ** 2)
    return mse

test_loss = compute_loss(0, 0, X, y)
true_loss = compute_loss(TRUE_THETA_0, TRUE_THETA_1, X, y)

print(f"Loss with θ₀=0, θ₁=0: {test_loss:.4f}")
print(f"Loss with true parameters: {true_loss:.4f}")
```

`def compute_loss(theta_0, theta_1, X, y):` — Defines the **Mean Squared Error (MSE)** loss function. Takes current parameter guesses and data, returns how wrong the model is.

`predictions = theta_0 + theta_1 * X` — **What the model predicts** for each X value given current θ₀ and θ₁. If θ₀=2, θ₁=3, X=[1,2,3], predictions=[5,8,11].

`errors = y - predictions` — **How wrong each prediction is** — the difference between actual y and predicted y. Called the "residuals".

`mse = np.mean(errors ** 2)` — **Mean Squared Error**: square each error (makes negatives positive, penalises big errors more), then average them. This is the "score" of how bad our model is.

`test_loss = compute_loss(0, 0, X, y)` — Tests with both parameters = 0 (line y=0, completely flat at zero). Very wrong.

**Output:**
```
Loss with θ₀=0, θ₁=0: 94.8598     ← terrible guess
Loss with true parameters: 1.8611  ← near minimum (not zero because of noise)
```

**Why isn't the true loss 0?** Because we added random noise to the data. Even the perfect line can't perfectly predict noisy measurements. The remaining loss (~1.86) is due to unavoidable noise.

---

## 🏔️ CELL 8 — Visualising the Loss Landscape (Part 3)

```python
theta_0_range = np.linspace(-2, 6, 100)
theta_1_range = np.linspace(-1, 7, 100)
THETA_0, THETA_1 = np.meshgrid(theta_0_range, theta_1_range)

LOSS = np.zeros_like(THETA_0)
for i in range(THETA_0.shape[0]):
    for j in range(THETA_0.shape[1]):
        LOSS[i, j] = compute_loss(THETA_0[i, j], THETA_1[i, j], X, y)
```

`np.linspace(-2, 6, 100)` — 100 evenly-spaced values for θ₀ from -2 to 6.

`np.meshgrid(theta_0_range, theta_1_range)` — Creates a **2D grid** of all (θ₀, θ₁) combinations. `THETA_0` and `THETA_1` are both 100×100 arrays — every combination of the two parameter ranges. **Analogy:** Like a latitude/longitude grid on a map — every intersection is a point to check.

`LOSS = np.zeros_like(THETA_0)` — Creates a 100×100 array of zeros, same shape as the grid.

`for i in range(...): for j in range(...):` — Nested loop over every grid point. For each (θ₀, θ₁) combination, compute the MSE loss and store it in `LOSS[i,j]`. Result: a 100×100 map of loss values — the "terrain" for gradient descent.

**The 3D plot:** `ax1.plot_surface(THETA_0, THETA_1, LOSS, cmap='viridis')` — Draws the loss surface as a 3D mountain range. The lowest point (minimum) is marked with a red star at (θ₀=2, θ₁=3).

**The contour plot:** A top-down view — like a topographic map. Each ring = a level of equal loss. The rings converge toward the minimum. **Analogy:** Like looking at a mountain from above — the concentric rings show elevation, and the centre is the peak (or valley in our case).

---

## ∂ CELL 10 — Computing Gradients (Part 4)

```python
def compute_gradients(theta_0, theta_1, X, y):
    n = len(y)
    predictions = theta_0 + theta_1 * X
    errors = y - predictions

    grad_theta_0 = -2 * np.mean(errors)
    grad_theta_1 = -2 * np.mean(X * errors)

    return grad_theta_0, grad_theta_1
```

**What is a gradient?** The gradient tells you **which direction is uphill** and **how steep it is**. To go downhill (minimise loss), we move in the *opposite* direction.

`errors = y - predictions` — Same residuals as before.

`grad_theta_0 = -2 * np.mean(errors)` — Gradient with respect to θ₀. Derived by calculus (partial derivative of MSE). If this is negative, increasing θ₀ decreases loss; if positive, we should decrease θ₀.

`grad_theta_1 = -2 * np.mean(X * errors)` — Gradient with respect to θ₁. Multiplied by X because θ₁ is multiplied by X in the prediction formula.

**Output:**
```
At (θ₀=0, θ₁=0): ∇L = (-17.3689, -50.7196)  ← large gradient, far from minimum
At (θ₀=2, θ₁=3): ∇L = (0.0088, 0.2938)      ← nearly zero, at the minimum!
```

**Why is the gradient almost zero at the true parameters?** Because that's the definition of a minimum — the slope is flat (zero). **Analogy:** At the bottom of a valley, the ground is flat — no slope to follow.

---

## 🏃 CELL 12 — Implementing Gradient Descent (Part 5)

```python
def gradient_descent(X, y, learning_rate=0.01, n_iterations=100,
                     initial_theta_0=0, initial_theta_1=0):
    theta_0 = initial_theta_0
    theta_1 = initial_theta_1

    history = {
        'theta_0': [theta_0],
        'theta_1': [theta_1],
        'loss': [compute_loss(theta_0, theta_1, X, y)]
    }

    for i in range(n_iterations):
        grad_0, grad_1 = compute_gradients(theta_0, theta_1, X, y)

        theta_0 = theta_0 - learning_rate * grad_0
        theta_1 = theta_1 - learning_rate * grad_1

        history['theta_0'].append(theta_0)
        history['theta_1'].append(theta_1)
        history['loss'].append(compute_loss(theta_0, theta_1, X, y))

    return history
```

`theta_0 = initial_theta_0` — Start both parameters at 0 (a bad guess — we're starting from nowhere).

`history = {'theta_0': [...], 'theta_1': [...], 'loss': [...]}` — A **dictionary** that stores the value of both parameters and the loss after every iteration. Used later to plot the training journey.

`for i in range(n_iterations):` — Repeat the gradient descent step 100 times.

`grad_0, grad_1 = compute_gradients(theta_0, theta_1, X, y)` — Calculate which direction is "downhill" at our current position.

`theta_0 = theta_0 - learning_rate * grad_0` — **The key update rule.** Move in the opposite direction of the gradient (minus sign = going downhill). `learning_rate` controls the step size.

`theta_1 = theta_1 - learning_rate * grad_1` — Same update for the slope parameter.

`history['theta_0'].append(theta_0)` — Record the new position for plotting.

**Output with learning_rate=0.05, 100 iterations:**
```
Initial: θ₀ = 0.0000, θ₁ = 0.0000
Final:   θ₀ = 2.0718, θ₁ = 2.9572
True:    θ₀ = 2.0000, θ₁ = 3.0000

Initial Loss: 94.8598
Final Loss:   1.8535
```

Gradient descent found θ₀ ≈ 2.07 and θ₁ ≈ 2.96 — extremely close to the true values of 2 and 3! Loss dropped from 94.86 to 1.85 — a 95% reduction.

---

## 📊 CELL 14 — Visualising Convergence (Part 6)

Three plots side by side:

**Plot 1 — Loss over iterations:** A curve starting high (~94) and rapidly falling, then flattening near the minimum (~1.85). The orange dashed line marks the optimal loss. **Analogy:** Like watching a student's exam scores improve with each practice test, plateauing when they've mastered the material.

**Plot 2 — Path on contour map:** Shows the actual route gradient descent took on the loss landscape — a curving path from the outer rings (high loss) to the centre (minimum). Each dot = one iteration.

**Plot 3 — Learned vs True line:** The orange line (learned) overlaps almost perfectly with the white dashed line (true). Gradient descent recovered the correct relationship.

---

## 🔬 CELL 16 — Effect of Learning Rate (Part 7)

```python
learning_rates = [0.001, 0.01, 0.05, 0.1, 0.15]
```

Tests 5 different learning rates on the same data:

| Learning Rate | Behaviour |
|--------------|-----------|
| `0.001` | Too slow — barely moves in 100 iterations |
| `0.01` | Slow but steady |
| `0.05` | Just right — fast, stable convergence |
| `0.1` | Fast but starts to oscillate |
| `0.15` | Dangerous — large oscillations, may diverge |

**Why does a large learning rate cause oscillation?** If you take too large a step, you overshoot the minimum, land on the other side of the valley, step back too far, and keep bouncing back and forth. **Analogy:** Running down a hill so fast you slip past the bottom and run up the other side repeatedly.

**Key observation from the output:**
```
α = 0.001: Too slow - barely moves
α = 0.05: Good balance - fast and stable
α = 0.15: Starting to oscillate - be careful!
```

---

## 🎬 CELL 18 — Step-by-Step Animation (Part 8)

```python
history_detailed = gradient_descent(X, y, learning_rate=0.05,
                                    n_iterations=20, initial_theta_0=-1, initial_theta_1=0)

steps_to_show = [0, 1, 2, 3, 5, 7, 10, 13, 16, 20]
```

Shows 10 snapshots of the gradient descent path at different iterations — a "flip-book" animation showing the model parameters moving from the starting point (-1, 0) toward the minimum (2, 3).

Each subplot shows:
- The contour map background (loss landscape)
- The orange path traced so far
- Red dot = current position
- White star = true minimum

Early steps: large jumps (steep gradient). Later steps: smaller movements (flatter near minimum).

---

## 🎯 Summary — Key Concepts in This Notebook

| Concept | What It Is | Analogy |
|---------|-----------|---------|
| θ₀, θ₁ | Parameters to find | The position on the hill |
| MSE Loss | How wrong the model is | Altitude on the hill |
| Gradient | Direction of steepest ascent | The slope under your feet |
| Learning rate α | Step size per iteration | How big a step you take |
| Gradient Descent | Iteratively move downhill | Walking blindfolded to the valley |

**Key numbers from this notebook:**
- True parameters: θ₀ = 2.0, θ₁ = 3.0
- Found parameters: θ₀ = 2.0718, θ₁ = 2.9572
- Starting loss: 94.8598
- Final loss: 1.8535
- Best learning rate: 0.05
- Iterations: 100
