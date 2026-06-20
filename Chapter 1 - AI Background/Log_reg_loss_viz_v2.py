import numpy as np
import matplotlib.pyplot as plt

np.random.seed(1)

N = 100

X = np.random.randn(N, 2)

# XOR labels
y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(float)

# Add label noise
flip = np.random.rand(N) < 0.15
y[flip] = 1 - y[flip]

# Add bias term
X = np.hstack([X, np.ones((N, 1))])

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def bce_loss(w, X, y):
    z = X @ w
    p = sigmoid(z)
    eps = 1e-8
    return -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))

def mse_loss(w, X, y):
    z = X @ w
    p = sigmoid(z)
    return np.mean((p - y) ** 2)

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
