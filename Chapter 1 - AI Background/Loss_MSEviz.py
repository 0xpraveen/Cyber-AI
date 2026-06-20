import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Sample data points (x_i, y_i)
x = np.array([1, 2, 3, 4, 5, 9])
y = np.array([2, 3, 5, 7, 11, 22])

# Define the MSE loss function
def mse_loss(theta1, theta0, x, y):
    return np.mean((y[:, np.newaxis, np.newaxis] - (theta1 * x[:, np.newaxis, np.newaxis] + theta0)) ** 2, axis=0)
    #np.mean((y - (m * x + b)) ** 2)

# Create a grid of values for m and b
theta0_values = np.linspace(-1, 3, 100)
theta1_values = np.linspace(-1, 3, 100)
M, B = np.meshgrid(theta1_values, theta0_values)
Z = mse_loss(M, B, x, y)

# Plot the data points and the initial guess for the line
plt.figure(figsize=(14, 6))

# Subplot 1: Data points and initial prediction line
plt.subplot(1, 2, 1)
plt.scatter(x, y, color='red', label='Data points')
initial_theta0, initial_theta1 = 1, 1
plt.plot(x, initial_theta1 * x + initial_theta0, label=f'Initial guess: y={initial_theta1}x+{initial_theta0}', color='blue')
plt.title('Data Points and Initial Prediction Line')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()

# Subplot 2: MSE loss function surface
fig = plt.figure(figsize=(14, 6))
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(M, B, Z, cmap='viridis', alpha=0.8)
ax.set_title('MSE Loss Function Surface')
ax.set_xlabel('Slope (initial_theta1)')
ax.set_ylabel('Intercept (initial_theta0)')
ax.set_zlabel('MSE Loss')

plt.show()



# Using `np.newaxis` is necessary to correctly broadcast the dimensions of arrays when performing operations that involve multiple parameters and data points. In this specific case, it allows us to compute the MSE loss over a grid of slope and intercept values for all the data points. Here’s a detailed explanation:

# 1. **Original Data Points**:
#    - `x` is a 1D array of shape `(5,)`.
#    - `y` is a 1D array of shape `(5,)`.

# 2. **Grid of Parameters**:
#    - `M` is a 2D array of shape `(100, 100)` representing different slope values.
#    - `B` is a 2D array of shape `(100, 100)` representing different intercept values.

# 3. **Broadcasting for Computation**:
#    - We need to compute the predicted values for each combination of `M` and `B` for all `x` values.
#    - To achieve this, `x` needs to be reshaped to align with the shapes of `M` and `B`.

# By using `np.newaxis`, we reshape `x` and `y` to ensure they broadcast correctly with `M` and `B`:
# - `x[:, np.newaxis, np.newaxis]` reshapes `x` to `(5, 1, 1)` so that it can broadcast with `(100, 100)`.
# - `y[:, np.newaxis, np.newaxis]` reshapes `y` to `(5, 1, 1)` in a similar manner.

# This allows us to compute the predicted values and the loss over the entire grid of `M` and `B`.

# Here’s a step-by-step breakdown:
# 1. **Reshape `x` and `y`**:
#    - `x[:, np.newaxis, np.newaxis]` results in a shape of `(5, 1, 1)`.
#    - This allows `x` to be broadcast with the `(100, 100)` shapes of `M` and `B`.

# 2. **Compute Predicted Values**:
#    - `m * x[:, np.newaxis, np.newaxis] + b` results in a shape of `(5, 100, 100)`.
#    - Each element in `x` is used to compute predictions for every combination of `m` and `b`.

# 3. **Compute MSE**:
#    - `y[:, np.newaxis, np.newaxis] - (m * x[:, np.newaxis, np.newaxis] + b)` results in `(5, 100, 100)`.
#    - Squaring these differences and taking the mean along the first axis `(axis=0)` gives us the MSE for each combination of `m` and `b`.

# This is why `np.newaxis` is used: to ensure the shapes are compatible for broadcasting, allowing element-wise operations across different dimensions.

# If you have any further questions or need more details, feel free to ask!