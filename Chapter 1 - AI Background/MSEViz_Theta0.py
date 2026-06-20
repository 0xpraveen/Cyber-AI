import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Sample data points (x_i, y_i)
x = np.array([1, 2, 3, 4, 5, 9])
y = np.array([2, 3, 5, 7, 11, 22])

theta0 = 0

# Define the MSE loss function
def mse_loss(theta1, x, y):
    return np.mean((y[:, np.newaxis] - (theta1 * x[:, np.newaxis])) ** 2, axis=0)
    #np.mean((y - (m * x )) ** 2)

# Create a grid of values for m and b
#theta0_values = np.zeros(100)
theta1_values = np.linspace(-10, 15, 300)
M = np.array(theta1_values)
Z = mse_loss(M,  x, y)

# Plot the data points and the initial guess for the line
plt.figure(figsize=(14, 6))

# Subplot 1: Data points and initial prediction line
plt.subplot(1, 2, 1)
plt.scatter(x, y, color='red', label='Data points')
initial_theta0, initial_theta1 = 0, 1
plt.plot(x, initial_theta1 * x + initial_theta0, label=f'Initial guess: y={initial_theta1}x+{initial_theta0}', color='blue')
plt.title('Data Points and Initial Prediction Line')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()

# Subplot 2: MSE loss function surface
fig = plt.figure(figsize=(14, 6))
ax = fig.add_subplot(111)
ax.plot(M, Z)
ax.set_title('MSE Loss Function Surface')
ax.set_xlabel('Slope (initial_theta1)')
ax.set_ylabel('MSE Loss')
#ax.set_zlabel('MSE Loss')

plt.show()
