import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv('moonDataset (1).csv')
X = data[['x1', 'x2', 'x3']].values
y = data['label'].values

# Sigmoid and its derivative
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return sigmoid(x) * (1 - sigmoid(x))

# Tanh and its derivative
def tanh(x):
    return np.tanh(x)

def tanh_derivative(x):
    return 1 - np.tanh(x)**2

# Initialize weights and biases
weights = {
    'W1': np.array([0.2, -0.3, 0.4]),
    'W2': np.array([0.1, -0.5, 0.2]),
    'W3': np.array([-0.3, -0.2, 0.85]),
    'W4': np.array([0.44, 0.66, 0.18])
}
biases = {
    'b1': -0.4,
    'b2': 0.2,
    'b3': 0.1,
    'b4': 0.9
}

# Learning rate and epochs
learning_rate = 0.01
epochs = 20
loss_history = []

# Training loop
for epoch in range(epochs):
    total_loss = 0

    for i in range(len(X)):
        # Forward pass
        x = X[i]
        target = y[i]

        # Hidden layer
        z1 = np.dot(weights['W1'], x) + biases['b1']
        h1 = sigmoid(z1)

        z2 = np.dot(weights['W2'], x) + biases['b2']
        h2 = sigmoid(z2)

        z3 = np.dot(weights['W3'], x) + biases['b3']
        h3 = sigmoid(z3)

        # Output layer
        hidden_output = np.array([h1, h2, h3])
        z_out = np.dot(weights['W4'], hidden_output) + biases['b4']
        output = tanh(z_out)

        # Loss calculation
        loss = (target - output)**2
        total_loss += loss

        # Backward pass
        output_error = 2 * (output - target) * tanh_derivative(z_out)

        hidden_error = output_error * weights['W4'] * sigmoid_derivative(np.array([z1, z2, z3]))

        # Update weights and biases
        weights['W4'] -= learning_rate * output_error * hidden_output
        biases['b4'] -= learning_rate * output_error

        weights['W1'] -= learning_rate * hidden_error[0] * x
        biases['b1'] -= learning_rate * hidden_error[0]

        weights['W2'] -= learning_rate * hidden_error[1] * x
        biases['b2'] -= learning_rate * hidden_error[1]

        weights['W3'] -= learning_rate * hidden_error[2] * x
        biases['b3'] -= learning_rate * hidden_error[2]

    # Store loss for this epoch
    loss_history.append(total_loss / len(X))

# Plot loss curve
plt.plot(range(epochs), loss_history, marker='o', color='b')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Loss Curve')
plt.grid(True)
plt.show()
