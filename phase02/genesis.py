# Copyright (c) 2026 testkkj
# SPDX-License-Identifier: AGPL-3.0-only

# Project Genesis v0.0.3
# Parameters: 9
# Architecture: 2 -> 2 -> 1
# Pure Python - Manual Backpropagation

import math
import random

# 1. Training data

data = [
    (0, 0, 0),
    (0, 1, 1),
    (1, 0, 1),
    (1, 1, 0)
]

# 2. Random initialization

rng = random.Random(42)

weights = [
    rng.uniform(-1, 1)
    for _ in range(9)
]

initial_weights = weights.copy()

learning_rate = 1.0
epochs = 10000

# 3. Activation function

def sigmoid(z):
    return 1 / (1 + math.exp(-z))

# 4. Forward propagation

def forward(x1, x2):

    h1 = sigmoid(
        weights[0] * x1
        + weights[1] * x2
        + weights[2]
    )

    h2 = sigmoid(
        weights[3] * x1
        + weights[4] * x2
        + weights[5]
    )

    prediction = sigmoid(
        weights[6] * h1
        + weights[7] * h2
        + weights[8]
    )

    return h1, h2, prediction

# 5. Evaluation

def evaluate():

    correct = 0

    for x1, x2, target in data:

        h1, h2, prediction = forward(x1, x2)

        result = int(prediction >= 0.5)

        passed = result == target
        correct += int(passed)

        status = "PASS" if passed else "FAIL"

        print(
            f"{x1}, {x2} -> "
            f"H1: {h1:.6f} | "
            f"H2: {h2:.6f} | "
            f"Probability: {prediction:.6f} | "
            f"Prediction: {result} | "
            f"Target: {target} | {status}"
        )

    accuracy = correct / len(data) * 100

    print(f"Accuracy: {accuracy:.2f}%")

    return accuracy

print("===== PROJECT GENESIS v0.0.3 =====")
print("Architecture: 2 -> 2 -> 1")
print("Total parameters: 9")
print("Training target: XOR")

print("\n===== BEFORE TRAINING =====")
evaluate()

# 6. Training

print("\n===== TRAINING =====")

for epoch in range(epochs):

    gradients = [0.0] * 9
    loss = 0.0

    for x1, x2, target in data:

        # Forward propagation
        h1, h2, prediction = forward(x1, x2)

        # Binary Cross Entropy
        p = max(1e-12, min(1 - 1e-12, prediction))

        loss += -(
            target * math.log(p)
            + (1 - target) * math.log(1 - p)
        )

        # Backpropagation: output neuron
        delta_output = prediction - target

        # Backpropagation: hidden neurons
        delta_h1 = (
            delta_output
            * weights[6]
            * h1
            * (1 - h1)
        )

        delta_h2 = (
            delta_output
            * weights[7]
            * h2
            * (1 - h2)
        )

        # Input -> Hidden layer

        gradients[0] += delta_h1 * x1
        gradients[1] += delta_h1 * x2
        gradients[2] += delta_h1

        gradients[3] += delta_h2 * x1
        gradients[4] += delta_h2 * x2
        gradients[5] += delta_h2

        # Hidden -> Output layer

        gradients[6] += delta_output * h1
        gradients[7] += delta_output * h2
        gradients[8] += delta_output

    # Gradient descent

    n = len(data)

    for i in range(9):

        weights[i] -= (
            learning_rate * gradients[i] / n
        )

    if epoch % 1000 == 0:

        print(
            f"Epoch {epoch:5d} | "
            f"Loss: {loss / n:.8f}"
        )

# 7. Parameter comparison

print("\n===== LEARNED PARAMETERS =====")

names = [
    "H1 Weight 1",
    "H1 Weight 2",
    "H1 Bias",
    "H2 Weight 1",
    "H2 Weight 2",
    "H2 Bias",
    "OUT Weight 1",
    "OUT Weight 2",
    "OUT Bias"
]

for name, before, after in zip(
    names,
    initial_weights,
    weights
):

    print(
        f"{name:15s}: "
        f"{before:10.6f} -> {after:10.6f}"
    )

# 8. Final evaluation

print("\n===== AFTER TRAINING =====")

accuracy = evaluate()

print("\n===== FINAL RESULT =====")

if accuracy == 100:
    print("XOR LEARNING: SUCCESS")
else:
    print("XOR LEARNING: FAILED")

print("===== EXPERIMENT COMPLETE =====")
