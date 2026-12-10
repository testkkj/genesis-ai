# Copyright (c) 2026 testkkj
# SPDX-License-Identifier: AGPL-3.0-only

# Project Genesis v0.0.2
# Parameters: 3 per model
# Binary Classification
# Pure Python - Standard Library Only

import math

datasets = {
    "AND": [
        (0, 0, 0),
        (0, 1, 0),
        (1, 0, 0),
        (1, 1, 1)
    ],
    "OR": [
        (0, 0, 0),
        (0, 1, 1),
        (1, 0, 1),
        (1, 1, 1)
    ],
    "XOR": [
        (0, 0, 0),
        (0, 1, 1),
        (1, 0, 1),
        (1, 1, 0)
    ]
}

def sigmoid(z):
    return 1 / (1 + math.exp(-z))

def train(name, data):

    w1 = -0.5
    w2 = 0.3
    b = 0.2

    learning_rate = 0.5
    epochs = 3000

    print(f"\n===== {name} TRAINING =====")

    for epoch in range(epochs):

        loss = 0.0
        dw1 = 0.0
        dw2 = 0.0
        db = 0.0

        for x1, x2, target in data:

            z = w1 * x1 + w2 * x2 + b
            prediction = sigmoid(z)

            # Binary Cross Entropy
            p = max(1e-12, min(1 - 1e-12, prediction))

            loss += -(
                target * math.log(p)
                + (1 - target) * math.log(1 - p)
            )

            error = prediction - target

            dw1 += error * x1
            dw2 += error * x2
            db += error

        n = len(data)

        loss /= n

        w1 -= learning_rate * dw1 / n
        w2 -= learning_rate * dw2 / n
        b -= learning_rate * db / n

        if epoch % 500 == 0:
            print(
                f"Epoch {epoch:4d} | "
                f"Loss: {loss:.8f}"
            )

    print("\n--- LEARNED PARAMETERS ---")
    print(f"Weight 1: {w1:.6f}")
    print(f"Weight 2: {w2:.6f}")
    print(f"Bias:     {b:.6f}")

    print("\n--- PREDICTION TEST ---")

    correct = 0

    for x1, x2, target in data:

        probability = sigmoid(
            w1 * x1 + w2 * x2 + b
        )

        result = int(probability >= 0.5)

        passed = result == target
        correct += int(passed)

        status = "PASS" if passed else "FAIL"

        print(
            f"{x1}, {x2} -> "
            f"Probability: {probability:.6f} | "
            f"Prediction: {result} | "
            f"Target: {target} | {status}"
        )

    accuracy = correct / len(data) * 100

    print(f"\nAccuracy: {accuracy:.2f}%")

    return accuracy


print("===== PROJECT GENESIS v0.0.2 =====")
print("Parameters per model: 3")

results = {}

for name, data in datasets.items():
    results[name] = train(name, data)

print("\n===== FINAL SUMMARY =====")

for name, accuracy in results.items():
    print(f"{name:4s}: {accuracy:.2f}%")

print("\n===== EXPERIMENT COMPLETE =====")
