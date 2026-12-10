# Copyright (c) 2026 testkkj
# SPDX-License-Identifier: AGPL-3.0-only

# Project Genesis v0.0.1
# Parameters: 2
# Pure Python - No external libraries

# 1. Training data
data = [
    (1, 3),
    (2, 5),
    (3, 7),
    (4, 9),
    (5, 11)
]

# 2. Initial parameters
w = -0.5
b = 0.2

# 3. Training settings
learning_rate = 0.03
epochs = 1000

# 4. Prediction function
def predict(x):
    return w * x + b

print("===== BEFORE TRAINING =====")
print(f"Weight: {w:.6f}")
print(f"Bias:   {b:.6f}")
print(f"Input 6 -> {predict(6):.6f}")

# 5. Training loop
for epoch in range(epochs):

    loss = 0.0
    dw = 0.0
    db = 0.0

    for x, target in data:

        prediction = predict(x)
        error = prediction - target

        loss += error ** 2
        dw += 2 * error * x
        db += 2 * error

    n = len(data)

    loss /= n
    dw /= n
    db /= n

    # Update parameters
    w -= learning_rate * dw
    b -= learning_rate * db

    if epoch % 100 == 0:
        print(f"Epoch {epoch:4d} | Loss: {loss:.8f}")

# 6. Final results
print("\n===== AFTER TRAINING =====")
print(f"Weight: {w:.6f}")
print(f"Bias:   {b:.6f}")

# 7. Unseen data test
print("\n===== UNSEEN DATA TEST =====")

for x in [6, 10, 50, 100]:
    print(f"Input {x:3d} -> {predict(x):.6f}")

print("\n===== TRAINING COMPLETE =====")
