# Copyright (c) 2026 testkkj
# SPDX-License-Identifier: AGPL-3.0-only

# Project Genesis v0.0.4
# Custom Automatic Differentiation Engine
# Pure Python - No External Libraries

import math
import random
import json

# ========================================
# 1. Automatic differentiation engine
# ========================================

def sigmoid_number(x):
    if x >= 0:
        return 1 / (1 + math.exp(-x))
    e = math.exp(x)
    return e / (1 + e)


class Value:

    def __init__(self, data, edges=()):
        self.data = float(data)
        self.grad = 0.0
        self.edges = edges

    def __add__(self, other):

        if not isinstance(other, Value):
            other = Value(other)

        return Value(
            self.data + other.data,
            ((self, 1.0), (other, 1.0))
        )

    __radd__ = __add__

    def __mul__(self, other):

        if not isinstance(other, Value):
            other = Value(other)

        return Value(
            self.data * other.data,
            (
                (self, other.data),
                (other, self.data)
            )
        )

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def sigmoid(self):

        s = sigmoid_number(self.data)

        return Value(
            s,
            ((self, s * (1 - s)),)
        )

    def softplus(self):

        x = self.data

        result = (
            max(x, 0)
            + math.log1p(math.exp(-abs(x)))
        )

        return Value(
            result,
            ((self, sigmoid_number(x)),)
        )

    def backward(self):

        topology = []
        visited = set()

        def build(node):

            if node in visited:
                return

            visited.add(node)

            for parent, derivative in node.edges:
                build(parent)

            topology.append(node)

        build(self)

        for node in topology:
            node.grad = 0.0

        self.grad = 1.0

        for node in reversed(topology):

            for parent, derivative in node.edges:

                parent.grad += (
                    node.grad * derivative
                )


# ========================================
# 2. Autograd unit test
# ========================================

print("===== PROJECT GENESIS v0.0.4 =====")

print("\n===== AUTOGRAD UNIT TEST =====")

a = Value(2)
b = Value(3)
c = Value(4)

z = a * b + c
z.backward()

print(f"Result: {z.data}")
print(f"Gradient A: {a.grad}")
print(f"Gradient B: {b.grad}")
print(f"Gradient C: {c.grad}")

assert z.data == 10
assert a.grad == 3
assert b.grad == 2
assert c.grad == 1

# Test a variable used multiple times

x = Value(3)
y = x * x + x

y.backward()

assert y.data == 12
assert x.grad == 7

print("Repeated variable test: PASS")
print("AUTOGRAD UNIT TEST: PASS")


# ========================================
# 3. Generic neuron
# ========================================

class Neuron:

    def __init__(self, inputs, rng):

        self.weights = [
            Value(rng.uniform(-1, 1))
            for _ in range(inputs)
        ]

        self.bias = Value(
            rng.uniform(-1, 1)
        )

    def __call__(self, inputs):

        return sum(
            w * x
            for w, x in zip(
                self.weights,
                inputs
            )
        ) + self.bias

    def parameters(self):

        return self.weights + [self.bias]


# ========================================
# 4. Generic neural network
# ========================================

class MLP:

    def __init__(self, sizes, seed=42):

        self.sizes = sizes
        self.layers = []

        rng = random.Random(seed)

        for inputs, outputs in zip(
            sizes[:-1],
            sizes[1:]
        ):

            layer = [
                Neuron(inputs, rng)
                for _ in range(outputs)
            ]

            self.layers.append(layer)

    def __call__(self, inputs):

        values = [
            Value(x) for x in inputs
        ]

        for index, layer in enumerate(
            self.layers
        ):

            values = [
                neuron(values)
                for neuron in layer
            ]

            if index < len(self.layers) - 1:

                values = [
                    v.sigmoid()
                    for v in values
                ]

        return values

    def parameters(self):

        return [
            p
            for layer in self.layers
            for neuron in layer
            for p in neuron.parameters()
        ]

    def predict(self, inputs):

        logit = self(inputs)[0]

        return sigmoid_number(logit.data)


# ========================================
# 5. Training data
# ========================================

data = [
    ([0, 0], 0),
    ([0, 1], 1),
    ([1, 0], 1),
    ([1, 1], 0)
]

model = MLP([2, 2, 1])

params = model.parameters()

print("\n===== MODEL STRUCTURE =====")
print(f"Architecture: {model.sizes}")
print(f"Parameters: {len(params)}")


def loss_function(model):

    losses = []

    for inputs, target in data:

        logit = model(inputs)[0]

        # Numerically stable BCE loss
        loss = (
            logit.softplus()
            - logit * target
        )

        losses.append(loss)

    return sum(losses) * (1 / len(data))


# ========================================
# 6. Numerical gradient verification
# ========================================

print("\n===== GRADIENT CHECK =====")

loss = loss_function(model)
loss.backward()

analytic_gradients = [
    p.grad for p in params
]

epsilon = 1e-5
max_error = 0.0

for i, p in enumerate(params):

    original = p.data

    p.data = original + epsilon
    plus = loss_function(model).data

    p.data = original - epsilon
    minus = loss_function(model).data

    p.data = original

    numerical = (
        (plus - minus) / (2 * epsilon)
    )

    analytic = analytic_gradients[i]

    error = abs(numerical - analytic)

    max_error = max(max_error, error)

    print(
        f"Parameter {i}: "
        f"Analytic={analytic:.8f} | "
        f"Numerical={numerical:.8f} | "
        f"Error={error:.10f}"
    )

assert max_error < 1e-6

print(f"Maximum error: {max_error:.12f}")
print("GRADIENT CHECK: PASS")


# ========================================
# 7. Model evaluation
# ========================================

def evaluate(model):

    correct = 0

    for inputs, target in data:

        probability = model.predict(inputs)
        prediction = int(probability >= 0.5)

        correct += int(
            prediction == target
        )

        print(
            f"{inputs} -> "
            f"Probability: {probability:.6f} | "
            f"Prediction: {prediction} | "
            f"Target: {target}"
        )

    accuracy = correct / len(data) * 100

    print(f"Accuracy: {accuracy:.2f}%")

    return accuracy


print("\n===== BEFORE TRAINING =====")
evaluate(model)


# ========================================
# 8. Training with custom autograd
# ========================================

learning_rate = 1.0
epochs = 10000

print("\n===== TRAINING =====")

for epoch in range(epochs):

    loss = loss_function(model)

    loss.backward()

    for p in params:

        p.data -= learning_rate * p.grad

    if epoch % 1000 == 0:

        print(
            f"Epoch {epoch:5d} | "
            f"Loss: {loss.data:.8f}"
        )

print("\n===== AFTER TRAINING =====")

accuracy = evaluate(model)

assert accuracy == 100

print("XOR LEARNING: PASS")


# ========================================
# 9. Save trained model
# ========================================

checkpoint = {
    "version": "0.0.4",
    "architecture": model.sizes,
    "parameters": [
        p.data for p in params
    ]
}

with open("genesis_model.json", "w") as f:

    json.dump(
        checkpoint,
        f,
        indent=2
    )

print("\n===== MODEL SAVED =====")
print("File: genesis_model.json")


# ========================================
# 10. Reload and verify model
# ========================================

with open("genesis_model.json") as f:

    checkpoint = json.load(f)

loaded_model = MLP(
    checkpoint["architecture"],
    seed=999
)

for p, saved in zip(
    loaded_model.parameters(),
    checkpoint["parameters"]
):

    p.data = saved

print("\n===== RELOADED MODEL =====")

assert evaluate(loaded_model) == 100

for inputs, target in data:

    assert (
        model.predict(inputs)
        == loaded_model.predict(inputs)
    )

print("MODEL RELOAD: PASS")

print("\n===== ALL TESTS PASSED =====")
print("===== EXPERIMENT COMPLETE =====")
