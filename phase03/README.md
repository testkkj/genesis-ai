# Phase 03 - Custom Automatic Differentiation

**Project Genesis v0.0.4**

[한국어](README.ko.md) |
[Project Home](../README.md) |
[Previous Phase](../phase02/README.md)

## 1. Objective

Implement a reusable scalar automatic differentiation
engine without relying on PyTorch, TensorFlow,
or other machine learning frameworks.

Phase 02 required manually derived gradients for
a specific neural network architecture.

Phase 03 automates gradient calculation using
computational graphs and the chain rule.

## 2. Model Specification

| Property | Value |
|---|---|
| Architecture | Multilayer perceptron |
| Network shape | 2 -> 2 -> 1 |
| Trainable parameters | 9 |
| Differentiation | Reverse-mode automatic differentiation |
| Computation | Scalar |
| Activation | Sigmoid |
| Loss | Binary cross-entropy |
| Optimizer | Gradient descent |
| Model checkpoint | JSON |
| Device | CPU |
| External dependencies | None |

## 3. Improvements over Phase 02

| Feature | Phase 02 | Phase 03 |
|---|---|---|
| Gradient calculation | Manual | Automatic |
| Computational graph | No | Yes |
| Reusable neurons | Limited | Yes |
| Reusable MLP | Limited | Yes |
| Gradient verification | No numerical check | Numerical check |
| Model persistence | No | JSON |
| Reload verification | No | Yes |

The neural network still contains nine parameters.

This phase improves the underlying learning
infrastructure rather than increasing model size.

## 4. Computational Graph

~~~mermaid
flowchart LR
    A["a"] --> M["Multiply"]
    B["b"] --> M
    M --> S["Add"]
    C["c"] --> S
    S --> Y["Output"]
~~~

Consider the following expression:

$$
y=ab+c
$$

Its derivatives are:

$$
\frac{\partial y}{\partial a}=b
$$

$$
\frac{\partial y}{\partial b}=a
$$

$$
\frac{\partial y}{\partial c}=1
$$

The differentiation engine records the relationships
between operations during forward computation.

Gradients are propagated backward through
the recorded graph.

## 5. Value Class

The Value class represents a differentiable scalar.

| Attribute | Responsibility |
|---|---|
| data | Numerical value |
| grad | Accumulated gradient |
| edges | Parent nodes and local derivatives |

Each supported operation creates a new Value object
with information required for gradient propagation.

The engine supports arithmetic operations and
activation-related functions used by the model.

## 6. Chain Rule

For a composed function:

$$
y=f(g(x))
$$

The chain rule gives:

$$
\frac{dy}{dx}
=\frac{df}{dg}\frac{dg}{dx}
$$

For a computational graph, the gradient contribution
from an output node to its parent is:

$$
g_{\mathrm{parent}}
\mathrel{+}=g_{\mathrm{output}}
\frac{\partial \mathrm{output}}
{\partial \mathrm{parent}}
$$

Gradient contributions are accumulated rather than
overwritten because a variable can participate in
multiple computation paths.

## 7. Reverse-Mode Differentiation

The backward procedure follows these steps:

1. Traverse the computational graph.
2. Construct a topological ordering.
3. Reset gradients for the reachable nodes.
4. Initialize the output gradient to one.
5. Traverse nodes in reverse topological order.
6. Accumulate gradient contributions.

~~~mermaid
flowchart TD
    A["Forward computation"] --> B["Computational graph"]
    B --> C["Topological ordering"]
    C --> D["Reset gradients"]
    D --> E["Set output gradient to 1"]
    E --> F["Reverse traversal"]
    F --> G["Accumulate gradients"]
    G --> H["Update parameters"]
~~~

## 8. Gradient Accumulation Test

A shared-variable expression is used to verify
gradient accumulation:

$$
y=x^2+x
$$

Its derivative is:

$$
\frac{dy}{dx}=2x+1
$$

The test verifies that contributions from multiple
paths are correctly accumulated.

## 9. Numerically Stable Loss

Binary cross-entropy can be expressed directly
in terms of the output logit:

$$
L=\operatorname{softplus}(z)-yz
$$

where:

$$
\operatorname{softplus}(z)=\log(1+e^z)
$$

This formulation permits numerically stable
implementations of binary cross-entropy.

The derivative with respect to the logit is:

$$
\frac{\partial L}{\partial z}
=\sigma(z)-y
$$

## 10. Numerical Gradient Verification

Automatic differentiation results are compared
with central finite differences.

$$
f'(x)\approx
\frac{f(x+\epsilon)-f(x-\epsilon)}
{2\epsilon}
$$

Finite differences provide an independent
approximation of the analytical gradient.

The comparison helps detect implementation errors.

However, passing a numerical gradient check does
not prove correctness for every possible graph.

## 11. Reusable Neural Network

~~~mermaid
flowchart LR
    V["Value operations"] --> N["Neuron"]
    N --> M["MLP"]
    M --> L["Loss"]
    L --> B["Backward"]
    B --> U["Parameter update"]
~~~

The neural network uses reusable components
built on top of the Value differentiation engine.

Model construction and gradient propagation
are separated into different responsibilities.

## 12. Experimental Results

The original execution record is preserved in
[result.txt](result.txt).

The recorded tests cover:

- Basic arithmetic differentiation.
- Gradient accumulation for shared variables.
- Numerical gradient comparison.
- XOR classification.
- Model serialization.
- Checkpoint reload verification.

The nine-parameter network successfully
classifies all four XOR truth-table inputs.

## 13. Model Persistence

The trained model is stored in:

[genesis_model.json](genesis_model.json)

JSON serialization preserves the learned parameters.

Reload verification checks that the restored
model reproduces the original predictions.

The checkpoint is not a complete training-state
snapshot or a general-purpose model format.

## 14. Source Code

See [genesis.py](genesis.py).

| Component | Responsibility |
|---|---|
| Value | Differentiable scalar operations |
| Computational graph | Dependency tracking |
| backward() | Reverse-mode differentiation |
| Neuron | Trainable neural computation |
| MLP | Multilayer network |
| Loss | Prediction error |
| Gradient check | Numerical verification |
| Checkpoint | Parameter serialization |

## 15. Reproduction

From the repository root:

~~~bash
cd phase03
python3 genesis.py
~~~

Running the training program may regenerate
its model checkpoint.

Only the Python standard library is required.

## 16. Limitations

- Scalar computation only.
- No tensor operations.
- No GPU acceleration.
- Limited supported differentiable operations.
- Computational graphs introduce Python overhead.
- No large-scale training capability.
- XOR evaluation uses the training truth table.
- No language generation capability.

## 17. Conclusion

Phase 03 establishes a reusable foundation
for automatic gradient calculation.

The parameter count remains unchanged, but
the model-development infrastructure improves.

## 18. Next Phase

Implement the first character-level language model
using next-character prediction, softmax,
and categorical cross-entropy.

## Learning Curve

![Learning Curve](loss.svg)

Generated directly from recorded experiment data.
