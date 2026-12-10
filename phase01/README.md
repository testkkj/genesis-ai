# Phase 01 - Binary Classification

**Project Genesis v0.0.2**

[한국어 문서](README.ko.md) |
[Project Home](../README.md) |
[Previous Phase](../phase00/README.md)

## 1. Objective

Extend the linear model introduced in Phase 00
into a binary classifier using sigmoid activation.

This experiment investigates both the capabilities
and structural limitations of a single artificial neuron.

## 2. Model Specification

| Property | Value |
|---|---|
| Architecture | Single sigmoid neuron |
| Input dimensions | 2 |
| Output dimensions | 1 |
| Trainable weights | 2 |
| Trainable biases | 1 |
| Total parameters | 3 |
| Hidden layers | 0 |
| Activation function | Sigmoid |
| Loss function | Binary cross-entropy |
| Learning method | Supervised learning |
| Optimizer | Gradient descent |
| Device | CPU |
| External dependencies | None |

## 3. Improvements over Phase 00

| Feature | Phase 00 | Phase 01 |
|---|---|---|
| Inputs | 1 | 2 |
| Parameters | 2 | 3 |
| Output | Real number | Probability |
| Activation | Linear | Sigmoid |
| Loss | MSE | Binary cross-entropy |
| Task | Regression | Classification |

## 4. Architecture

~~~mermaid
flowchart LR
    X1["Input x1"] --> W1["Weight w1"]
    X2["Input x2"] --> W2["Weight w2"]
    W1 --> Z["Weighted sum"]
    W2 --> Z
    B["Bias b"] --> Z
    Z --> S["Sigmoid"]
    S --> P["Probability"]
    P --> C["Binary classification"]
    P --> L["Cross-entropy"]
    T["Target"] --> L
    L --> G["Gradient descent"]
    G --> W1
    G --> W2
    G --> B
~~~

The weighted sum is:

$$
z=w_1x_1+w_2x_2+b
$$

The model contains three trainable parameters.

## 5. Sigmoid Activation

$$
\sigma(z)=\frac{1}{1+e^{-z}}
$$

The sigmoid function maps a real-valued input
to a probability between zero and one.

$$
p=\sigma(z)
$$

Its derivative is:

$$
\sigma'(z)=\sigma(z)(1-\sigma(z))
$$

A probability threshold of 0.5 can be used
to convert the output into a binary prediction.

## 6. Training Dataset

The model is evaluated using three Boolean functions.

| x1 | x2 | AND | OR | XOR |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0 |
| 0 | 1 | 0 | 1 | 1 |
| 1 | 0 | 0 | 1 | 1 |
| 1 | 1 | 1 | 1 | 0 |

Each function represents a separate learning task.

## 7. Binary Cross-Entropy

$$
L=-\frac{1}{N}\sum_{i=1}^{N}
[y_i\log(p_i)+(1-y_i)\log(1-p_i)]
$$

The loss penalizes incorrect probability predictions.

Confident but incorrect predictions receive
a larger penalty.

## 8. Gradient Calculation

Combining sigmoid activation with binary
cross-entropy gives the following logit gradient:

$$
\frac{\partial \ell}{\partial z}=p-y
$$

The parameter gradients for a batch are:

$$
\frac{\partial L}{\partial w_j}
=\frac{1}{N}\sum_{i=1}^{N}
(p_i-y_i)x_{ij}
$$

$$
\frac{\partial L}{\partial b}
=\frac{1}{N}\sum_{i=1}^{N}(p_i-y_i)
$$

Parameters are updated through gradient descent:

$$
\theta\leftarrow\theta-\eta\nabla_\theta L
$$

## 9. Experimental Results

Results from the preceding development experiment:

| Task | Accuracy | Interpretation |
|---|---:|---|
| AND | 100% | Successfully classified |
| OR | 100% | Successfully classified |
| XOR | 50% | Structural limitation |

The XOR loss converged approximately to:

$$
L=0.69314718
$$

This is approximately the binary cross-entropy
obtained by predicting probability 0.5 for
every example in a balanced binary dataset.

The reproduced execution output, including
the exact training settings and predictions
reported by the program, is preserved in
[result.txt](result.txt).

## 10. Why XOR Cannot Be Solved

A single sigmoid neuron has a linear decision boundary:

$$
w_1x_1+w_2x_2+b=0
$$

AND and OR are linearly separable.

XOR is not linearly separable.

For XOR, the inputs (0,1) and (1,0) must belong
to the positive class, while (0,0) and (1,1)
must belong to the negative class.

No single straight line can separate those
two classes.

The failure is therefore not merely a matter
of increasing the number of training iterations.

The model architecture itself must change.

## 11. Source Code

See [genesis.py](genesis.py).

The main implementation concepts are:

| Component | Responsibility |
|---|---|
| Input vectors | Represent Boolean inputs |
| Weights and bias | Trainable parameters |
| Weighted sum | Compute the logit |
| Sigmoid | Convert logits into probabilities |
| Binary cross-entropy | Measure prediction error |
| Gradient calculation | Determine parameter updates |
| Training loop | Optimize parameters |
| Evaluation | Compare predictions with labels |

## 12. Reproduction

Run from the repository root:

~~~bash
python3 phase01/genesis.py
~~~

No external package installation is required.

## 13. Limitations

- Only a linear decision boundary is available.
- There are no hidden layers.
- XOR cannot be represented correctly.
- Evaluation uses the Boolean truth tables.
- The experiment does not demonstrate generalization
  to arbitrary classification tasks.
- No language generation capability exists.

## 14. Conclusion

Nonlinear activation enables probabilistic binary
classification, but a single sigmoid neuron
still has a linear decision boundary.

The XOR experiment establishes the need for
a multilayer architecture.

## 15. Next Phase

Introduce hidden neurons, nonlinear feature
transformations, and manual backpropagation
to solve XOR.

## Learning Curve

![Learning Curve](loss.svg)

Generated directly from recorded experiment data.
