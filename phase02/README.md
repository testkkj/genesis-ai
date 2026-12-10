# Phase 02 - Multilayer Neural Network

**Project Genesis v0.0.3**

[한국어](README.ko.md) |
[Project Home](../README.md) |
[Previous Phase](../phase01/README.md)

## 1. Objective

Implement a multilayer neural network capable of
learning XOR, which cannot be represented correctly
by the single sigmoid neuron in Phase 01.

Implement forward propagation, backpropagation,
and gradient descent without external frameworks.

## 2. Model Specification

| Property | Value |
|---|---|
| Architecture | Multilayer perceptron |
| Input neurons | 2 |
| Hidden neurons | 2 |
| Output neurons | 1 |
| Trainable parameters | 9 |
| Activation | Sigmoid |
| Loss | Binary cross-entropy |
| Optimizer | Batch gradient descent |
| Learning rate | 1.0 |
| Epochs | 10000 |
| Random seed | 42 |
| Device | CPU |
| External dependencies | None |

## 3. Architecture

~~~mermaid
flowchart LR
    X1["Input x1"] --> H1["Hidden neuron 1"]
    X1 --> H2["Hidden neuron 2"]
    X2["Input x2"] --> H1
    X2 --> H2
    H1 --> O["Output neuron"]
    H2 --> O
    O --> P["Probability"]
~~~

Each hidden neuron has two weights and one bias.
The output neuron also has two weights and one bias.

$$
(2\times2+2)+(2\times1+1)=9
$$

## 4. Forward Propagation

The hidden layer performs a nonlinear transformation.

$$
z_j=\sum_{i=1}^{2}W_{ji}x_i+b_j
$$

$$
h_j=\sigma(z_j)
$$

The output neuron combines the hidden representations.

$$
z_o=v_1h_1+v_2h_2+c
$$

$$
p=\sigma(z_o)
$$

The sigmoid activation is defined as:

$$
\sigma(z)=\frac{1}{1+e^{-z}}
$$

## 5. Training Dataset

| x1 | x2 | XOR |
|---:|---:|---:|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

## 6. Loss Function

Binary cross-entropy:

$$
L=-\frac{1}{N}\sum_{i=1}^{N}
[y_i\log(p_i)+(1-y_i)\log(1-p_i)]
$$

## 7. Manual Backpropagation

Backpropagation uses the chain rule to calculate
how each parameter contributes to prediction error.

For one training example, the output error is:

$$
\delta_o=p-y
$$

Output weight gradients:

$$
\frac{\partial \ell}{\partial v_j}
=\delta_o h_j
$$

Output bias gradient:

$$
\frac{\partial \ell}{\partial c}
=\delta_o
$$

The error propagated to hidden neuron j is:

$$
\delta_j=\delta_o v_jh_j(1-h_j)
$$

Hidden layer gradients:

$$
\frac{\partial \ell}{\partial W_{ji}}
=\delta_jx_i
$$

$$
\frac{\partial \ell}{\partial b_j}
=\delta_j
$$

Gradients are averaged over the training examples
before updating the parameters.

$$
\theta\leftarrow\theta-\eta\nabla_\theta L
$$

No automatic differentiation library is used.

## 8. Why Hidden Layers Matter

A single sigmoid neuron produces a linear
classification boundary.

Hidden neurons transform the original input into
a new nonlinear feature representation.

The output neuron combines these features,
allowing the network to represent XOR.

## 9. Experimental Results

| Measurement | Result |
|---|---:|
| Parameters | 9 |
| Initial loss | 0.71062633 |
| Loss at epoch 9000 | 0.00109638 |
| Initial accuracy | 50% |
| Final accuracy | 100% |

Final XOR predictions from the development experiment:

| Input | Target | Probability |
|---|---:|---:|
| 0, 0 | 0 | 0.001142 |
| 0, 1 | 1 | 0.999121 |
| 1, 0 | 1 | 0.999125 |
| 1, 1 | 0 | 0.001021 |

These results demonstrate successful fitting of
the four XOR truth-table examples.

See [result.txt](result.txt) for reproduced output.

## 10. Comparison with Previous Models

| Phase | Architecture | Parameters | XOR accuracy |
|---|---|---:|---:|
| 00 | Linear regression | 2 | Not evaluated |
| 01 | Single sigmoid neuron | 3 | 50% |
| 02 | Multilayer perceptron | 9 | 100% |

## 11. Source Code

See [genesis.py](genesis.py).

| Component | Responsibility |
|---|---|
| Parameters | Hidden and output weights and biases |
| Sigmoid | Nonlinear activation |
| Forward propagation | Generate predictions |
| Cross-entropy | Evaluate prediction error |
| Backpropagation | Compute parameter gradients |
| Gradient descent | Update parameters |
| Evaluation | Verify XOR predictions |

## 12. Reproduction

~~~bash
python3 phase02/genesis.py
~~~

Only the Python standard library is required.

## 13. Limitations

- Training uses only four Boolean examples.
- Accuracy is measured on the training truth table.
- Generalization to unseen tasks is not established.
- Backpropagation is specific to this architecture.
- There is no general automatic differentiation engine.
- No language understanding or generation is implemented.

## 14. Conclusion

Adding two hidden neurons and increasing the
parameter count from three to nine enables
successful XOR classification.

This demonstrates the importance of nonlinear
feature transformations in neural networks.

## 15. Next Phase

Implement a general-purpose scalar automatic
differentiation engine and reusable neural
network components.

## Learning Curve

![Learning Curve](loss.svg)

Generated directly from recorded experiment data.
