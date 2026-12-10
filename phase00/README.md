# Phase 00 - First Trainable Neuron

**Project Genesis v0.0.1**

[한국어 문서](README.ko.md) | [Project Home](../README.md)

## 1. Objective

Build a minimal trainable mathematical model
without external machine learning frameworks
or pretrained weights.

This experiment demonstrates how a model learns
a numerical relationship by minimizing prediction
error through gradient descent.

## 2. Model Specification

| Property | Value |
|---|---|
| Architecture | Linear regression |
| Trainable parameters | 2 |
| Weight | 1 |
| Bias | 1 |
| Hidden layers | 0 |
| Learning method | Supervised learning |
| Optimizer | Batch gradient descent |
| Loss function | Mean squared error |
| Learning rate | 0.03 |
| Epochs | 1000 |
| Device | CPU |
| External dependencies | None |

## 3. Architecture

~~~mermaid
flowchart LR
    X["Input x"] --> N["Linear neuron"]
    W["Weight w"] --> N
    B["Bias b"] --> N
    N --> P["Prediction"]
    P --> L["Loss"]
    T["Target"] --> L
    L --> G["Gradient descent"]
    G --> W
    G --> B
~~~

The prediction function is:

$$
\hat{y}=wx+b
$$

The weight and bias are the only trainable
parameters in this model.

## 4. Training Data

| Input | Target |
|---:|---:|
| 1 | 3 |
| 2 | 5 |
| 3 | 7 |
| 4 | 9 |
| 5 | 11 |

The underlying relationship is y = 2x + 1.

The correct parameter values are not directly
provided to the training algorithm.

Initial parameters:

- Weight: -0.5
- Bias: 0.2

Fixed initial values are used for reproducibility.

## 5. Loss Function

Mean squared error:

$$
L=\frac{1}{N}\sum_{i=1}^{N}(\hat{y}_i-y_i)^2
$$

The loss measures the average squared difference
between predicted and target values.

## 6. Gradient Calculation

Weight gradient:

$$
\frac{\partial L}{\partial w}
=\frac{2}{N}\sum_{i=1}^{N}x_i(\hat{y}_i-y_i)
$$

Bias gradient:

$$
\frac{\partial L}{\partial b}
=\frac{2}{N}\sum_{i=1}^{N}(\hat{y}_i-y_i)
$$

Both gradients are calculated manually without
automatic differentiation.

## 7. Gradient Descent

$$
w\leftarrow w-\eta\frac{\partial L}{\partial w}
$$

$$
b\leftarrow b-\eta\frac{\partial L}{\partial b}
$$

The learning rate is represented by eta.

The parameters are updated in the direction
opposite to the gradient.

## 8. Source Code Explanation

| Component | Responsibility |
|---|---|
| data | Training examples |
| w, b | Trainable parameters |
| predict() | Forward computation |
| loss | Prediction error |
| dw, db | Parameter gradients |
| learning_rate | Update step size |
| epochs | Training iterations |
| Training loop | Parameter optimization |
| Unseen data test | Extrapolation evaluation |

## 9. Execution

~~~bash
python3 phase00/genesis.py
~~~

No package installation is required.

## 10. Experimental Results

Experiment date: December 10, 2026.

### Parameter Changes

| Parameter | Initial | Trained |
|---|---:|---:|
| Weight | -0.500000 | 2.000001 |
| Bias | 0.200000 | 0.999996 |

### Training Loss

| Epoch | MSE |
|---:|---:|
| 0 | 81.39000000 |
| 100 | 0.00023635 |
| 200 | 0.00003076 |
| 300 | 0.00000400 |
| 400 | 0.00000052 |
| 500 | 0.00000007 |
| 600 | 0.00000001 |
| 700 | 0.00000000 |
| 800 | 0.00000000 |
| 900 | 0.00000000 |

Displayed zero values are caused by rounding
and do not imply mathematically exact zero loss.

### Unseen Input Evaluation

| Input | Expected | Predicted |
|---:|---:|---:|
| 6 | 13 | 13.000002 |
| 10 | 21 | 21.000007 |
| 50 | 101 | 101.000048 |
| 100 | 201 | 201.000100 |

See [result.txt](result.txt) for the reproduced
execution output.

## 11. Interpretation

The model successfully learned parameters close
to the underlying linear relationship.

It also produced approximately correct predictions
for inputs outside the training range.

This demonstrates learning and extrapolation
within a restricted linear hypothesis class.

## 12. Limitations

- Only linear relationships can be represented.
- No nonlinear activation function is implemented.
- No hidden layers are present.
- No model checkpoint is saved.
- No language generation capability exists.
- The experiment does not demonstrate general intelligence.

## 13. Conclusion

The first Genesis model demonstrates the
fundamental learning process using only
two trainable parameters and basic Python.

## 14. Next Phase

Introduce sigmoid activation, binary classification,
and the structural limitations of a single neuron.

## Learning Curve

![Learning Curve](loss.svg)

Generated directly from recorded experiment data.
