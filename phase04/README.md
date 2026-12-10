# Phase 04 - First Character Language Model

**Project Genesis v0.0.5**

[한국어](README.ko.md) |
[Project Home](../README.md) |
[Previous Phase](../phase03/README.md)

## 1. Objective

Develop the first language model in Project Genesis.

Previous models learned numerical relationships
and Boolean classification.

This phase introduces next-character prediction
and autoregressive text generation.

The implementation uses no pretrained weights
or external machine learning frameworks.

## 2. Model Specification

| Property | Value |
|---|---|
| Architecture | Neural bigram |
| Tokenization | Character-level |
| Vocabulary size | 23 |
| Context length | 1 |
| Weight matrix | 23 x 23 |
| Trainable parameters | 529 |
| Bias parameters | None |
| Activation | Softmax |
| Loss | Categorical cross-entropy |
| Optimizer | Batch gradient descent |
| Learning rate | 5.0 |
| Epochs | 1000 |
| Training sentences | 12 |
| Validation sentences | 4 |
| Training transitions | 270 |
| Checkpoint format | JSON |
| Device | CPU |
| External dependencies | None |

## 3. Improvements over Phase 03

| Feature | Phase 03 | Phase 04 |
|---|---|---|
| Task | XOR classification | Language modeling |
| Parameters | 9 | 529 |
| Output | Binary probability | Token distribution |
| Activation | Sigmoid | Softmax |
| Loss | Binary cross-entropy | Categorical cross-entropy |
| Input | Numerical vector | Character |
| Text generation | No | Yes |

Phase 04 uses directly calculated gradients
rather than the Phase 03 scalar autograd engine.

The architecture is designed specifically
for character-level next-token prediction.

## 4. Architecture

~~~mermaid
flowchart LR
    A["Input character"] --> B["Character ID"]
    B --> C["Weight matrix row"]
    C --> D["23 logits"]
    D --> E["Softmax"]
    E --> F["Probability distribution"]
    F --> G["Sample next character"]
    G --> A
~~~

The model stores a square trainable weight matrix.

$$
W\in\mathbb{R}^{V\times V}
$$

With vocabulary size V = 23:

$$
23\times23=529
$$

Each row represents the predicted next-character
logits for a specific input character.

The architecture is equivalent to a linear
one-hot input model without bias.

## 5. Character Tokenization

Each character is assigned a unique integer ID.

For example:

~~~text
the
~~~

The model processes this sequence through
individual character transitions.

~~~text
t -> h
h -> e
~~~

Newline characters are used as sequence boundaries.

Unlike modern subword tokenizers, this tokenizer
operates on individual characters.

## 6. Training Dataset

The training dataset contains twelve sentences.

~~~text
the cat sits on the mat.
the dog sits on the rug.
the cat likes milk.
the dog likes food.
a bird sits on a tree.
a fish swims in the sea.
the sun is in the sky.
the moon is in the sky.
the cat sees a bird.
the dog sees a cat.
a bird likes the sun.
a fish likes the sea.
~~~

The validation dataset contains four sentences.

~~~text
the cat sits on the rug.
the dog likes milk.
a bird sees a cat.
the moon is in the sea.
~~~

The validation sentences are different from
the training sentences, but their vocabulary
and phrase structures overlap substantially.

## 7. Forward Computation

For an input character with index i,
the model selects row i from the weight matrix.

$$
z=W_{i,:}
$$

The resulting vector contains one logit
for every possible next character.

Softmax converts these logits into probabilities.

$$
p_j=\frac{e^{z_j}}{\sum_{k=1}^{V}e^{z_k}}
$$

The probabilities sum to one.

$$
\sum_{j=1}^{V}p_j=1
$$

For numerical stability, the implementation
subtracts the maximum logit before exponentiation.

$$
p_j=\frac{e^{z_j-m}}{\sum_k e^{z_k-m}}
$$

where:

$$
m=\max_k z_k
$$

## 8. Cross-Entropy Loss

The loss for one target character t is:

$$
\ell=-\log(p_t)
$$

Average loss across N transitions:

$$
L=-\frac{1}{N}\sum_{n=1}^{N}\log p_{t_n}
$$

The model is optimized to assign higher
probabilities to observed next characters.

## 9. Gradient Calculation

Combining softmax with categorical cross-entropy
gives the following logit gradient:

$$
\frac{\partial \ell}{\partial z_j}=p_j-y_j
$$

Here, y is the one-hot target distribution.

For a given input character i, let C represent
the observed character transition counts.

Define the total number of transitions from i:

$$
C_i=\sum_j C_{ij}
$$

The aggregate weight gradient is:

$$
\frac{\partial L}{\partial W_{ij}}
=\frac{C_i p_{ij}-C_{ij}}{N}
$$

Parameters are updated using gradient descent.

$$
W_{ij}\leftarrow W_{ij}
-\eta\frac{\partial L}{\partial W_{ij}}
$$

Aggregating transition counts avoids repeatedly
computing identical context predictions.

## 10. Autoregressive Generation

~~~mermaid
flowchart TD
    A["Initial prompt"] --> B["Read last character"]
    B --> C["Predict next-character distribution"]
    C --> D["Random weighted sampling"]
    D --> E["Append generated character"]
    E --> B
~~~

The generated character becomes the next input.

Repeating this process produces text.

Sampling introduces variation between
different random seeds.

The model does not plan sentences or
maintain a semantic representation.

## 11. Experimental Results

| Measurement | Initial | Trained |
|---|---:|---:|
| Training loss | 3.13766314 | 1.25106945 |
| Validation loss | 3.13765588 | 1.25610692 |

Final validation perplexity:

$$
\operatorname{PPL}=e^L=3.511723
$$

Perplexity measures the exponentiated average
negative log probability of the target characters.

Lower perplexity indicates improved prediction
on the evaluated dataset.

Example learned transition:

| Context | Next character | Probability |
|---|---|---:|
| h | e | 87.93% |
| h | Space | 11.45% |

This demonstrates that the model learned
character transition patterns from the dataset.

The full experimental output is preserved in
[result.txt](result.txt).

## 12. Generated Text

An example from the development experiment:

~~~text
the sin mis litheea tsky.
~~~

The model reproduces some familiar character
combinations but does not reliably produce
grammatically correct sentences.

This is consistent with its one-character
context limitation.

## 13. Model Persistence

The trained model is stored in:

[genesis_model.json](genesis_model.json)

The checkpoint contains:

| Field | Description |
|---|---|
| version | Model version |
| architecture | Architecture identifier |
| vocab | Character vocabulary |
| weights | Learned weight matrix |

The trained checkpoint can be used for inference
without repeating the training process.

## 14. Source Code

See [genesis.py](genesis.py).

| Component | Responsibility |
|---|---|
| Training dataset | Character sequences |
| Vocabulary | Character-to-index mapping |
| Weight matrix | Trainable transition logits |
| Softmax | Probability normalization |
| Transition counts | Training statistics |
| Cross-entropy | Loss evaluation |
| Gradient calculation | Parameter optimization |
| Sampling | Autoregressive generation |
| Checkpoint | Model serialization |

## 15. Reproduction

Train the model:

~~~bash
cd phase04
python3 genesis.py train
~~~

Generate text using the saved checkpoint:

~~~bash
python3 genesis.py generate "the "
~~~

Training regenerates the checkpoint.

Only the Python standard library is required.

## 16. Limitations

- The model uses only one preceding character.
- It cannot distinguish longer contexts.
- No learned embeddings are implemented.
- No hidden neural network layers are present.
- No attention mechanism is implemented.
- Training and validation datasets are extremely small.
- Validation phrases overlap with training phrases.
- Low perplexity on this dataset does not establish
  general language modeling capability.
- Text generation does not demonstrate semantic understanding.
- Gradient computation is specific to the bigram architecture.

## 17. Conclusion

Phase 04 establishes the first trainable
character-level language model in Project Genesis.

The model learns statistical character transitions,
generates text, and supports independent inference
from a saved checkpoint.

## 18. Next Phase

Extend the context length from one character
to two characters using a sparse trigram model.

Preserve the bigram model as a fallback
for previously unseen contexts.

## Learning Curve

![Learning Curve](loss.svg)

Generated directly from recorded experiment data.
