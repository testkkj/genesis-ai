# Phase 05 - Context-Aware Language Model

**Project Genesis v0.0.6**

[한국어](README.ko.md) |
[Project Home](../README.md) |
[Previous Phase](../phase04/README.md)

## 1. Objective

Extend the character-level language model
from one-character to two-character context.

Phase 04 predicts the next character using only
the immediately preceding character.

Phase 05 introduces a sparse trigram architecture
that distinguishes longer character contexts
while preserving the previous model as a fallback.

## 2. Model Specification

| Property | Value |
|---|---|
| Architecture | Sparse trigram |
| Tokenization | Character-level |
| Vocabulary size | 23 |
| Context length | 2 |
| Observed contexts | 75 |
| Frozen bigram parameters | 529 |
| New trainable parameters | 1725 |
| Total parameters | 2254 |
| Activation | Softmax |
| Training method | Context-wise gradient descent |
| Learning rate | 0.8 |
| Epochs | 200 |
| Prior smoothing strength | 2.0 |
| Training sentences | 12 |
| Validation sentences | 4 |
| Checkpoint | JSON |
| Device | CPU |
| External dependencies | None |

## 3. Improvements over Phase 04

| Feature | Phase 04 | Phase 05 |
|---|---|---|
| Architecture | Bigram | Sparse trigram |
| Context length | 1 | 2 |
| Parameters | 529 | 2254 |
| Newly trained parameters | 529 | 1725 |
| Context distinction | Limited | Improved |
| Unseen context fallback | Not applicable | Bigram |
| Validation loss | 1.25610692 | 0.62548597 |
| Validation perplexity | 3.511723 | 1.869154 |

## 4. Model Architecture

~~~mermaid
flowchart TD
    A["Two-character context"] --> B{"Known context?"}
    B -->|Yes| C["Trigram weight lookup"]
    B -->|No| D["Last character"]
    D --> E["Frozen bigram weights"]
    C --> F["Softmax"]
    E --> F
    F --> G["Next-character distribution"]
    G --> H["Weighted sampling"]
    H --> I["Append character"]
    I --> A
~~~

The model maintains two parameter groups.

1. The frozen weight matrix from Phase 04.
2. New context-specific trainable logit vectors.

For observed two-character contexts, the model
uses the new context-specific weights.

For unseen contexts, the model falls back to
the preceding one-character prediction model.

## 5. Parameter Calculation

A dense trigram model would require:

$$
V^3=23^3=12167
$$

The sparse model stores only the 75 contexts
observed in the training dataset.

New parameters:

$$
75\times23=1725
$$

Frozen bigram parameters:

$$
23\times23=529
$$

Total stored parameters:

$$
1725+529=2254
$$

Only the 1725 context-specific parameters
are updated during Phase 05 training.

The frozen bigram parameters remain unchanged.

## 6. Context Representation

Consider the contexts:

~~~text
th
sh
~~~

Both end with the character h.

The bigram model treats them identically
because it considers only the last character.

The trigram model assigns each observed
two-character context its own probability distribution.

Two newline characters are used to initialize
the context at the beginning of a sequence.

## 7. Dataset

The training and validation datasets are
identical to those used in Phase 04.

See [Phase 04 dataset](../phase04/README.md#6-training-dataset).

Keeping the dataset unchanged allows a controlled
comparison of context length and model architecture.

However, the validation sentences overlap
substantially with the training vocabulary
and phrase structures.

## 8. Initialization and Prior

Each observed context is initialized by copying
the bigram logits associated with its final character.

Let c denote a two-character context.

Let q(j|c) denote the probability assigned
to character j by the frozen bigram model.

This distribution provides a prior for
context-specific learning.

The model does not use external pretrained weights.

It reuses weights developed within Project Genesis.

## 9. Smoothed Target Distribution

Let C(c,j) be the observed count of character j
following context c.

The total count for context c is:

$$
N_c=\sum_j C(c,j)
$$

The smoothed target distribution is:

$$
r(j|c)=
\frac{C(c,j)+\alpha q(j|c)}
{N_c+\alpha}
$$

The smoothing strength is:

$$
\alpha=2
$$

This combines observed transition frequencies
with the bigram probability distribution.

Smoothing reduces excessive confidence in
contexts with very few observations.

## 10. Forward Computation

The trainable context-specific logits are
converted to probabilities using softmax.

$$
p(j|c)=
\frac{e^{z_{c,j}}}
{\sum_k e^{z_{c,k}}}
$$

The implementation subtracts the maximum logit
before exponentiation for numerical stability.

## 11. Training Objective

For each observed context, training minimizes
cross-entropy against the smoothed target.

$$
L_c=-\sum_j r(j|c)\log p(j|c)
$$

The gradient is:

$$
\frac{\partial L_c}{\partial z_{c,j}}
=p(j|c)-r(j|c)
$$

The parameter update is:

$$
z_{c,j}\leftarrow z_{c,j}
-\eta[p(j|c)-r(j|c)]
$$

Each context-specific vector is updated independently.

The frozen bigram model is not optimized.

Unlike an embedding-based neural network,
this architecture does not share trainable
representations across different contexts.

## 12. Backoff Mechanism

The prediction rule is:

$$
P(j|c)=
\begin{cases}
p(j|c), & c\in S\\
q(j|c), & c\notin S
\end{cases}
$$

Here, S is the set of contexts observed
during training.

For an unseen context consisting of known
vocabulary characters, the model uses
the bigram distribution for its final character.

The original experiment verifies this behavior.

This mechanism does not support arbitrary
out-of-vocabulary characters.

## 13. Evaluation Metrics

Evaluation uses the original target characters,
not the smoothed training target distribution.

Average negative log-likelihood:

$$
L=-\frac{1}{N}\sum_{n=1}^{N}
\log P(t_n|c_n)
$$

Perplexity:

$$
\operatorname{PPL}=e^L
$$

The relative validation loss reduction is:

$$
R=1-\frac{L_{\mathrm{trigram}}}
{L_{\mathrm{bigram}}}
$$

## 14. Experimental Results

| Metric | Bigram | Trigram |
|---|---:|---:|
| Training loss | 1.25106945 | 0.62157944 |
| Validation loss | 1.25610692 | 0.62548597 |
| Validation perplexity | 3.511723 | 1.869154 |

Relative validation loss reduction: **50.20%**.

### Training Progress

| Epoch | Training loss | Validation loss |
|---:|---:|---:|
| 20 | 0.66351390 | 0.67151676 |
| 40 | 0.63713832 | 0.64460070 |
| 60 | 0.62950643 | 0.63561951 |
| 80 | 0.62617205 | 0.63133921 |
| 100 | 0.62440594 | 0.62902583 |
| 120 | 0.62334854 | 0.62766103 |
| 140 | 0.62265977 | 0.62679362 |
| 160 | 0.62218322 | 0.62620758 |
| 180 | 0.62183824 | 0.62579205 |
| 200 | 0.62157944 | 0.62548597 |

The full original experiment is preserved
in [result.txt](result.txt).

The improvement applies to this specific
character-prediction experiment.

It does not imply a 50.20% increase
in general intelligence.

## 15. Context Distinction

Observed next-character probabilities:

| Context | Prediction | Probability |
|---|---|---:|
| th | e | 98.50% |
| th | Space | 1.30% |
| sh | Space | 55.56% |
| sh | e | 43.80% |
| ca | t | 78.38% |
| ea | Period | 56.86% |

The different distributions for th and sh
demonstrate that the model distinguishes
contexts sharing the same final character.

## 16. Text Generation

Example from the original trigram experiment:

~~~text
the sky.
the rug skesun.
the cathe sees on t sun the sun in a fishe ree.
a bird sun.
~~~

The model generates recognizable words
more frequently than the preceding bigram model.

Nevertheless, grammatical errors and
incoherent sequences remain common.

Text generation is statistical sampling,
not evidence of semantic understanding.

## 17. Model Persistence

The checkpoint is stored in:

[genesis_model.json](genesis_model.json)

| Field | Description |
|---|---|
| version | Model version |
| architecture | Sparse trigram identifier |
| context_length | Context length |
| vocab | Character vocabulary |
| base | Frozen bigram weight matrix |
| weights | Context-specific logit vectors |

The checkpoint contains both parameter groups,
allowing inference without loading the separate
Phase 04 checkpoint.

Training requires the Phase 04 checkpoint.

## 18. Verification

The original experiment reports:

| Test | Result |
|---|---|
| Context learning | PASS |
| Context distinction | PASS |
| Unseen context backoff | PASS |
| Model save | PASS |
| Model reload | PASS |

Independent inference was also demonstrated.

## 19. Source Code

See [genesis.py](genesis.py).

| Component | Responsibility |
|---|---|
| ContextModel | Prediction and generation |
| softmax() | Probability normalization |
| samples() | Context-target extraction |
| build_counts() | Transition statistics |
| evaluate() | Negative log-likelihood |
| train() | Context-specific optimization |
| save() | Checkpoint serialization |
| load() | Checkpoint restoration |

## 20. Reproduction

From the repository root:

~~~bash
cd phase05
python3 genesis.py train
~~~

The Phase 04 checkpoint must be available.

Independent inference:

~~~bash
python3 genesis.py generate "the "
~~~

Training regenerates the Phase 05 checkpoint.

Only the Python standard library is required.

## 21. Limitations

- Context length is limited to two characters.
- Context vectors are learned independently.
- No learned embeddings are implemented.
- No hidden layers or attention are implemented.
- Unseen contexts fall back to one-character prediction.
- Arbitrary out-of-vocabulary inputs are unsupported.
- Training and validation datasets are extremely small.
- The validation dataset contains familiar vocabulary.
- General language understanding has not been established.
- The architecture is not a Transformer.

## 22. Conclusion

Phase 05 expands the Genesis language model
to 2254 stored parameters, including 1725
new trainable parameters.

The model achieves substantially lower
character-prediction loss on the same
small validation dataset.

Sparse context storage and backoff provide
a simple way to extend the previous model
without allocating a dense trigram matrix.

## 23. Next Phase

Introduce learned character embeddings and
shared neural transformations.

The next architectural goal is to move beyond
independently trained context lookup tables
toward distributed representations.

## Learning Curve

![Learning Curve](loss.svg)

Generated directly from recorded experiment data.
