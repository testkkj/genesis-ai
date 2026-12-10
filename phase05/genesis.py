# Copyright (c) 2026 testkkj
# SPDX-License-Identifier: AGPL-3.0-only

# Project Genesis v0.0.6
# Sparse Trigram Language Model
# Context Length: 2
# Pure Python - Standard Library Only

import math
import random
import json
import sys
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "genesis_model.json"

# ========================================
# 1. Dataset
# ========================================

train_data = [
    "the cat sits on the mat.",
    "the dog sits on the rug.",
    "the cat likes milk.",
    "the dog likes food.",
    "a bird sits on a tree.",
    "a fish swims in the sea.",
    "the sun is in the sky.",
    "the moon is in the sky.",
    "the cat sees a bird.",
    "the dog sees a cat.",
    "a bird likes the sun.",
    "a fish likes the sea."
]

validation_data = [
    "the cat sits on the rug.",
    "the dog likes milk.",
    "a bird sees a cat.",
    "the moon is in the sea."
]

# ========================================
# 2. Softmax
# ========================================

def softmax(values):

    maximum = max(values)

    exps = [
        math.exp(v - maximum)
        for v in values
    ]

    total = sum(exps)

    return [
        v / total for v in exps
    ]


# ========================================
# 3. Context language model
# ========================================

class ContextModel:

    def __init__(self, vocab, base, weights):

        self.vocab = vocab

        self.stoi = {
            c: i for i, c in enumerate(vocab)
        }

        self.base = base
        self.weights = weights

    def parameters(self):

        return (
            sum(map(len, self.base))
            + sum(map(len, self.weights.values()))
        )

    def predict(self, context, use_context=True):

        context = ("\n\n" + context)[-2:]

        if use_context and context in self.weights:

            return softmax(
                self.weights[context]
            )

        # Backoff to Phase 04 model

        return softmax(
            self.base[self.stoi[context[-1]]]
        )

    def generate(
        self,
        prompt="",
        length=150,
        seed=42,
        use_context=True
    ):

        rng = random.Random(seed)

        text = "\n\n" + prompt

        for _ in range(length):

            probabilities = self.predict(
                text[-2:],
                use_context
            )

            token = rng.choices(
                self.vocab,
                weights=probabilities,
                k=1
            )[0]

            text += token

        return text[2:]

    def save(self):

        checkpoint = {
            "version": "0.0.6",
            "architecture": "sparse_trigram",
            "context_length": 2,
            "vocab": self.vocab,
            "base": self.base,
            "weights": self.weights
        }

        with MODEL.open("w") as f:

            json.dump(
                checkpoint,
                f,
                indent=2
            )

    @classmethod
    def load(cls):

        with MODEL.open() as f:

            checkpoint = json.load(f)

        return cls(
            checkpoint["vocab"],
            checkpoint["base"],
            checkpoint["weights"]
        )


# ========================================
# 4. Context training samples
# ========================================

def samples(lines):

    for line in lines:

        text = "\n\n" + line + "\n"

        for i in range(2, len(text)):

            yield text[i-2:i], text[i]


def build_counts(lines):

    counts = {}

    for context, target in samples(lines):

        counts.setdefault(
            context,
            Counter()
        )[target] += 1

    return counts


# ========================================
# 5. Cross entropy evaluation
# ========================================

def evaluate(model, lines, use_context=True):

    loss = 0.0
    total = 0

    for context, target in samples(lines):

        probabilities = model.predict(
            context,
            use_context
        )

        p = probabilities[
            model.stoi[target]
        ]

        loss -= math.log(max(p, 1e-300))

        total += 1

    return loss / total


# ========================================
# 6. Training
# ========================================

def train():

    print("===== PROJECT GENESIS v0.0.6 =====")

    previous = (
        ROOT.parent
        / "phase04"
        / "genesis_model.json"
    )

    with previous.open() as f:

        checkpoint = json.load(f)

    vocab = checkpoint["vocab"]
    base = checkpoint["weights"]

    counts = build_counts(train_data)

    weights = {
        context: base[
            vocab.index(context[-1])
        ].copy()

        for context in counts
    }

    model = ContextModel(
        vocab,
        base,
        weights
    )

    priors = {
        context: model.predict(
            context,
            use_context=False
        )

        for context in counts
    }

    print("\n===== MODEL CONFIG =====")

    print(f"Vocabulary: {len(vocab)}")
    print(f"Observed contexts: {len(counts)}")
    print(f"Base parameters: {len(vocab)**2}")
    print(f"New parameters: {len(counts)*len(vocab)}")
    print(f"Total parameters: {model.parameters()}")
    print("Context length: 2")

    base_train = evaluate(
        model,
        train_data,
        False
    )

    base_val = evaluate(
        model,
        validation_data,
        False
    )

    print("\n===== BASELINE: PHASE 04 =====")

    print(f"Train loss: {base_train:.8f}")
    print(f"Validation loss: {base_val:.8f}")

    # Training settings

    learning_rate = 0.8
    epochs = 200
    smoothing = 2.0

    print("\n===== CONTEXT TRAINING =====")

    for epoch in range(1, epochs + 1):

        for context, row in counts.items():

            probabilities = model.predict(
                context
            )

            n = sum(row.values())

            for j, char in enumerate(vocab):

                target_probability = (
                    row[char]
                    + smoothing * priors[context][j]
                ) / (n + smoothing)

                gradient = (
                    probabilities[j]
                    - target_probability
                )

                model.weights[context][j] -= (
                    learning_rate * gradient
                )

        if epoch % 20 == 0:

            train_loss = evaluate(
                model,
                train_data
            )

            val_loss = evaluate(
                model,
                validation_data
            )

            print(
                f"Epoch {epoch:3d} | "
                f"Train: {train_loss:.8f} | "
                f"Validation: {val_loss:.8f}"
            )

    final_train = evaluate(
        model,
        train_data
    )

    final_val = evaluate(
        model,
        validation_data
    )

    print("\n===== FINAL COMPARISON =====")

    print(f"Bigram train:    {base_train:.8f}")
    print(f"Trigram train:   {final_train:.8f}")
    print(f"Bigram val:      {base_val:.8f}")
    print(f"Trigram val:     {final_val:.8f}")

    improvement = (
        1 - final_val / base_val
    ) * 100

    print(f"Improvement: {improvement:.2f}%")
    print(f"Perplexity: {math.exp(final_val):.6f}")

    assert final_val < base_val

    print("CONTEXT LEARNING: PASS")

    # Context discrimination test

    print("\n===== CONTEXT TEST =====")

    for context in ["th", "sh", "ca", "ea"]:

        probabilities = model.predict(
            context
        )

        ranked = sorted(
            zip(vocab, probabilities),
            key=lambda x: x[1],
            reverse=True
        )

        print(f"\nContext: {repr(context)}")

        for char, p in ranked[:3]:

            print(
                f"  {repr(char)}: "
                f"{p * 100:.2f}%"
            )

    assert model.predict("th") != model.predict("sh")

    print("\nCONTEXT DISTINCTION: PASS")

    # Unknown context backoff test

    unknown = next(
        a + b
        for a in vocab
        for b in vocab
        if a + b not in model.weights
    )

    assert (
        model.predict(unknown)
        == model.predict(unknown, False)
    )

    print(f"Unseen context: {repr(unknown)}")
    print("BACKOFF TEST: PASS")

    # Generation comparison

    print("\n===== BIGRAM GENERATION =====")

    print(
        model.generate(
            prompt="the ",
            use_context=False
        )
    )

    print("\n===== TRIGRAM GENERATION =====")

    for seed in range(3):

        print(f"\n--- Sample {seed+1} ---")

        print(
            model.generate(
                prompt="the ",
                seed=seed
            )
        )

    # Save and reload

    model.save()

    loaded = ContextModel.load()

    assert (
        model.generate()
        == loaded.generate()
    )

    assert loaded.parameters() == model.parameters()

    print("\nMODEL SAVE: PASS")
    print("MODEL RELOAD: PASS")
    print("ALL TESTS PASSED")


# ========================================
# 7. Independent inference
# ========================================

if __name__ == "__main__":

    mode = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "train"
    )

    if mode == "train":

        train()

    elif mode == "generate":

        model = ContextModel.load()

        prompt = (
            sys.argv[2]
            if len(sys.argv) > 2
            else ""
        )

        print("===== GENESIS INFERENCE =====")
        print(f"Parameters: {model.parameters()}")
        print("Context length: 2")
        print("Training: NOT REQUIRED")

        print(model.generate(prompt))

    else:

        raise SystemExit("Unknown mode")
