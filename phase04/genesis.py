# Copyright (c) 2026 testkkj
# SPDX-License-Identifier: AGPL-3.0-only

# Project Genesis v0.0.5
# Neural Character Bigram Language Model
# Pure Python - No External Libraries

import math
import random
import json
import sys

# ========================================
# 1. Training and validation data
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
# 3. Character tokenizer
# ========================================

class Tokenizer:

    def __init__(self, chars):

        self.chars = chars

        self.stoi = {
            c: i
            for i, c in enumerate(chars)
        }

    def encode(self, text):

        return [
            self.stoi[c] for c in text
        ]

    def decode(self, tokens):

        return "".join(
            self.chars[i]
            for i in tokens
        )


# ========================================
# 4. Language model
# ========================================

class BigramModel:

    def __init__(self, chars, seed=42):

        self.tokenizer = Tokenizer(chars)

        self.vocab_size = len(chars)

        rng = random.Random(seed)

        self.weights = [
            [
                rng.uniform(-0.01, 0.01)
                for _ in chars
            ]
            for _ in chars
        ]

    def parameters(self):

        return self.vocab_size ** 2

    def predict(self, token):

        return softmax(
            self.weights[token]
        )

    def generate(
        self,
        prompt="",
        length=80,
        seed=42
    ):

        rng = random.Random(seed)

        tokens = self.tokenizer.encode(
            "\n" + prompt
        )

        for _ in range(length):

            probabilities = self.predict(
                tokens[-1]
            )

            next_token = rng.choices(
                range(self.vocab_size),
                weights=probabilities,
                k=1
            )[0]

            tokens.append(next_token)

        return self.tokenizer.decode(
            tokens[1:]
        )

    def save(self, filename):

        checkpoint = {
            "version": "0.0.5",
            "architecture": "neural_bigram",
            "vocab": self.tokenizer.chars,
            "weights": self.weights
        }

        with open(filename, "w") as f:

            json.dump(
                checkpoint,
                f,
                indent=2
            )

    @classmethod
    def load(cls, filename):

        with open(filename) as f:
            checkpoint = json.load(f)

        model = cls(checkpoint["vocab"])

        model.weights = checkpoint["weights"]

        return model


# ========================================
# 5. Build training token pairs
# ========================================

def build_counts(lines, model):

    v = model.vocab_size

    counts = [
        [0] * v for _ in range(v)
    ]

    for line in lines:

        tokens = model.tokenizer.encode(
            "\n" + line + "\n"
        )

        for x, target in zip(
            tokens,
            tokens[1:]
        ):

            counts[x][target] += 1

    return counts


# ========================================
# 6. Cross entropy loss
# ========================================

def evaluate(model, counts):

    loss = 0.0
    total = 0

    for x, row in enumerate(counts):

        probabilities = model.predict(x)

        for target, count in enumerate(row):

            if count:

                p = max(
                    probabilities[target],
                    1e-300
                )

                loss -= count * math.log(p)
                total += count

    return loss / total


# ========================================
# 7. Training
# ========================================

def train():

    print("===== PROJECT GENESIS v0.0.5 =====")

    chars = sorted(
        set("\n" + "".join(train_data))
    )

    model = BigramModel(chars)

    train_counts = build_counts(
        train_data,
        model
    )

    validation_counts = build_counts(
        validation_data,
        model
    )

    total_tokens = sum(
        map(sum, train_counts)
    )

    print("\n===== MODEL CONFIG =====")

    print(f"Vocabulary: {len(chars)}")
    print(f"Characters: {repr(''.join(chars))}")
    print(f"Parameters: {model.parameters()}")
    print(f"Training tokens: {total_tokens}")
    print("Context length: 1")

    # Verify tokenizer

    test = train_data[0]

    assert model.tokenizer.decode(
        model.tokenizer.encode(test)
    ) == test

    print("TOKENIZER TEST: PASS")

    # Initial losses

    initial_train = evaluate(
        model,
        train_counts
    )

    initial_validation = evaluate(
        model,
        validation_counts
    )

    print("\n===== BEFORE TRAINING =====")

    print(f"Train loss: {initial_train:.8f}")
    print(f"Validation loss: {initial_validation:.8f}")

    print("\n--- UNTRAINED GENERATION ---")
    print(model.generate(length=120))

    # Training settings

    learning_rate = 5.0
    epochs = 1000

    print("\n===== TRAINING =====")

    for epoch in range(1, epochs + 1):

        for x, counts in enumerate(
            train_counts
        ):

            probabilities = model.predict(x)

            n = sum(counts)

            for j in range(model.vocab_size):

                gradient = (
                    n * probabilities[j]
                    - counts[j]
                ) / total_tokens

                model.weights[x][j] -= (
                    learning_rate * gradient
                )

        if epoch % 100 == 0:

            train_loss = evaluate(
                model,
                train_counts
            )

            validation_loss = evaluate(
                model,
                validation_counts
            )

            print(
                f"Epoch {epoch:4d} | "
                f"Train: {train_loss:.8f} | "
                f"Validation: {validation_loss:.8f}"
            )

    # Final evaluation

    final_train = evaluate(
        model,
        train_counts
    )

    final_validation = evaluate(
        model,
        validation_counts
    )

    print("\n===== AFTER TRAINING =====")

    print(f"Train loss: {final_train:.8f}")
    print(f"Validation loss: {final_validation:.8f}")

    print(
        f"Validation perplexity: "
        f"{math.exp(final_validation):.6f}"
    )

    assert final_train < initial_train
    assert final_validation < initial_validation

    print("LANGUAGE LEARNING: PASS")

    # Next character prediction

    print("\n===== NEXT CHARACTER PREDICTION =====")

    for c in ["t", "h", "e", "a", " "]:

        token = model.tokenizer.stoi[c]

        probabilities = model.predict(token)

        ranked = sorted(
            zip(chars, probabilities),
            key=lambda pair: pair[1],
            reverse=True
        )

        print(f"\nInput: {repr(c)}")

        for char, probability in ranked[:5]:

            print(
                f"  {repr(char):5s}: "
                f"{probability * 100:.2f}%"
            )

    # Text generation

    print("\n===== TRAINED GENERATION =====")

    for seed in range(3):

        print(f"\n--- Sample {seed + 1} ---")

        print(
            model.generate(
                prompt="the ",
                length=120,
                seed=seed
            )
        )

    # Save and verify

    model.save("genesis_model.json")

    loaded = BigramModel.load(
        "genesis_model.json"
    )

    for token in range(model.vocab_size):

        assert (
            model.predict(token)
            == loaded.predict(token)
        )

    assert (
        model.generate()
        == loaded.generate()
    )

    print("\nMODEL SAVE: PASS")
    print("MODEL RELOAD: PASS")
    print("ALL TESTS PASSED")


# ========================================
# 8. Independent inference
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

        model = BigramModel.load(
            "genesis_model.json"
        )

        prompt = (
            sys.argv[2]
            if len(sys.argv) > 2
            else ""
        )

        print("===== GENESIS INFERENCE =====")
        print(f"Parameters: {model.parameters()}")
        print("Training: NOT REQUIRED")

        print(
            model.generate(
                prompt=prompt,
                length=150,
                seed=42
            )
        )

    else:

        raise SystemExit("Unknown mode")
