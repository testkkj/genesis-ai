# Copyright (c) 2026 testkkj
# SPDX-License-Identifier: AGPL-3.0-only
# Genesis v0.0.7 - Embedding MLP
# Pure Python, no external libraries

import math
import random
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "genesis_model.json"

TRAIN = [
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

VALID = [
    "the cat sits on the rug.",
    "the dog likes milk.",
    "a bird sees a cat.",
    "the moon is in the sea."
]

VOCAB = sorted(set("\n" + "".join(TRAIN)))
STOI = {c: i for i, c in enumerate(VOCAB)}
V, D, H = len(VOCAB), 8, 32
I = 2 * D

def counts(lines):
    rows = {}
    for line in lines:
        s = "\n\n" + line + "\n"
        for i in range(2, len(s)):
            a, b, t = map(STOI.__getitem__, s[i-2:i+1])
            rows.setdefault((a, b), [0] * V)[t] += 1
    return rows

def initialize():
    rng = random.Random(42)

    def weights(n, fan):
        r = 1 / math.sqrt(fan)
        return [rng.uniform(-r, r) for _ in range(n)]

    return {
        "E": weights(V * D, D),
        "W": weights(H * I, I),
        "b": [0.0] * H,
        "U": weights(V * H, H),
        "c": [0.0] * V
    }

def softmax(z):
    m = max(z)
    e = [math.exp(x - m) for x in z]
    s = sum(e)
    return [x / s for x in e], [
        x - m - math.log(s) for x in z
    ]

def forward(P, a, b):
    x = P["E"][a*D:(a+1)*D] + P["E"][b*D:(b+1)*D]

    h = [
        math.tanh(P["b"][j] + sum(
            P["W"][j*I+k] * x[k] for k in range(I)
        ))
        for j in range(H)
    ]

    z = [
        P["c"][t] + sum(
            P["U"][t*H+j] * h[j] for j in range(H)
        )
        for t in range(V)
    ]

    p, lp = softmax(z)
    return x, h, p, lp

def objective(P, rows, backward=False):
    N = sum(map(sum, rows.values()))
    G = {k: [0.0]*len(v) for k, v in P.items()}
    loss = 0.0

    for (a, b), row in rows.items():
        x, h, p, lp = forward(P, a, b)
        loss -= sum(n*l for n, l in zip(row, lp))

        if not backward:
            continue

        n = sum(row)
        dz = [(n*p[t]-row[t])/N for t in range(V)]
        dh = [0.0]*H

        for t, delta in enumerate(dz):
            G["c"][t] += delta
            for j in range(H):
                k = t*H+j
                G["U"][k] += delta*h[j]
                dh[j] += P["U"][k]*delta

        dx = [0.0]*I

        for j in range(H):
            delta = dh[j]*(1-h[j]**2)
            G["b"][j] += delta
            for k in range(I):
                idx = j*I+k
                G["W"][idx] += delta*x[k]
                dx[k] += P["W"][idx]*delta

        for k in range(D):
            G["E"][a*D+k] += dx[k]
            G["E"][b*D+k] += dx[D+k]

    return loss/N, G

def gradient_check(P, rows):
    _, G = objective(P, rows, True)
    errors = []
    eps = 1e-5

    for k in P:
        j = max(range(len(P[k])), key=lambda i: abs(G[k][i]))
        old = P[k][j]

        P[k][j] = old + eps
        plus = objective(P, rows)[0]

        P[k][j] = old - eps
        minus = objective(P, rows)[0]

        P[k][j] = old

        error = abs(G[k][j] - (plus-minus)/(2*eps))
        errors.append(error)
        print(f"{k}: gradient error {error:.3e}")

    assert max(errors) < 1e-6
    print("GRADIENT CHECK: PASS")

def predict(P, context):
    a, b = map(STOI.__getitem__, ("\n\n"+context)[-2:])
    return forward(P, a, b)[2]

def generate(P, prompt="", length=120, seed=42):
    rng = random.Random(seed)
    text = "\n\n"+prompt

    for _ in range(length):
        text += rng.choices(
            VOCAB, weights=predict(P, text), k=1
        )[0]

    return text[2:]

def previous_loss(rows):
    old = json.loads(
        (ROOT.parent/"phase05"/"genesis_model.json").read_text()
    )

    assert old["vocab"] == VOCAB
    loss = 0.0
    N = sum(map(sum, rows.values()))

    for (a, b), row in rows.items():
        context = VOCAB[a]+VOCAB[b]
        z = old["weights"].get(context, old["base"][b])
        _, lp = softmax(z)
        loss -= sum(n*l for n, l in zip(row, lp))

    return loss/N

def load():
    data = json.loads(MODEL.read_text())
    assert data["version"] == "0.0.7"
    assert data["vocab"] == VOCAB

    P = data["parameters"]
    expected = initialize()

    assert set(P) == set(expected)

    for k in P:
        assert len(P[k]) == len(expected[k])
        assert all(math.isfinite(x) for x in P[k])

    return P

def train():
    start = time.perf_counter()
    P = initialize()
    T, A = counts(TRAIN), counts(VALID)

    total = sum(map(len, P.values()))
    assert total == 1487

    print("===== GENESIS v0.0.7 =====")
    print("Architecture: Embedding MLP")
    print("Device: CPU")
    print("Optimizer: Adam")
    print("Context: 2")
    print("Embedding dimension:", D)
    print("Hidden neurons:", H)
    print("Vocabulary:", V)
    print("Parameters:", total)
    print("Training transitions:", sum(map(sum, T.values())))
    print("Training contexts:", len(T))
    print("Unseen validation contexts:", len(set(A)-set(T)))

    print("\n===== GRADIENT CHECK =====")
    gradient_check(P, T)

    print("\n===== SHARED EMBEDDING CHECK =====")
    nl = STOI["\n"]
    gradient_check(P, {(nl,nl): T[nl,nl]})

    initial_train = objective(P,T)[0]
    initial_val = objective(P,A)[0]
    initial_E = P["E"].copy()

    M = {k: [0.0]*len(v) for k,v in P.items()}
    S = {k: [0.0]*len(v) for k,v in P.items()}

    print("\n===== TRAINING =====")
    print(f"Epoch   0 | Train: {initial_train:.8f} | Validation: {initial_val:.8f}")

    for epoch in range(1,201):
        _, G = objective(P,T,True)

        for k in P:
            for j,g in enumerate(G[k]):
                M[k][j] = 0.9*M[k][j]+0.1*g
                S[k][j] = 0.999*S[k][j]+0.001*g*g

                m = M[k][j]/(1-0.9**epoch)
                s = S[k][j]/(1-0.999**epoch)

                P[k][j] -= 0.02*m/(math.sqrt(s)+1e-8)

        if epoch % 10 == 0:
            tl = objective(P,T)[0]
            vl = objective(P,A)[0]
            print(f"Epoch {epoch:3d} | Train: {tl:.8f} | Validation: {vl:.8f}")

    final_train = objective(P,T)[0]
    final_val = objective(P,A)[0]

    assert final_train < initial_train
    assert final_val < initial_val

    movement = math.sqrt(sum(
        (a-b)**2 for a,b in zip(P["E"],initial_E)
    ))

    assert movement > 0

    print("\n===== FINAL RESULTS =====")
    print(f"Train loss: {final_train:.8f}")
    print(f"Validation loss: {final_val:.8f}")
    print(f"Perplexity: {math.exp(final_val):.6f}")
    print(f"Embedding L2 change: {movement:.8f}")
    print("EMBEDDING LEARNING: PASS")

    print("\n===== PHASE 05 COMPARISON =====")
    try:
        old = previous_loss(A)
        print(f"Previous validation loss: {old:.8f}")
        print(f"Current validation loss: {final_val:.8f}")
        print(f"Loss reduction: {(1-final_val/old)*100:.2f}%")
    except Exception as exc:
        print("BASELINE COMPARISON FAILED:", type(exc).__name__, str(exc))

    print("Previous parameters: 2254")
    print("Current parameters:", total)
    print(f"Parameter reduction: {(1-total/2254)*100:.2f}%")

    print("\n===== CONTEXT TEST =====")

    unseen = next(
        (a,b) for a in range(V) for b in range(V)
        if (a,b) not in T
    )

    unknown = "".join(VOCAB[i] for i in unseen)

    for context in ["th","sh","ca","ea",unknown]:
        p = predict(P,context)

        assert all(math.isfinite(x) and x>=0 for x in p)
        assert abs(sum(p)-1)<1e-9

        print("Context:",repr(context))

        for i in sorted(range(V),key=lambda i:p[i],reverse=True)[:3]:
            print(f"  {VOCAB[i]!r}: {p[i]*100:.2f}%")

    assert predict(P,"th") != predict(P,"sh")

    print("CONTEXT DISTINCTION: PASS")
    print("UNSEEN CONTEXT PREDICTION: PASS")
    print("BIGRAM BACKOFF: NOT USED")

    print("\n===== GENERATED TEXT =====")

    for seed in range(3):
        print(f"\nSample {seed+1}:")
        print(generate(P,"the ",seed=seed))

    data = {
        "version":"0.0.7",
        "architecture":"embedding_mlp",
        "context_length":2,
        "embedding_dim":D,
        "hidden_dim":H,
        "vocab":VOCAB,
        "parameters":P
    }

    MODEL.write_text(json.dumps(data,indent=2))

    restored = load()
    assert restored == P
    assert generate(restored) == generate(P)

    print("\n===== CHECKPOINT =====")
    print("MODEL SAVE: PASS")
    print("MODEL RELOAD: PASS")
    print("Checkpoint bytes:",MODEL.stat().st_size)
    print(f"Elapsed: {time.perf_counter()-start:.3f}s")
    print("CORE MODEL TESTS: PASS")

if __name__ == "__main__":
    if len(sys.argv)>1 and sys.argv[1]=="generate":
        print("===== GENESIS INFERENCE =====")
        print("Training: NOT REQUIRED")
        print(generate(load(),sys.argv[2] if len(sys.argv)>2 else ""))
    else:
        train()
