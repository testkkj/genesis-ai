# Copyright (c) 2026 testkkj
# SPDX-License-Identifier: AGPL-3.0-only
# Genesis v0.0.9 - Decoder-only Transformer
# Pure Python, CPU, no external libraries

import math
import random
import json
import sys
import time
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "genesis_model.json"

OLD = runpy.run_path(
    str(ROOT.parent / "phase07" / "genesis.py")
)

TRAIN = OLD["TRAIN"]
VALID = OLD["VALID"]
VOCAB = OLD["VOCAB"]

TEST = [
    "the bird likes the sky.",
    "a dog swims in the sea.",
    "the fish sits on the mat.",
    "a cat sees the moon."
]

assert not set(TEST) & set(TRAIN + VALID)

STOI = {c:i for i,c in enumerate(VOCAB)}

V = len(VOCAB)
C, D, HEADS, F = 4, 16, 2, 32
HD = D // HEADS
SCALE = math.sqrt(HD)
EPS = 1e-5

LR = 0.005
MAX_EPOCHS = 200
EVAL_INTERVAL = 10
PATIENCE = 6

dot = OLD["dot"]
matvec = OLD["matvec"]
softmax = OLD["softmax"]
linear_backward = OLD["linear_backward"]

# ========================================
# Dataset
# ========================================

def counts(lines):
    rows = {}

    for line in lines:
        text = "\n"*C + line + "\n"

        for i in range(C,len(text)):
            ids = tuple(STOI[c] for c in text[i-C:i])
            target = STOI[text[i]]

            if ids not in rows:
                rows[ids] = [[0]*V for _ in range(C)]

            rows[ids][-1][target] += 1

    return rows

def transitions(rows):
    return sum(
        sum(row)
        for positions in rows.values()
        for row in positions
    )

# ========================================
# Parameters
# ========================================

def initialize():
    rng = random.Random(42)

    def w(n,fan):
        r = 1/math.sqrt(fan)
        return [rng.uniform(-r,r) for _ in range(n)]

    P = {
        "E":w(V*D,D),
        "P":w(C*D,D),
        "Q":w(D*D,D),
        "K":w(D*D,D),
        "V":w(D*D,D),
        "O":w(D*D,D),
        "F":w(F*D,D),
        "f":[0.0]*F,
        "R":w(D*F,F),
        "r":[0.0]*D,
        "U":w(V*D,D),
        "c":[0.0]*V
    }

    for i in range(1,4):
        P[f"n{i}g"] = [1.0]*D
        P[f"n{i}b"] = [0.0]*D

    return P

def clone(P):
    return {k:v.copy() for k,v in P.items()}

def add(a,b):
    return [x+y for x,y in zip(a,b)]

def accumulate(a,b):
    for i,x in enumerate(b):
        a[i] += x

# ========================================
# Layer normalization
# ========================================

def norm(x,g,b):
    n = len(x)
    mean = sum(x)/n
    var = sum((v-mean)**2 for v in x)/n
    inv = 1/math.sqrt(var+EPS)

    hat = [(v-mean)*inv for v in x]
    y = [a*s+t for a,s,t in zip(hat,g,b)]

    return y,hat,inv

def norm_backward(cache,g,dy,dg,db):
    _,hat,inv = cache
    n = len(hat)

    for i,d in enumerate(dy):
        dg[i] += d*hat[i]
        db[i] += d

    u = [d*s for d,s in zip(dy,g)]

    mean_u = sum(u)/n
    mean_uh = dot(u,hat)/n

    return [
        inv*(u[i]-mean_u-hat[i]*mean_uh)
        for i in range(n)
    ]

# ========================================
# Full causal transformer forward
# ========================================

def forward(P,ids):
    L = len(ids)
    assert 1 <= L <= C

    X = [
        [
            P["E"][t*D+j]+P["P"][i*D+j]
            for j in range(D)
        ]
        for i,t in enumerate(ids)
    ]

    N1 = [
        norm(x,P["n1g"],P["n1b"])
        for x in X
    ]

    Q = [matvec(P["Q"],n[0]) for n in N1]
    K = [matvec(P["K"],n[0]) for n in N1]
    VV = [matvec(P["V"],n[0]) for n in N1]

    # Attention for every position and every head.
    # Future positions are structurally excluded.

    A = []
    J = []

    for i in range(L):
        joined = []
        heads = []

        for head in range(HEADS):
            s = head*HD
            e = s+HD

            scores = [
                dot(Q[i][s:e],K[j][s:e])/SCALE
                for j in range(i+1)
            ]

            weights = softmax(scores)[0]
            heads.append(weights)

            joined.extend([
                sum(
                    weights[j]*VV[j][k]
                    for j in range(i+1)
                )
                for k in range(s,e)
            ])

        A.append(heads)
        J.append(joined)

    # First residual connection.

    Y = [
        add(X[i],matvec(P["O"],J[i]))
        for i in range(L)
    ]

    N2 = [
        norm(y,P["n2g"],P["n2b"])
        for y in Y
    ]

    # Position-wise feed-forward network.

    H = [
        [
            math.tanh(a+b)
            for a,b in zip(
                matvec(P["F"],n[0]),P["f"]
            )
        ]
        for n in N2
    ]

    # Second residual connection.

    Z = [
        add(
            Y[i],
            add(matvec(P["R"],H[i]),P["r"])
        )
        for i in range(L)
    ]

    N3 = [
        norm(z,P["n3g"],P["n3b"])
        for z in Z
    ]

    outputs = [
        softmax(
            add(matvec(P["U"],n[0]),P["c"])
        )
        for n in N3
    ]

    return {
        "ids":ids,
        "X":X,"N1":N1,
        "Q":Q,"K":K,"VV":VV,
        "A":A,"J":J,
        "Y":Y,"N2":N2,
        "H":H,"Z":Z,"N3":N3,
        "outputs":outputs
    }

# ========================================
# Full manual backward propagation
# ========================================

def backward(P,B,dlogits,G):
    ids = B["ids"]
    L = len(ids)

    dX = [[0.0]*D for _ in ids]
    dQ = [[0.0]*D for _ in ids]
    dK = [[0.0]*D for _ in ids]
    dV = [[0.0]*D for _ in ids]

    for i in range(L):

        dz = dlogits[i]

        # No direct loss at this output position.

        if not any(dz):
            continue

        accumulate(G["c"],dz)

        dn3 = linear_backward(
            P["U"],B["N3"][i][0],
            dz,G["U"]
        )

        dZ = norm_backward(
            B["N3"][i],P["n3g"],dn3,
            G["n3g"],G["n3b"]
        )

        # Feed-forward and second residual.

        accumulate(G["r"],dZ)

        dh = linear_backward(
            P["R"],B["H"][i],
            dZ,G["R"]
        )

        du = [
            g*(1-h*h)
            for g,h in zip(dh,B["H"][i])
        ]

        accumulate(G["f"],du)

        dn2 = linear_backward(
            P["F"],B["N2"][i][0],
            du,G["F"]
        )

        dY = add(
            dZ,
            norm_backward(
                B["N2"][i],P["n2g"],dn2,
                G["n2g"],G["n2b"]
            )
        )

        # Attention output projection and first residual.

        accumulate(dX[i],dY)

        dj = linear_backward(
            P["O"],B["J"][i],
            dY,G["O"]
        )

        # Backpropagate through each attention head.

        for head in range(HEADS):
            s = head*HD
            e = s+HD

            a = B["A"][i][head]
            da = [
                dot(dj[s:e],B["VV"][j][s:e])
                for j in range(i+1)
            ]

            avg = dot(a,da)

            ds = [
                a[j]*(da[j]-avg)
                for j in range(i+1)
            ]

            for j in range(i+1):
                for k in range(s,e):

                    dV[j][k] += a[j]*dj[k]

                    dQ[i][k] += (
                        ds[j]*B["K"][j][k]/SCALE
                    )

                    dK[j][k] += (
                        ds[j]*B["Q"][i][k]/SCALE
                    )

    # Shared Q/K/V projections and first normalization.

    for i,t in enumerate(ids):

        x = B["N1"][i][0]

        dn1 = linear_backward(
            P["Q"],x,dQ[i],G["Q"]
        )

        accumulate(
            dn1,
            linear_backward(P["K"],x,dK[i],G["K"])
        )

        accumulate(
            dn1,
            linear_backward(P["V"],x,dV[i],G["V"])
        )

        accumulate(
            dX[i],
            norm_backward(
                B["N1"][i],P["n1g"],dn1,
                G["n1g"],G["n1b"]
            )
        )

        # Shared token and position embeddings.

        for k in range(D):
            G["E"][t*D+k] += dX[i][k]
            G["P"][i*D+k] += dX[i][k]

def objective(P,rows,grad=False):
    N = transitions(rows)

    G = {
        k:[0.0]*len(v)
        for k,v in P.items()
    }

    loss = 0.0

    for ids,targets in rows.items():

        B = forward(P,ids)
        dlogits = []

        for row,(p,lp) in zip(
            targets,B["outputs"]
        ):
            loss -= dot(row,lp)
            n = sum(row)

            if grad:
                dlogits.append([
                    (n*p[j]-row[j])/N
                    for j in range(V)
                ])

        if grad:
            backward(P,B,dlogits,G)

    return loss/N,G

# ========================================
# Numerical gradient and causal tests
# ========================================

def gradient_check(P,T):

    small = dict(list(T.items())[:3])

    # Exercise gradients at ALL output positions,
    # including shared embeddings for repeated tokens.

    ids = (STOI["\n"],)*C
    targets = [[0]*V for _ in range(C)]

    for i,c in enumerate("\n\n\nt"):
        targets[i][STOI[c]] = 1

    small[ids] = targets

    _,G = objective(P,small,True)
    errors = []
    eps = 1e-5

    for k in P:
        j = max(
            range(len(P[k])),
            key=lambda i:abs(G[k][i])
        )

        original = P[k][j]

        P[k][j] = original+eps
        plus = objective(P,small)[0]

        P[k][j] = original-eps
        minus = objective(P,small)[0]

        P[k][j] = original

        numerical = (plus-minus)/(2*eps)
        error = abs(G[k][j]-numerical)

        errors.append(error)
        print(f"{k}: gradient error {error:.3e}")

    assert max(errors) < 1e-5

    print(f"Maximum error: {max(errors):.3e}")
    print("FULL GRADIENT CHECK: PASS")

def causal_test(P):

    a = tuple(STOI[c] for c in "cat ")
    b = tuple(STOI[c] for c in "cadi")

    A = forward(P,a)
    B = forward(P,b)
    prefix = forward(P,a[:2])

    error = max(
        abs(x-y)
        for i in range(2)
        for x,y in zip(
            A["outputs"][i][0],
            B["outputs"][i][0]
        )
    )

    prefix_error = max(
        abs(x-y)
        for i in range(2)
        for x,y in zip(
            A["outputs"][i][0],
            prefix["outputs"][i][0]
        )
    )

    assert error < 1e-12
    assert prefix_error < 1e-12

    for i,heads in enumerate(A["A"]):
        assert len(heads) == HEADS

        for weights in heads:
            assert len(weights) == i+1
            assert abs(sum(weights)-1)<1e-9
            assert all(w>=0 for w in weights)

    print(f"Future token influence: {error:.3e}")
    print(f"Prefix consistency error: {prefix_error:.3e}")
    print("CAUSAL MASK: PASS")
    print("MULTI-HEAD ATTENTION: PASS")

# ========================================
# Adam
# ========================================

class Adam:

    def __init__(self,P):
        self.m = {k:[0.0]*len(v) for k,v in P.items()}
        self.s = {k:[0.0]*len(v) for k,v in P.items()}
        self.t = 0

    def step(self,P,G):
        self.t += 1

        b1 = 1-0.9**self.t
        b2 = 1-0.999**self.t

        for k in P:
            for i,g in enumerate(G[k]):

                self.m[k][i] = (
                    0.9*self.m[k][i]+0.1*g
                )

                self.s[k][i] = (
                    0.999*self.s[k][i]+0.001*g*g
                )

                m = self.m[k][i]/b1
                v = self.s[k][i]/b2

                P[k][i] -= LR*m/(math.sqrt(v)+1e-8)

# ========================================
# Inference and checkpoint
# ========================================

def predict(P,text):
    ids = tuple(
        STOI[c] for c in ("\n"*C+text)[-C:]
    )

    return forward(P,ids)["outputs"][-1][0]

def generate(P,prompt="",length=120,seed=42):
    rng = random.Random(seed)
    text = prompt

    if any(c not in STOI for c in text):
        raise ValueError("Unknown character")

    for _ in range(length):
        text += rng.choices(
            VOCAB,weights=predict(P,text),k=1
        )[0]

    return text

def save(P,epoch,loss):
    data = {
        "version":"0.0.9",
        "architecture":"decoder_only_transformer",
        "context_length":C,
        "embedding_dim":D,
        "attention_heads":HEADS,
        "feed_forward_dim":F,
        "layers":1,
        "vocab":VOCAB,
        "selected_epoch":epoch,
        "validation_loss":loss,
        "parameters":P
    }

    tmp = MODEL.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2))
    tmp.replace(MODEL)

def load():

    data = json.loads(MODEL.read_text())

    assert data["version"] == "0.0.9"
    assert data["architecture"] == "decoder_only_transformer"
    assert data["vocab"] == VOCAB
    assert data["context_length"] == C
    assert data["embedding_dim"] == D
    assert data["attention_heads"] == HEADS
    assert data["feed_forward_dim"] == F
    assert data["layers"] == 1

    P = data["parameters"]
    expected = initialize()

    assert set(P) == set(expected)

    for k in P:
        assert len(P[k]) == len(expected[k])
        assert all(math.isfinite(x) for x in P[k])

    return P

# ========================================
# Training
# ========================================

def train():
    start = time.perf_counter()

    P = initialize()
    initial = clone(P)

    T = counts(TRAIN)
    A = counts(VALID)

    total = sum(map(len,P.values()))
    assert total == 3015

    print("===== GENESIS v0.0.9 =====")
    print("Architecture: Decoder-only Transformer")
    print("Device: CPU")
    print("Transformer blocks: 1")
    print("Context length:",C)
    print("Embedding dimension:",D)
    print("Attention heads:",HEADS)
    print("Head dimension:",HD)
    print("Feed-forward dimension:",F)
    print("Normalization: Pre-LayerNorm + Final LayerNorm")
    print("Activation: Tanh")
    print("Optimizer: Adam")
    print("Learning rate:",LR)
    print("Maximum epochs:",MAX_EPOCHS)
    print("Early stopping patience:",PATIENCE)
    print("Parameters:",total)

    print("\n===== PARAMETER BREAKDOWN =====")

    for k,v in P.items():
        print(f"{k}: {len(v)}")

    print("\n===== DATASET =====")
    print("Training sentences:",len(TRAIN))
    print("Validation sentences:",len(VALID))
    print("Reserved test sentences:",len(TEST))
    print("Training transitions:",transitions(T))
    print("Training contexts:",len(T))
    print("Unseen validation contexts:",len(set(A)-set(T)))
    print("Training loss positions: FINAL POSITION PER WINDOW")

    print("\n===== GRADIENT CHECK =====")
    gradient_check(P,T)

    print("\n===== INITIAL CAUSAL TEST =====")
    causal_test(P)

    optimizer = Adam(P)

    initial_train = objective(P,T)[0]
    initial_val = objective(P,A)[0]

    best = clone(P)
    best_val = initial_val
    best_epoch = 0
    stale = 0

    print("\n===== TRAINING =====")

    print(
        f"Epoch   0 | Train: {initial_train:.8f} | "
        f"Validation: {initial_val:.8f}"
    )

    for epoch in range(1,MAX_EPOCHS+1):

        _,G = objective(P,T,True)
        optimizer.step(P,G)

        if epoch%EVAL_INTERVAL:
            continue

        tl = objective(P,T)[0]
        vl = objective(P,A)[0]

        assert math.isfinite(tl)
        assert math.isfinite(vl)

        print(
            f"Epoch {epoch:3d} | Train: {tl:.8f} | "
            f"Validation: {vl:.8f}"
        )

        if vl < best_val:
            best_val = vl
            best_epoch = epoch
            best = clone(P)
            stale = 0
        else:
            stale += 1

        if stale >= PATIENCE:
            print(f"EARLY STOPPING: Epoch {epoch}")
            break

    last_train = objective(P,T)[0]
    last_val = objective(P,A)[0]

    print("\n===== FINAL TRAINING STATE =====")
    print("Last epoch:",epoch)
    print(f"Last training loss: {last_train:.8f}")
    print(f"Last validation loss: {last_val:.8f}")

    assert last_train < initial_train

    print("\n===== PARAMETER LEARNING =====")

    for k in P:
        change = math.sqrt(sum(
            (a-b)**2 for a,b in zip(P[k],initial[k])
        ))
        print(f"{k}: L2 change {change:.8f}")

        assert change > 0

    print("PARAMETER UPDATES: PASS")

    # Select checkpoint using validation only.

    P = best

    selected_train = objective(P,T)[0]
    selected_val = objective(P,A)[0]

    assert abs(selected_val-best_val)<1e-12

    print("\n===== SELECTED CHECKPOINT =====")
    print("Checkpoint selection: BEST VALIDATION")
    print("Selected epoch:",best_epoch)
    print(f"Train loss: {selected_train:.8f}")
    print(f"Validation loss: {selected_val:.8f}")
    print(f"Perplexity: {math.exp(selected_val):.6f}")

    print("\n===== TRAINED CAUSAL TEST =====")
    causal_test(P)

    # Held-out sentences are evaluated after selection.

    B = counts(TEST)

    test_loss = objective(P,B)[0]

    print("\n===== HELD-OUT TEST =====")
    print("Test transitions:",transitions(B))
    print("Test contexts:",len(B))
    print("Unseen test contexts:",len(set(B)-set(T)))
    print(f"Test loss: {test_loss:.8f}")
    print(f"Test perplexity: {math.exp(test_loss):.6f}")

    unseen = {
        ids:rows for ids,rows in B.items()
        if ids not in T
    }

    if unseen:
        print("Unseen test transitions:",transitions(unseen))
        print(
            "Unseen context test loss:",
            f"{objective(P,unseen)[0]:.8f}"
        )

    print("TEST USED FOR CHECKPOINT SELECTION: NO")

    # Compare the existing Phase 07 model.

    old = OLD["load"]()
    old_val = OLD["objective"](
        old,OLD["counts"](VALID)
    )[0]

    old_test = OLD["objective"](
        old,OLD["counts"](TEST)
    )[0]

    print("\n===== PHASE 07 COMPARISON =====")
    print(f"Previous validation loss: {old_val:.8f}")
    print(f"Current validation loss: {selected_val:.8f}")
    print(f"Previous test loss: {old_test:.8f}")
    print(f"Current test loss: {test_loss:.8f}")

    print("\n===== MULTI-HEAD INSPECTION =====")

    for text in ["the ","cat ","dog ","fish","bird"]:

        ids = tuple(STOI[c] for c in text)
        out = forward(P,ids)

        print(f"Context: {text!r}")

        for head,a in enumerate(out["A"][-1]):

            values = " ".join(
                f"{100*x:.2f}%" for x in a
            )

            print(f"  Head {head+1}: {values}")

    print("\n===== GENERATED TEXT =====")

    for seed in range(3):
        print(f"\nSample {seed+1}:")
        print(generate(P,"the ",seed=seed))

    save(P,best_epoch,selected_val)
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

    mode = sys.argv[1] if len(sys.argv)>1 else "train"

    if mode == "train":
        train()

    elif mode == "generate":
        print("===== GENESIS INFERENCE =====")
        print("Training: NOT REQUIRED")

        print(generate(
            load(),
            sys.argv[2] if len(sys.argv)>2 else ""
        ))

    else:
        raise SystemExit("Unknown mode")
