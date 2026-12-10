# Copyright (c) 2026 testkkj
# SPDX-License-Identifier: AGPL-3.0-only
# Genesis v0.0.8 - Single-head Attention
# Pure Python, CPU only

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
    str(ROOT.parent / "phase06" / "genesis.py")
)

TRAIN = OLD["TRAIN"]
VALID = OLD["VALID"]
VOCAB = OLD["VOCAB"]
STOI = {c:i for i,c in enumerate(VOCAB)}

V = len(VOCAB)
C, D, H = 4, 8, 32
SCALE = math.sqrt(D)

SHAPES = {
    "E": V*D,
    "P": C*D,
    "Q": D*D,
    "K": D*D,
    "V": D*D,
    "W": H*D,
    "b": H,
    "U": V*H,
    "c": V
}

def dot(a,b):
    return sum(x*y for x,y in zip(a,b))

def matvec(w,x):
    n = len(x)
    return [
        dot(w[i:i+n],x)
        for i in range(0,len(w),n)
    ]

def softmax(z):
    m = max(z)
    e = [math.exp(x-m) for x in z]
    s = sum(e)
    ls = math.log(s)
    return [x/s for x in e], [
        x-m-ls for x in z
    ]

def counts(lines):
    rows = {}
    for line in lines:
        s = "\n"*C + line + "\n"
        for i in range(C,len(s)):
            context = tuple(
                STOI[c] for c in s[i-C:i]
            )
            t = STOI[s[i]]
            rows.setdefault(context,[0]*V)[t] += 1
    return rows

def initialize():
    rng = random.Random(42)

    def w(n,fan):
        r = 1/math.sqrt(fan)
        return [
            rng.uniform(-r,r) for _ in range(n)
        ]

    return {
        "E":w(V*D,D),
        "P":w(C*D,D),
        "Q":w(D*D,D),
        "K":w(D*D,D),
        "V":w(D*D,D),
        "W":w(H*D,D),
        "b":[0.0]*H,
        "U":w(V*H,H),
        "c":[0.0]*V
    }

# ========================================
# Forward propagation
# ========================================

def forward(P,context,uniform=False):

    # Token and positional embeddings.

    X = [
        [
            P["E"][t*D+j]+P["P"][i*D+j]
            for j in range(D)
        ]
        for i,t in enumerate(context)
    ]

    # Last-position query.
    # Every key/value is in the available context.

    q = matvec(P["Q"],X[-1])
    keys = [matvec(P["K"],x) for x in X]
    vals = [matvec(P["V"],x) for x in X]

    scores = [
        dot(q,k)/SCALE for k in keys
    ]

    attention = (
        [1/C]*C if uniform
        else softmax(scores)[0]
    )

    # Attention and residual connection.

    r = [
        X[-1][j]+sum(
            attention[i]*vals[i][j]
            for i in range(C)
        )
        for j in range(D)
    ]

    h = [
        math.tanh(x+b)
        for x,b in zip(
            matvec(P["W"],r),P["b"]
        )
    ]

    z = [
        x+b for x,b in zip(
            matvec(P["U"],h),P["c"]
        )
    ]

    p,lp = softmax(z)

    return X,q,keys,vals,attention,r,h,p,lp

# ========================================
# Manual backpropagation
# ========================================

def linear_backward(w,x,dy,gw):

    n = len(x)
    dx = [0.0]*n

    for i,d in enumerate(dy):
        for j in range(n):
            k = i*n+j
            gw[k] += d*x[j]
            dx[j] += w[k]*d

    return dx

def objective(P,rows,backward=False,uniform=False):

    N = sum(map(sum,rows.values()))
    G = {k:[0.0]*len(v) for k,v in P.items()}
    loss = 0.0

    for context,row in rows.items():

        X,q,K,A,a,r,h,p,lp = forward(
            P,context,uniform
        )

        loss -= sum(
            n*l for n,l in zip(row,lp)
        )

        if not backward:
            continue

        n = sum(row)

        dz = [
            (n*p[t]-row[t])/N
            for t in range(V)
        ]

        for t,d in enumerate(dz):
            G["c"][t] += d

        dh = linear_backward(
            P["U"],h,dz,G["U"]
        )

        du = [
            dh[j]*(1-h[j]**2)
            for j in range(H)
        ]

        for j,d in enumerate(du):
            G["b"][j] += d

        dr = linear_backward(
            P["W"],r,du,G["W"]
        )

        # Attention output gradients.

        da = [dot(dr,v) for v in A]

        average = dot(a,da)

        # Derivative of attention softmax.

        ds = [
            a[i]*(da[i]-average)
            for i in range(C)
        ]

        dq = [0.0]*D
        dX = [[0.0]*D for _ in range(C)]

        for i in range(C):

            dv = [a[i]*d for d in dr]

            dk = [
                ds[i]*q[j]/SCALE
                for j in range(D)
            ]

            for j in range(D):
                dq[j] += ds[i]*K[i][j]/SCALE

            dxv = linear_backward(
                P["V"],X[i],dv,G["V"]
            )

            dxk = linear_backward(
                P["K"],X[i],dk,G["K"]
            )

            for j in range(D):
                dX[i][j] += dxv[j]+dxk[j]

        dxq = linear_backward(
            P["Q"],X[-1],dq,G["Q"]
        )

        # Query and residual gradients.

        for j in range(D):
            dX[-1][j] += dxq[j]+dr[j]

        # Token and position gradients.

        for i,t in enumerate(context):
            for j in range(D):
                G["E"][t*D+j] += dX[i][j]
                G["P"][i*D+j] += dX[i][j]

    return loss/N,G

# ========================================
# Numerical gradient verification
# ========================================

def gradient_check(P,rows):

    _,G = objective(P,rows,True)

    eps = 1e-5
    errors = []

    for k in P:

        j = max(
            range(len(P[k])),
            key=lambda i:abs(G[k][i])
        )

        old = P[k][j]

        P[k][j] = old+eps
        plus = objective(P,rows)[0]

        P[k][j] = old-eps
        minus = objective(P,rows)[0]

        P[k][j] = old

        numerical = (plus-minus)/(2*eps)
        error = abs(G[k][j]-numerical)

        errors.append(error)

        print(
            f"{k}: gradient error {error:.3e}"
        )

        if k in ("Q","K","V"):
            assert abs(G[k][j]) > 1e-12

    assert max(errors) < 1e-6

    print(f"Maximum error: {max(errors):.3e}")
    print("GRADIENT CHECK: PASS")

# ========================================
# Adam optimizer
# ========================================

class Adam:

    def __init__(self,P):
        self.M = {
            k:[0.0]*len(v)
            for k,v in P.items()
        }
        self.S = {
            k:[0.0]*len(v)
            for k,v in P.items()
        }
        self.t = 0

    def step(self,P,G):

        self.t += 1

        b1 = 1-0.9**self.t
        b2 = 1-0.999**self.t

        for k in P:
            for j,g in enumerate(G[k]):

                self.M[k][j] = (
                    0.9*self.M[k][j]+0.1*g
                )

                self.S[k][j] = (
                    0.999*self.S[k][j]+0.001*g*g
                )

                m = self.M[k][j]/b1
                s = self.S[k][j]/b2

                P[k][j] -= (
                    0.015*m/(math.sqrt(s)+1e-8)
                )

# ========================================
# Inference
# ========================================

def encode_context(text):
    return tuple(
        STOI[c] for c in ("\n"*C+text)[-C:]
    )

def predict(P,text,uniform=False):
    f = forward(
        P,encode_context(text),uniform
    )
    return f[-2],f[4]

def generate(P,prompt="",length=120,seed=42):

    if any(c not in STOI for c in prompt):
        raise ValueError("Unknown character")

    rng = random.Random(seed)
    text = prompt

    for _ in range(length):
        p,_ = predict(P,text)

        text += rng.choices(
            VOCAB,weights=p,k=1
        )[0]

    return text

def save(P):

    data = {
        "version":"0.0.8",
        "architecture":"single_head_attention",
        "context_length":C,
        "embedding_dim":D,
        "hidden_dim":H,
        "attention_heads":1,
        "vocab":VOCAB,
        "parameters":P
    }

    temp = MODEL.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data,indent=2)
    )
    temp.replace(MODEL)

def load():

    data = json.loads(MODEL.read_text())

    assert data["version"] == "0.0.8"
    assert data["architecture"] == "single_head_attention"
    assert data["context_length"] == C
    assert data["embedding_dim"] == D
    assert data["hidden_dim"] == H
    assert data["vocab"] == VOCAB

    P = data["parameters"]

    assert set(P) == set(SHAPES)

    for k,n in SHAPES.items():
        assert len(P[k]) == n
        assert all(
            math.isfinite(x) for x in P[k]
        )

    return P

# ========================================
# Training and validation
# ========================================

def train():

    start = time.perf_counter()

    P = initialize()
    T,A = counts(TRAIN),counts(VALID)

    total = sum(map(len,P.values()))

    assert total == 1455

    print("===== GENESIS v0.0.8 =====")
    print("Architecture: Single-head Attention MLP")
    print("Device: CPU")
    print("Context:",C)
    print("Embedding dimension:",D)
    print("Hidden neurons:",H)
    print("Attention heads: 1")
    print("Parameters:",total)
    print("Epochs: 250")
    print("Learning rate: 0.015")
    print("Training transitions:",sum(map(sum,T.values())))
    print("Training contexts:",len(T))
    print("Validation contexts:",len(A))
    print("Unseen validation contexts:",len(set(A)-set(T)))

    print("\n===== PARAMETER BREAKDOWN =====")

    for k,v in P.items():
        print(f"{k}: {len(v)}")

    print("\n===== GRADIENT CHECK =====")
    gradient_check(P,T)

    print("\n===== REPEATED TOKEN GRADIENT CHECK =====")

    repeated = (STOI["\n"],)*C

    gradient_check(
        P,{repeated:T[repeated]}
    )

    initial = {
        k:v.copy() for k,v in P.items()
    }

    optimizer = Adam(P)

    initial_train = objective(P,T)[0]
    initial_val = objective(P,A)[0]

    print("\n===== TRAINING =====")

    print(
        f"Epoch   0 | Train: {initial_train:.8f} | "
        f"Validation: {initial_val:.8f}"
    )

    best_val = initial_val
    best_epoch = 0

    for epoch in range(1,251):

        _,G = objective(P,T,True)
        optimizer.step(P,G)

        if epoch%10 == 0:

            tl = objective(P,T)[0]
            vl = objective(P,A)[0]

            if vl < best_val:
                best_val = vl
                best_epoch = epoch

            print(
                f"Epoch {epoch:3d} | "
                f"Train: {tl:.8f} | "
                f"Validation: {vl:.8f}"
            )

    final_train = objective(P,T)[0]
    final_val = objective(P,A)[0]

    assert final_train < initial_train
    assert final_val < initial_val

    print("\n===== FINAL RESULTS =====")

    print(f"Train loss: {final_train:.8f}")
    print(f"Validation loss: {final_val:.8f}")
    print(f"Perplexity: {math.exp(final_val):.6f}")
    print(f"Best recorded validation loss: {best_val:.8f}")
    print(f"Best recorded epoch: {best_epoch}")
    print("Checkpoint selection: FINAL EPOCH")

    print("\n===== ATTENTION PARAMETER UPDATES =====")

    for k in ("E","P","Q","K","V"):

        change = math.sqrt(sum(
            (a-b)**2
            for a,b in zip(P[k],initial[k])
        ))

        assert change > 0
        print(f"{k}: L2 change {change:.8f}")

    print("ATTENTION LEARNING: PASS")

    print("\n===== PHASE 06 COMPARISON =====")

    old = OLD["load"]()
    old_rows = OLD["counts"](VALID)
    old_loss = OLD["objective"](old,old_rows)[0]

    print(f"Previous validation loss: {old_loss:.8f}")
    print(f"Current validation loss: {final_val:.8f}")
    print(f"Loss reduction: {(1-final_val/old_loss)*100:.2f}%")
    print("Previous parameters: 1487")
    print("Current parameters:",total)

    print("\n===== UNIFORM ATTENTION ABLATION =====")

    uniform_loss = objective(
        P,A,uniform=True
    )[0]

    print(f"Learned attention loss: {final_val:.8f}")
    print(f"Uniform attention loss: {uniform_loss:.8f}")
    print(f"Loss difference: {uniform_loss-final_val:+.8f}")
    print("ABLATION: INFERENCE ONLY")

    print("\n===== ATTENTION INSPECTION =====")

    for context in ["the ","cat ","dog ","fish","bird"]:

        p,a = predict(P,context)

        assert all(
            math.isfinite(x) and x>=0 for x in a
        )
        assert abs(sum(a)-1)<1e-9
        assert abs(sum(p)-1)<1e-9

        print(f"\nContext: {context!r}")

        for c,w in zip(context,a):
            print(
                f"  Position {c!r}: {w*100:.2f}%"
            )

        print("Next character predictions:")

        for i in sorted(
            range(V),key=lambda i:p[i],reverse=True
        )[:3]:
            print(f"  {VOCAB[i]!r}: {p[i]*100:.2f}%")

    p1,a1 = predict(P,"cat ")
    p2,a2 = predict(P,"dog ")

    assert a1 != a2
    assert p1 != p2
    assert max(a1)-min(a1)>1e-6

    print("\nDYNAMIC ATTENTION: PASS")
    print("CONTEXT DISTINCTION: PASS")

    print("\n===== POSITION ORDER TEST =====")

    p1,_ = predict(P,"abcd")
    p2,_ = predict(P,"bacd")

    assert p1 != p2
    print("POSITION SENSITIVITY: PASS")

    print("\n===== GENERATED TEXT =====")

    for seed in range(3):
        print(f"\nSample {seed+1}:")
        print(generate(P,"the ",seed=seed))

    save(P)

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
