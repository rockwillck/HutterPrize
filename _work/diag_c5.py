import sys, os, struct, lzma, math
import numpy as np

sys.path.insert(0, os.path.join("_work", "cmix-neif-src", "training", "tf", "3_train", "export", "np2"))
sys.path.insert(0, os.path.join("_work", "cmix-neif-src", "training", "tf", "3_train", "export", "export4"))
import np2_container as np2

c5_path = os.path.join("_work", "cmix-neif-src", "weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5")
with open(c5_path, "rb") as f:
    raw = f.read()
magic = raw[:8]
n, nA, lenA, K = struct.unpack("<4I", raw[8:24])
print(f"File size={len(raw):,} B | magic={magic!r} | n={n} nA={nA} lenA={lenA:,} lenTail={len(raw)-24-lenA:,} K(bits-back)={K:,} B")

ents = np2.read_container(c5_path)
by_name = {e.name: e for e in ents}

def bf16_f32(b):
    return (b.astype(np.uint32) << 16).view(np.float32)

# Check bits-back capacity on groups
gs_fw0 = np2.np_groups(ents, False, True)
gs_fw1 = np2.np_groups(ents, True, True)
print("np_groups(with_fw=False) count:", len(gs_fw0), "| with_fw=True:", len(gs_fw1))
cap_bits = sum(math.lgamma(g.n + 1) / math.log(2.0) for g in gs_fw1)
print(f"Total bits-back permutation capacity across {len(gs_fw1)} groups = {cap_bits/8:,.0f} B (vs carried K={K:,} B)")

# Group raw .q arrays & test LZMA-9
mlp_q = np.concatenate([e.a.ravel() for e in ents if e.code == 0 and ".mlp." in e.name])
nonmlp_q = np.concatenate([e.a.ravel() for e in ents if e.code == 0 and ".mlp." not in e.name])
all_q = np.concatenate([mlp_q, nonmlp_q])
mlp_q_T = np.concatenate([e.m2().T.ravel() for e in ents if e.code == 0 and ".mlp." in e.name])

def lzma_sz(b):
    return len(lzma.compress(b, preset=9))

print(f"Raw int8 MLP={len(mlp_q):,} B -> LZMA-9={lzma_sz(mlp_q.tobytes()):,} B | col-major={lzma_sz(mlp_q_T.tobytes()):,} B")
print(f"Raw int8 NonMLP={len(nonmlp_q):,} B -> LZMA-9={lzma_sz(nonmlp_q.tobytes()):,} B")
print(f"Total int8 All={len(all_q):,} B -> LZMA-9={lzma_sz(all_q.tobytes()):,} B")

# Conditional H(q[r,c] | q[r,c-1]) and H(q[r,c] | q[r-1,c]) on MLP matrices
pairs_h = 0
pairs_v = 0
h_counts_h = np.zeros((15, 15), dtype=np.int64)
h_counts_v = np.zeros((15, 15), dtype=np.int64)
for l in range(16):
    for kind in ("up", "down"):
        m = by_name[f"blocks.{l}.mlp.{kind}.weight.q"].m2().astype(np.int64) + 7
        a, b = m[:, :-1].ravel(), m[:, 1:].ravel()
        np.add.at(h_counts_h, (a, b), 1)
        c, d = m[:-1, :].ravel(), m[1:, :].ravel()
        np.add.at(h_counts_v, (c, d), 1)

def cond_ent(mat):
    tot = mat.sum()
    row = mat.sum(axis=1, keepdims=True)
    p_xy = mat / tot
    p_y_x = np.divide(mat, np.maximum(1, row), out=np.zeros_like(mat, dtype=np.float64), where=mat > 0)
    mask = mat > 0
    return float(-(p_xy[mask] * np.log2(p_y_x[mask])).sum())

print(f"MLP cond entropy: H(row-prev)={cond_ent(h_counts_h):.4f} b/p, H(col-prev)={cond_ent(h_counts_v):.4f} b/p")

# Bottom-10/20/30% MLP neuron zeroing simulation
scores = []
for l in range(16):
    up_q = by_name[f"blocks.{l}.mlp.up.weight.q"].a.astype(np.float32)
    up_s = bf16_f32(by_name[f"blocks.{l}.mlp.up.weight.scale"].a)[:, None]
    dn_q = by_name[f"blocks.{l}.mlp.down.weight.q"].a.astype(np.float32)
    dn_s = bf16_f32(by_name[f"blocks.{l}.mlp.down.weight.scale"].a)[:, None]
    sc = np.linalg.norm(up_q * up_s, axis=1) * np.linalg.norm(dn_q * dn_s, axis=0)
    scores.append(sc)
cat_sc = np.concatenate(scores)
for pct in (10, 20, 30):
    thr = np.percentile(cat_sc, pct)
    kept = [by_name[f"blocks.{l}.mlp.up.weight.q"].a[scores[l] > thr].ravel() for l in range(16)] + \
           [by_name[f"blocks.{l}.mlp.down.weight.q"].a[:, scores[l] > thr].ravel() for l in range(16)]
    kept_arr = np.concatenate(kept)
    vals, cnts = np.unique(kept_arr, return_counts=True)
    p = cnts / cnts.sum()
    h0 = float(-(p * np.log2(p)).sum())
    kept_bytes = kept_arr.size * h0 / 8.0
    orig_bytes = len(mlp_q) * 3.202 / 8.0
    saved = orig_bytes - kept_bytes
    print(f"Prune {pct}% weak MLP neurons: kept={kept_arr.size:,} H0={h0:.3f} b/p -> est_MLP={kept_bytes/1024:.1f} KB (save ~{saved/1024:.1f} KB/copy = ~{2*saved/1024:.1f} KB in S)")

# 3-bit clamp simulation (clamp [-7..7] -> [-3..3] rescaled)
vals3 = np.clip(np.round(mlp_q / 2.0), -3, 3).astype(np.int8)
v3, c3 = np.unique(vals3, return_counts=True)
p3 = c3 / c3.sum()
h3 = float(-(p3 * np.log2(p3)).sum())
print(f"Clamp MLP to 3-bit [-3..3] (round(q/2)): H0={h3:.3f} b/p -> save ~{len(mlp_q)*(3.202-h3)/8/1024:.1f} KB/copy = ~{2*len(mlp_q)*(3.202-h3)/8/1024:.1f} KB in S")
