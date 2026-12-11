import sys, os
import numpy as np

sys.path.insert(0, os.path.join("_work", "cmix-neif-src", "training", "tf", "3_train", "export", "np2"))
import np2_container as np2

c5_path = os.path.join("_work", "cmix-neif-src", "weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5")
base_ents = np2.read_container(c5_path)
by_name = {e.name: e for e in base_ents}

def bf16_f32(b):
    return (b.astype(np.uint32) << 16).view(np.float32)

scores = []
for l in range(16):
    up_q = by_name[f"blocks.{l}.mlp.up.weight.q"].a.astype(np.float32)
    up_s = bf16_f32(by_name[f"blocks.{l}.mlp.up.weight.scale"].a)[:, None]
    dn_q = by_name[f"blocks.{l}.mlp.down.weight.q"].a.astype(np.float32)
    dn_s = bf16_f32(by_name[f"blocks.{l}.mlp.down.weight.scale"].a)[:, None]
    sc = np.linalg.norm(up_q * up_s, axis=1) * np.linalg.norm(dn_q * dn_s, axis=0)
    scores.append(sc)
cat_sc = np.concatenate(scores)

for pct, out_name in [(15, "_work/prune15.c5"), (25, "_work/prune25.c5")]:
    thr = np.percentile(cat_sc, pct)
    es = [np2.Ent(e.name, e.code, e.a) for e in base_ents]
    bmap = {e.name: e for e in es}
    kept_counts = []
    for l in range(16):
        sc = scores[l]
        raw_keep = int((sc > thr).sum())
        # Round down to multiple of 64, min 64, max 1024
        k = max(64, min(1024, (raw_keep // 64) * 64))
        idx = np.sort(np.argsort(-sc)[:k])
        kept_counts.append(k)
        up_q = bmap[f"blocks.{l}.mlp.up.weight.q"]
        up_s = bmap[f"blocks.{l}.mlp.up.weight.scale"]
        dn_q = bmap[f"blocks.{l}.mlp.down.weight.q"]
        up_q.a = np.ascontiguousarray(up_q.a[idx, :])
        up_s.a = np.ascontiguousarray(up_s.a[idx])
        dn_q.a = np.ascontiguousarray(dn_q.a[:, idx])
    gs = np2.np_groups(es, True, True)
    blob, K, perm = np2.encode_np(es, True, gs, True)
    with open(out_name, "wb") as f:
        f.write(blob)
    back = np2.read_container(out_name)
    assert len(back) == len(perm) and all(b.same(p) for b, p in zip(back, perm)), "verify failed"
    base_sz = os.path.getsize(c5_path)
    diff = len(blob) - base_sz
    print(f"{out_name}: {len(blob):,} B ({diff:+,d} B/copy = {2*diff:+,d} B in S) K={K:,} | kept={kept_counts} (sum={sum(kept_counts)}/16384)")
