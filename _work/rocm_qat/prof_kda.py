import os
os.environ.setdefault("TFT_GEOMETRY", "poc8m_w2048")
os.environ.setdefault("ZCTX_ARM", "pkd")
os.environ.setdefault("ZCTX_SEED", "20260901")
os.environ.setdefault("PK_LAST_X0ROW", "1")
os.environ.setdefault("PK_REDIRMERGE", "1")
os.environ.setdefault("PK_SLOT_DIM", "16")

import dataclasses, json, sys, time, torch
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
TRAIN_TF = os.path.join(WORK, "cmix-neif-src", "training", "tf")
for p in (HERE, os.path.join(HERE, "fla_shim"), os.path.join(TRAIN_TF, "tree_upstream"), os.path.join(TRAIN_TF, "tree_overlay"), os.path.join(TRAIN_TF, "2_package"), os.path.join(TRAIN_TF, "3_train"), os.path.join(TRAIN_TF, "3_train", "tree")):
    sys.path.insert(0, p)
os.environ["TFT_TREE"] = os.path.join(TRAIN_TF, "tree_overlay")
import rx3a

dev = torch.device("cuda")
cfgj = json.load(open(os.path.join(HERE, "cfg_rocm_qat.json")))
raw, _ = rx3a.build_model(cfgj, "qat", dev, main=False)
rx3a.load_init(raw, os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"), strict=False, device=dev, main=False)
rx3a.install_mixed(raw, os.path.join(HERE, "roundtrip_out", "qrow.npz"), main=False)
raw.train()

for gckpt, bs in [(False, (8, 12)), (True, (16, 24))]:
    raw.cfg = dataclasses.replace(raw.cfg, gradient_checkpointing=gckpt)
    for b in raw.blocks:
        b.cfg = raw.cfg
    for B in bs:
        xb = torch.randint(0, 208, (B, 2048), device=dev, dtype=torch.int64)
        yb = torch.randint(0, 208, (B, 2048), device=dev, dtype=torch.int64)
        mb = torch.ones((B, 2048), device=dev, dtype=torch.bool)
        pb = torch.full((B, 2048, 208), 1.0 / 208, device=dev, dtype=torch.float16)
        loss = raw(input_tokens=xb, priors=pb, loss_mask=mb, output_tokens=yb, cumulative_sequence_lengths=None, override_window_size=None)
        loss.backward()
        raw.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(3):
            loss = raw(input_tokens=xb, priors=pb, loss_mask=mb, output_tokens=yb, cumulative_sequence_lengths=None, override_window_size=None)
            loss.backward()
            raw.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / 3.0
        print(f"gckpt={str(gckpt):5s} B={B:2d}: {dt:.3f}s/step => {(B*2048)/dt:,.0f} tok/s | peak={torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)

# Op breakdown at B=12, gckpt=False
raw.cfg = dataclasses.replace(raw.cfg, gradient_checkpointing=False)
for b in raw.blocks:
    b.cfg = raw.cfg
timers = {"kda": 0.0, "van": 0.0, "mlp": 0.0, "unemb": 0.0}
hooks = []
def wrap(mod, key):
    st = [0.0]
    def pre(_m, _a): torch.cuda.synchronize(); st[0] = time.perf_counter()
    def post(_m, _a, _o): torch.cuda.synchronize(); timers[key] += time.perf_counter() - st[0]
    hooks.append(mod.register_forward_pre_hook(pre))
    hooks.append(mod.register_forward_hook(post))
for i, blk in enumerate(raw.blocks):
    wrap(blk.attention, "kda" if (i % 4 != 3) else "van")
    wrap(blk.mlp, "mlp")
wrap(raw.unembedding, "unemb")

xb = torch.randint(0, 208, (12, 2048), device=dev, dtype=torch.int64)
pb = torch.full((12, 2048, 208), 1.0 / 208, device=dev, dtype=torch.float16)
torch.cuda.synchronize(); t0 = time.perf_counter()
out = raw.compute_logits(input_tokens=xb, priors=pb, cumulative_sequence_lengths=None, override_window_size=None)
torch.cuda.synchronize(); fwd_tot = time.perf_counter() - t0
t1 = time.perf_counter(); out.float().sum().backward(); torch.cuda.synchronize(); bwd_tot = time.perf_counter() - t1
print(f"PROFILE B=12 fwd={fwd_tot:.3f}s (kda={timers['kda']:.3f}s, van={timers['van']:.3f}s, mlp={timers['mlp']:.3f}s, unemb={timers['unemb']:.3f}s) | bwd={bwd_tot:.3f}s", flush=True)
