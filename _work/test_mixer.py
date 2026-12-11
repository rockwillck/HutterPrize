import os
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
import time
import torch
import torch.nn as nn
import torch.nn.functional as F


class OnlineAdaptiveMixer(nn.Module):
    """Fast online-trained gating MLP blending TF + GPUSemCache + Match + PPM."""

    def __init__(self, n_feats: int = 11, hidden: int = 32, lr: float = 0.015):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_feats, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 5),  # [g_tf, g_sem, g_match, g_ppm, raw_sem_temp]
        )
        with torch.no_grad():
            self.net[2].bias.copy_(torch.tensor([1.6, -0.4, -0.2, -0.2, 0.0]))
        self.opt = torch.optim.Adam(self.parameters(), lr=lr)

    def build_meta(
        self,
        probs_tf: torch.Tensor,         # [N, V] float32
        sem_sims: torch.Tensor | None,  # [N, S] or None
        ctx_feats: torch.Tensor,        # [N, 8] float32
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        N = probs_tf.size(0)
        dev = probs_tf.device
        tf_p1 = probs_tf.max(dim=-1, keepdim=True).values

        if sem_sims is not None:
            sem_max = sem_sims[:, 0:1].clamp(0.0, 1.0)
            sem_gap = (sem_sims[:, 0:1] - sem_sims[:, -1:]).clamp(0.0, 1.0)
            has_sem = True
        else:
            sem_max = torch.zeros((N, 1), device=dev, dtype=torch.float32)
            sem_gap = sem_max
            has_sem = False

        feats = torch.cat([tf_p1, sem_max, sem_gap, ctx_feats], dim=-1)  # [N, 11]
        out = self.net(feats)
        gate_logits = out[:, :4].clone()
        if not has_sem:
            gate_logits[:, 1] = -1e4
        has_match = ctx_feats[:, 1] > 0.5
        gate_logits[:, 2] = torch.where(has_match, gate_logits[:, 2], torch.full_like(gate_logits[:, 2], -1e4))
        has_ppm = ctx_feats[:, 4] > 1e-6
        gate_logits[:, 3] = torch.where(has_ppm, gate_logits[:, 3], torch.full_like(gate_logits[:, 3], -1e4))

        w = F.softmax(gate_logits, dim=-1)
        sem_inv_temp = 4.0 + 24.0 * torch.sigmoid(out[:, 4:5])
        return w, sem_inv_temp, feats, tf_p1

    @torch.no_grad()
    def predict_dense(
        self,
        probs_tf: torch.Tensor,         # [N, V] float32
        sem_toks: torch.Tensor | None,
        sem_sims: torch.Tensor | None,
        match_tok: torch.Tensor,        # [N] int64
        ppm_toks: torch.Tensor,         # [N, C] int64
        ppm_probs: torch.Tensor,        # [N, C] float32
        ctx_feats: torch.Tensor,        # [N, 8] float32
    ) -> tuple[torch.Tensor, tuple[float, float, float]]:
        w, sem_inv_temp, _, _ = self.build_meta(probs_tf, sem_sims, ctx_feats)
        w_tf, w_sem, w_match, w_ppm = w[:, 0:1], w[:, 1:2], w[:, 2:3], w[:, 3:4]

        ppm_sum = ppm_probs.sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
        tf_coef = w_tf + w_ppm * (1.0 - ppm_sum)

        idx_parts = [ppm_toks.clamp(min=0), match_tok.clamp(min=0).unsqueeze(-1)]
        val_parts = [ppm_probs * w_ppm, w_match]
        if sem_sims is not None and sem_toks is not None:
            sem_w = F.softmax(sem_sims * sem_inv_temp, dim=-1) * w_sem
            idx_parts.append(sem_toks)
            val_parts.append(sem_w)

        all_idx = torch.cat(idx_parts, dim=1)
        all_val = torch.cat(val_parts, dim=1)
        mixed = probs_tf * tf_coef
        mixed.scatter_add_(1, all_idx, all_val)
        return mixed, (float(w_sem.mean().item()), float(w_match.mean().item()), float(w_ppm.mean().item()))

    def step_score_and_update(
        self,
        probs_tf: torch.Tensor,         # [N, V] float32 (detached)
        sem_toks: torch.Tensor | None,
        sem_sims: torch.Tensor | None,
        match_tok: torch.Tensor,        # [N] int64
        ppm_toks: torch.Tensor,         # [N, C] int64
        ppm_probs: torch.Tensor,        # [N, C] float32
        ctx_feats: torch.Tensor,        # [N, 8] float32
        targets: torch.Tensor,          # [N] int64
        valid_mask: torch.Tensor,       # [N] bool
        train: bool = True,
    ) -> tuple[torch.Tensor, tuple[float, float, float]]:
        """Computes exact mixed p(target) AND optionally updates mixer weights (all in O(N*17), zero [N,V] autograd)."""
        with torch.set_grad_enabled(train):
            w, sem_inv_temp, _, _ = self.build_meta(probs_tf, sem_sims, ctx_feats)
            y = targets.unsqueeze(-1)
            with torch.no_grad():
                p_tf_y = probs_tf.gather(1, y)
                p_match_y = ((match_tok.unsqueeze(-1) == y) & (ctx_feats[:, 1:2] > 0.5)).float()
                p_ppm_y = (ppm_probs * (ppm_toks == y).float()).sum(dim=-1, keepdim=True)
                ppm_sum = ppm_probs.sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
                if sem_toks is not None:
                    sem_hit = (sem_toks == y).float()

            p_mix_y = (w[:, 0:1] + w[:, 3:4] * (1.0 - ppm_sum)) * p_tf_y + w[:, 2:3] * p_match_y + w[:, 3:4] * p_ppm_y
            if sem_sims is not None and sem_toks is not None:
                sem_w = F.softmax(sem_sims * sem_inv_temp, dim=-1)
                p_sem_y = (sem_w * sem_hit).sum(dim=-1, keepdim=True)
                p_mix_y = p_mix_y + w[:, 1:2] * p_sem_y

            p_y = p_mix_y.squeeze(-1).detach()
            if train and torch.any(valid_mask):
                self.opt.zero_grad(set_to_none=True)
                loss = -torch.log(p_mix_y.squeeze(-1).clamp_min(1e-7))[valid_mask].mean()
                loss.backward()
                self.opt.step()

        return p_y, (float(w[:, 1].mean().item()), float(w[:, 2].mean().item()), float(w[:, 3].mean().item()))


if __name__ == "__main__":
    torch.manual_seed(0)
    N, V, S, C = 2048, 16384, 8, 8
    mixer = OnlineAdaptiveMixer().cuda()
    probs_tf = F.softmax(torch.randn(N, V, device="cuda"), dim=-1)
    sem_toks = torch.randint(0, V, (N, S), device="cuda")
    sem_sims = torch.rand(N, S, device="cuda").sort(descending=True).values * 0.4 + 0.5
    match_tok = torch.randint(0, V, (N,), device="cuda")
    ppm_toks = torch.randint(0, V, (N, C), device="cuda")
    ppm_probs = torch.rand(N, C, device="cuda")
    ppm_probs = ppm_probs / ppm_probs.sum(dim=-1, keepdim=True) * 0.7
    ctx_feats = torch.rand(N, 8, device="cuda")
    ctx_feats[:, 1] = 1.0
    ctx_feats[:, 4] = ppm_probs.sum(dim=-1)
    tgt = torch.randint(0, V, (N,), device="cuda")
    valid = torch.ones(N, dtype=torch.bool, device="cuda")

    mixed, st = mixer.predict_dense(probs_tf, sem_toks, sem_sims, match_tok, ppm_toks, ppm_probs, ctx_feats)
    p_y, _ = mixer.step_score_and_update(probs_tf, sem_toks, sem_sims, match_tok, ppm_toks, ppm_probs, ctx_feats, tgt, valid, train=False)
    dense_y = mixed.gather(1, tgt.unsqueeze(-1)).squeeze(-1)
    print(f"sum_err={(mixed.sum(-1)-1).abs().max().item():.2e}, exact_y_diff={(dense_y-p_y).abs().max().item():.2e}")

    for _ in range(5):
        mixer.step_score_and_update(probs_tf, sem_toks, sem_sims, match_tok, ppm_toks, ppm_probs, ctx_feats, tgt, valid, train=True)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(50):
        mixer.step_score_and_update(probs_tf, sem_toks, sem_sims, match_tok, ppm_toks, ppm_probs, ctx_feats, tgt, valid, train=True)
    torch.cuda.synchronize()
    print(f"eval+update (no dense scatter): {(time.time()-t0)/50*1000:.2f} ms/iter")

    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(50):
        mixed, _ = mixer.predict_dense(probs_tf, sem_toks, sem_sims, match_tok, ppm_toks, ppm_probs, ctx_feats)
        mixer.step_score_and_update(probs_tf, sem_toks, sem_sims, match_tok, ppm_toks, ppm_probs, ctx_feats, tgt, valid, train=True)
    torch.cuda.synchronize()
    print(f"dense predict+update (.p3n write): {(time.time()-t0)/50*1000:.2f} ms/iter")
