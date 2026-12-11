"""Front 1A: Exact online per-bit AdaGrad TTA benchmark on frozen BITLSTM v8 hidden states."""
import os
import subprocess
import sys
import tempfile
import time
import numpy as np
import torch

BITL_DIR = r"c:\Users\William Choi-Kim\Desktop\Hutter\_work\bitl_v8"
STORE_DIR = r"c:\Users\William Choi-Kim\Desktop\Hutter\_work\pk2_v8\all"
RUNS_DIR = r"c:\Users\William Choi-Kim\Desktop\Hutter\_work\bitl_v8_runs"

CPP_SRC = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

struct Config {
  int mode;     // 0 = shared wout[48]+bout, 1 = per-bitpos wout[8][48]+bout[8]
  double lr;
  double decay; // L2 anchor toward w0/b0 per step
};

int main(int argc, char** argv) {
  const char* path = argv[1];
  FILE* f = std::fopen(path, "rb");
  if (!f) return 2;
  int32_t T = 0, C = 0;
  std::fread(&T, 4, 1, f);
  std::fread(&C, 4, 1, f);
  std::vector<float> w0(C), b0_v(1);
  std::fread(w0.data(), 4, C, f);
  std::fread(b0_v.data(), 4, 1, f);
  double b0 = b0_v[0];

  std::vector<float> H((size_t)T * C);
  std::vector<float> tt(T);
  std::vector<uint16_t> bp(T);
  std::vector<uint8_t> bit(T), ovr(T), bpos(T);
  std::fread(H.data(), 4, (size_t)T * C, f);
  std::fread(tt.data(), 4, T, f);
  std::fread(bp.data(), 2, T, f);
  std::fread(bit.data(), 1, T, f);
  std::fread(ovr.data(), 1, T, f);
  std::fread(bpos.data(), 1, T, f);
  std::fclose(f);

  std::vector<Config> cfgs;
  cfgs.push_back({-1, 0.0, 0.0}); // frozen baseline
  for (int mode : {0, 1}) {
    for (double lr : {1e-3, 3e-3, 1e-2, 3e-2, 1e-1}) {
      cfgs.push_back({mode, lr, 0.0});
    }
    cfgs.push_back({mode, 3e-2, 1e-3});
    cfgs.push_back({mode, 1e-2, 1e-3});
  }

  for (const auto& cfg : cfgs) {
    int G = (cfg.mode == 1) ? 8 : 1;
    std::vector<double> w(G * C), g2w(G * C, 1.0);
    std::vector<double> b(G, b0), g2b(G, 1.0);
    for (int g = 0; g < G; ++g)
      for (int c = 0; c < C; ++c) w[g * C + c] = w0[c];

    double sb = 0.0, sh = 0.0;
    for (int32_t t = 0; t < T; ++t) {
      const float* h = H.data() + (size_t)t * C;
      int g = (cfg.mode == 1) ? (bpos[t] & 7) : 0;
      double d = b[g];
      for (int c = 0; c < C; ++c) d += w[g * C + c] * (double)h[c];
      if (d > 12.0) d = 12.0;
      if (d < -12.0) d = -12.0;

      double pb = (double)bp[t] / 65536.0;
      double ph;
      if (ovr[t]) {
        ph = pb;
      } else {
        double pnew = 1.0 / (1.0 + std::exp(-((double)tt[t] + d)));
        double q = std::floor(65534.0 * pnew + 1.0);
        if (q < 1.0) q = 1.0;
        if (q > 65535.0) q = 65535.0;
        ph = q / 65536.0;
      }
      int y = bit[t];
      sb += -std::log2(y ? pb : (1.0 - pb));
      sh += -std::log2(y ? ph : (1.0 - ph));

      if (cfg.mode >= 0 && !ovr[t]) {
        double p_pred = 1.0 / (1.0 + std::exp(-((double)tt[t] + d)));
        double grad = p_pred - (double)y;
        double gb = grad + cfg.decay * (b[g] - b0);
        g2b[g] += gb * gb;
        b[g] -= (cfg.lr / std::sqrt(g2b[g])) * gb;
        for (int c = 0; c < C; ++c) {
          double gw = grad * (double)h[c] + cfg.decay * (w[g * C + c] - w0[c]);
          int idx = g * C + c;
          g2w[idx] += gw * gw;
          w[idx] -= (cfg.lr / std::sqrt(g2w[idx])) * gw;
        }
      }
    }
    double dB = (sh - sb) / 8.0;
    std::printf("mode=%2d lr=%g decay=%g -> delta_B=%+.1f (head_B=%.1f)\n",
                cfg.mode, cfg.lr, cfg.decay, dB, sh / 8.0);
  }
  return 0;
}
"""


def dump_and_run_slice(name: str, blob_path: str, F0: int, T0: int, cpp_bin_wsl: str):
    import tb_train_v8 as t  # noqa: E402

    torch.backends.cudnn.enabled = False
    dev = torch.device("cuda")
    S = t.StorePK2(STORE_DIR)
    blob = t.blob_read(blob_path)
    arm = t.ArmV8(name, cells=blob["C"], n1=blob["n1"], nhid=32, use_sse=True)
    m = t.KopfV8(arm).load_blob(blob).to(dev).eval()

    L = T0 - F0
    C = blob["C"]
    tmp_win = os.path.join(tempfile.gettempdir(), f"tta_{name}.bin")
    t0 = time.time()
    with open(tmp_win, "wb") as f:
        f.write(np.array([L, C], dtype=np.int32).tobytes())
        f.write(blob["wout"].astype(np.float32).tobytes())
        f.write(blob["bout"].astype(np.float32).tobytes())

        H_all = np.empty((L, C), dtype=np.float32)
        tt_all = np.empty((L,), dtype=np.float32)
        bp_all = np.empty((L,), dtype=np.uint16)
        bit_all = np.empty((L,), dtype=np.uint8)
        ovr_all = np.empty((L,), dtype=np.uint8)
        bpos_all = np.empty((L,), dtype=np.uint8)

        # Batched GPU with 2048-bit warmup (proven 0.000000 B exact vs B=1) for ~100x faster extraction
        W = 1024
        warmup = 2048
        B_ev = 256
        seg_len = (L + B_ev - 1) // B_ev
        a_t = torch.tensor([F0 + k * seg_len for k in range(B_ev) if F0 + k * seg_len < T0], dtype=torch.int64)
        b_t = torch.clamp(a_t + seg_len, max=T0)
        run_start = torch.clamp(a_t - warmup, min=F0)
        run_start[0] = F0
        n_steps = int(((b_t - run_start).max().item() + W - 1) // W)
        B_act = len(a_t)
        h_segs = [[] for _ in range(B_act)]
        tt_segs = [[] for _ in range(B_act)]
        bp_segs = [[] for _ in range(B_act)]
        bit_segs = [[] for _ in range(B_act)]
        ovr_segs = [[] for _ in range(B_act)]
        bpos_segs = [[] for _ in range(B_act)]

        hc = None
        w_off = torch.arange(W, dtype=torch.int64)[None, :]
        with torch.no_grad():
            for s in range(n_steps):
                starts = run_start + s * W
                x, tt, bp, bit, ovr, _ = t.make_batch(S, arm, starts, W, F0, T0, dev, vorbit_reset=(s == 0))
                z = m.inp(x)
                a = z * torch.sigmoid(z)
                h, hc = m.lstm(a, hc)
                hc = (hc[0].contiguous(), hc[1].contiguous())
                bp_oh = x[:, :, arm.n1keep + 4 : arm.n1keep + 12].argmax(dim=-1)
                abs_pos = starts[:, None] + w_off
                h_c = h.cpu().numpy()
                tt_c = tt.cpu().numpy()
                bp_c = bp.cpu().numpy().astype(np.uint16)
                bit_c = bit.cpu().numpy().astype(np.uint8)
                ovr_c = ovr.cpu().numpy().astype(np.uint8)
                bpos_c = bp_oh.cpu().numpy().astype(np.uint8)
                for k in range(B_act):
                    lo_p = int(max(starts[k].item(), a_t[k].item()))
                    hi_p = int(min(starts[k].item() + W, b_t[k].item()))
                    if lo_p < hi_p:
                        j0 = lo_p - int(starts[k].item())
                        j1 = hi_p - int(starts[k].item())
                        h_segs[k].append(h_c[k, j0:j1])
                        tt_segs[k].append(tt_c[k, j0:j1])
                        bp_segs[k].append(bp_c[k, j0:j1])
                        bit_segs[k].append(bit_c[k, j0:j1])
                        ovr_segs[k].append(ovr_c[k, j0:j1])
                        bpos_segs[k].append(bpos_c[k, j0:j1])

        pos = 0
        for k in range(B_act):
            hk = np.concatenate(h_segs[k], axis=0)
            m_k = len(hk)
            H_all[pos : pos + m_k] = hk
            tt_all[pos : pos + m_k] = np.concatenate(tt_segs[k])
            bp_all[pos : pos + m_k] = np.concatenate(bp_segs[k])
            bit_all[pos : pos + m_k] = np.concatenate(bit_segs[k])
            ovr_all[pos : pos + m_k] = np.concatenate(ovr_segs[k])
            bpos_all[pos : pos + m_k] = np.concatenate(bpos_segs[k])
            pos += m_k
        assert pos == L, (pos, L)

        f.write(H_all.tobytes())
        f.write(tt_all.tobytes())
        f.write(bp_all.tobytes())
        f.write(bit_all.tobytes())
        f.write(ovr_all.tobytes())
        f.write(bpos_all.tobytes())

    wsl_path = "/mnt/c/" + tmp_win[3:].replace("\\", "/")
    print(f"=== {name} [{F0}, {T0}) L={L:,} dumped in {time.time()-t0:.1f}s ===", flush=True)
    subprocess.run(["wsl", "-d", "Ubuntu", "--", cpp_bin_wsl, wsl_path], check=True)
    os.remove(tmp_win)


if __name__ == "__main__":
    sys.path.insert(0, BITL_DIR)
    cpp_wsl = "/tmp/bitl_tta_eval"
    src_wsl = "/tmp/bitl_tta_eval.cpp"
    subprocess.run(["wsl", "-d", "Ubuntu", "--", "bash", "-c", f"cat > {src_wsl}"], input=CPP_SRC.encode(), check=True)
    subprocess.run(["wsl", "-d", "Ubuntu", "--", "clang++-18", "-O3", "-march=native", src_wsl, "-o", cpp_wsl], check=True)
    dump_and_run_slice("text1_50M", os.path.join(RUNS_DIR, "text1_c48_q3_best.nblb"), 30979072, 30979072 + 50_000_000, cpp_wsl)
    dump_and_run_slice("text2_50M", os.path.join(RUNS_DIR, "text2_c48_q3_best.nblb"), 1053643776, 1053643776 + 50_000_000, cpp_wsl)
