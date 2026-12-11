#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "tf1/opt/model_opt.h"
#include "tf1/tf1_paket.h"

struct Doc {
  int32_t L = 0;
  std::vector<uint8_t> tok, y, mask;
  std::vector<int32_t> p1, p2, mb, mc;
  std::vector<uint16_t> pri;
};

static std::vector<Doc> LoadDocs(const char* path) {
  FILE* f = std::fopen(path, "rb");
  if (!f) { std::fprintf(stderr, "Failed to open %s\n", path); std::exit(2); }
  int32_t n_docs = 0;
  if (std::fread(&n_docs, sizeof(int32_t), 1, f) != 1) std::exit(3);
  std::vector<Doc> docs(n_docs);
  for (int i = 0; i < n_docs; ++i) {
    Doc& d = docs[i];
    if (std::fread(&d.L, sizeof(int32_t), 1, f) != 1) std::exit(4);
    int L = d.L;
    d.tok.resize(L); d.p1.resize(L); d.p2.resize(L); d.mb.resize(L); d.mc.resize(L);
    d.y.resize(L); d.mask.resize(L); d.pri.resize((size_t)L * 208);
    if (std::fread(d.tok.data(), 1, L, f) != (size_t)L) std::exit(5);
    if (std::fread(d.p1.data(), sizeof(int32_t), L, f) != (size_t)L) std::exit(5);
    if (std::fread(d.p2.data(), sizeof(int32_t), L, f) != (size_t)L) std::exit(5);
    if (std::fread(d.mb.data(), sizeof(int32_t), L, f) != (size_t)L) std::exit(5);
    if (std::fread(d.mc.data(), sizeof(int32_t), L, f) != (size_t)L) std::exit(5);
    if (std::fread(d.y.data(), 1, L, f) != (size_t)L) std::exit(5);
    if (std::fread(d.mask.data(), 1, L, f) != (size_t)L) std::exit(5);
    if (std::fread(d.pri.data(), sizeof(uint16_t), (size_t)L * 208, f) != (size_t)L * 208) std::exit(5);
  }
  std::fclose(f);
  return docs;
}

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "Usage: %s <name> <weights_path> <docs.bin> [--save-ref <ref.bin> | --ref <ref.bin>]\n", argv[0]);
    return 1;
  }
  const char* name = argv[1];
  const char* weights = argv[2];
  const char* docs_path = argv[3];
  const char* save_ref = nullptr;
  const char* load_ref = nullptr;
  for (int i = 4; i + 1 < argc; i += 2) {
    if (std::strcmp(argv[i], "--save-ref") == 0) save_ref = argv[i + 1];
    else if (std::strcmp(argv[i], "--ref") == 0) load_ref = argv[i + 1];
  }

  auto docs = LoadDocs(docs_path);
  fx2::opt::TransformerOpt opt(weights, fx2::opt::AttnKind::KVI8);
  const int H = fx2::opt::TransformerOpt::hidden_size();

  std::vector<float> ref_hid;
  if (load_ref) {
    FILE* rf = std::fopen(load_ref, "rb");
    if (!rf) { std::fprintf(stderr, "Cannot open ref %s\n", load_ref); return 2; }
    std::fseek(rf, 0, SEEK_END);
    long sz = std::ftell(rf);
    std::fseek(rf, 0, SEEK_SET);
    ref_hid.resize(sz / sizeof(float));
    if (std::fread(ref_hid.data(), sizeof(float), ref_hid.size(), rf) != ref_hid.size()) return 3;
    std::fclose(rf);
  }
  std::vector<float> out_hid;

  double bits_sum = 0.0;
  double cos_sum = 0.0;
  double mse_sum = 0.0;
  int64_t n_scored = 0;
  std::vector<float> probs(208, 0.0f);

  for (const auto& d : docs) {
    opt.begin_article(0);
    for (int t = 0; t < d.L; ++t) {
      fx2::PaketChannels ch;
      ch.prev1 = d.p1[t];
      ch.prev2 = d.p2[t];
      ch.match_byte = d.mb[t];
      ch.match_class = d.mc[t];
      opt.step(d.tok[t], &d.pri[(size_t)t * 208], probs.data(), ch);
      if (d.mask[t]) {
        double p = probs[d.y[t]];
        if (p < 1e-12) p = 1e-12;
        bits_sum += -std::log2(p);
        const float* h = opt.last_hidden();
        if (save_ref && h) {
          out_hid.insert(out_hid.end(), h, h + H);
        }
        if (load_ref && h) {
          const float* r = &ref_hid[(size_t)n_scored * H];
          double dot = 0.0, nh = 0.0, nr = 0.0, sq = 0.0;
          for (int j = 0; j < H; ++j) {
            double hj = h[j], rj = r[j];
            dot += hj * rj;
            nh += hj * hj;
            nr += rj * rj;
            double diff = hj - rj;
            sq += diff * diff;
          }
          cos_sum += dot / (std::sqrt(nh * nr) + 1e-12);
          mse_sum += sq / (double)H;
        }
        n_scored++;
      }
    }
  }

  if (save_ref) {
    FILE* sf = std::fopen(save_ref, "wb");
    std::fwrite(out_hid.data(), sizeof(float), out_hid.size(), sf);
    std::fclose(sf);
  }

  double bpb = bits_sum / (double)n_scored;
  double cos_xn = load_ref ? (cos_sum / (double)n_scored) : 1.0;
  double mse_xn = load_ref ? (mse_sum / (double)n_scored) : 0.0;
  std::printf("[CPP] %-11s | scored=%lld | cpp_bpb=%.5f | cpp_cos_xn=%.5f | cpp_mse_xn=%.5f\n",
              name, (long long)n_scored, bpb, cos_xn, mse_xn);
  return 0;
}
