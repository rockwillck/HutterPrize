#define RS_ENC_ONLY
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <vector>

#include "rule_stages.h"
#include "rule_stages_file.h"

namespace orig_rs {
// Wait: we test full Enc + Dec + Sicht of the NEW rule_stages.h starting from a pre-rule stream.
}

static bool ReadAll(const char* p, std::vector<uint8_t>* out) {
  FILE* f = fopen(p, "rb");
  if (!f) return false;
  fseek(f, 0, SEEK_END);
  long sz = ftell(f);
  fseek(f, 0, SEEK_SET);
  out->resize((size_t)sz);
  size_t got = fread(out->data(), 1, (size_t)sz, f);
  fclose(f);
  return got == (size_t)sz;
}

int main(int argc, char** argv) {
  if (argc < 4) {
    fprintf(stderr, "usage: %s <pre_rule_stream> <.dict> <out_encoded_stream>\n", argv[0]);
    return 2;
  }
  std::vector<uint8_t> pre, dic;
  if (!ReadAll(argv[1], &pre) || !ReadAll(argv[2], &dic)) {
    fprintf(stderr, "read failed\n");
    return 1;
  }
  rule_stages::DictSpeicher ds;
  if (!ds.FromBytes(dic.data(), dic.size())) return 1;
  size_t anfang = rule_stages::Anfang(pre);
  printf("pre_size=%zu anfang=%zu\n", pre.size(), anfang);

  rule_stages::Buf enc;
  if (!rule_stages::Enc(ds.D(), pre.data(), pre.size(), anfang, &enc)) {
    fprintf(stderr, "Enc failed\n");
    return 1;
  }
  printf("enc_size=%zu delta=%lld\n", enc.n, (long long)enc.n - (long long)pre.size());

  // 1. Batch Dec verification
  rule_stages::Buf dec;
  if (!rule_stages::Dec(ds.D(), enc.p, enc.n, anfang, &dec)) {
    fprintf(stderr, "Dec failed\n");
    return 1;
  }
  if (dec.n != pre.size() || memcmp(dec.p, pre.data(), pre.size()) != 0) {
    fprintf(stderr, "Dec MISMATCH: dec.n=%zu vs pre.size()=%zu\n", dec.n, pre.size());
    for (size_t i = 0; i < dec.n && i < pre.size(); ++i) {
      if (dec.p[i] != pre.data()[i]) {
        fprintf(stderr, "first mismatch at %zu: dec=%02x pre=%02x\n", i, dec.p[i], pre.data()[i]);
        break;
      }
    }
    return 1;
  }
  printf("Batch Dec(Enc(pre)) == pre: BIT-EXACT OK (%zu bytes)\n", pre.size());
  dec.Free();

  // 2. Online Sicht verification starting from text_start (first page anchor >= 15282095? No, Sicht starts from page text: 0 of page text, matching rule_view::Byte)
  // Note: rule_view feeds page bytes (from first anchor? Let's test Sicht directly from anchor k=71361 matching rule_view!)
  // Actually test Sicht over the exact rule region [anfang..enc.n) starting at Start(0) and feeding [anfang..enc.n)
  rule_stages::Sicht sicht;
  sicht.Init(ds.D());
  size_t out_pos = 0;
  for (size_t i = anfang - 8; i < anfang; ++i) {
    sicht.Byte(enc.p[i]);
    const uint8_t* p = nullptr;
    int nf = sicht.Frei(&p);
    if (nf > 0) out_pos += nf;
  }
  sicht.Start(8);
  const size_t base_off = anfang - 8;
  for (size_t i = anfang; i < enc.n; ++i) {
    sicht.Byte(enc.p[i]);
    if (sicht.Err()) {
      fprintf(stderr, "Sicht Err at i=%zu\n", i);
      return 1;
    }
    const uint8_t* p = nullptr;
    int nf = sicht.Frei(&p);
    if (nf > 0) {
      if (base_off + out_pos + nf > pre.size() || memcmp(p, pre.data() + base_off + out_pos, nf) != 0) {
        fprintf(stderr, "Sicht Frei MISMATCH at out_pos=%zu (i=%zu, nf=%d)\n", out_pos, i, nf);
        return 1;
      }
      out_pos += nf;
    }
  }
  sicht.Ende();
  {
    const uint8_t* p = nullptr;
    int nf = sicht.Frei(&p);
    if (nf > 0) {
      if (base_off + out_pos + nf > pre.size() || memcmp(p, pre.data() + base_off + out_pos, nf) != 0) {
        fprintf(stderr, "Sicht Ende MISMATCH at out_pos=%zu\n", out_pos);
        return 1;
      }
      out_pos += nf;
    }
  }
  if (base_off + out_pos != pre.size()) {
    fprintf(stderr, "Sicht length MISMATCH: %zu != %zu\n", base_off + out_pos, pre.size());
    return 1;
  }
  printf("Online Sicht byte-by-byte == pre: BIT-EXACT OK!\n");

  FILE* f = fopen(argv[3], "wb");
  fwrite(enc.p, 1, enc.n, f);
  fclose(f);
  enc.Free();
  ds.Free();
  return 0;
}
