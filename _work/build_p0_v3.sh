#!/usr/bin/env bash
set -euo pipefail
rm -rf ~/hutter_work/build_p0_v3
cp -a ~/hutter_work/build_p0_v2 ~/hutter_work/build_p0_v3
cd ~/hutter_work/build_p0_v3

python3 - <<'PY'
path = "src/tf1/weights_io_compressed.cpp"
with open(path, "r") as f:
    src = f.read()

reps = [
    (
        "  ENC_BF16C = 8,  // v5: row scale, trees per canonical name\n"
        "  ENC_F32HC = 10,  // v5 + K: f32 high byte per canonical name and column\n",
        "  ENC_BF16C = 8,  // v5: row scale, trees per canonical name\n"
        "  ENC_INT4Q = 9,  // v6: int4 with tightest row alphabet (15/7/3 levels)\n"
        "  ENC_F32HC = 10,  // v5 + K: f32 high byte per canonical name and column\n",
    ),
    (
        "  CNT_LIMIT_INT4W = 4095,    // v5: the 24 width-context int4 trees\n"
        "  CNT_LIMIT_F32HC = 255,     // v5 + K: the high-byte trees of ENC_F32HC\n",
        "  CNT_LIMIT_INT4W = 4095,    // v5: the 24 width-context int4 trees\n"
        "  CNT_LIMIT_QALPHA = 1023,   // v6: row alphabet selection flags\n"
        "  CNT_LIMIT_F32HC = 255,     // v5 + K: the high-byte trees of ENC_F32HC\n",
    ),
    (
        "  CountNode cint4w[24 * 16];    // ENC_INT4W, 24 width contexts\n",
        "  CountNode cint4w[24 * 16];    // ENC_INT4W, 24 width contexts\n"
        "  CountNode qa0[3], qa1[3];     // ENC_INT4Q row alphabet context flags\n"
        "  CountNode cint4q7[24 * 8];    // ENC_INT4Q 7-level rows\n"
        "  CountNode cint4q3[24 * 4];    // ENC_INT4Q 3-level rows\n",
    ),
    (
        "  FrischCN(m->cint4w, 24 * 16);\n"
        "  m->zrow = CountNode();\n",
        "  FrischCN(m->cint4w, 24 * 16);\n"
        "  FrischCN(m->qa0, 3);\n"
        "  FrischCN(m->qa1, 3);\n"
        "  FrischCN(m->cint4q7, 24 * 8);\n"
        "  FrischCN(m->cint4q3, 24 * 4);\n"
        "  m->zrow = CountNode();\n",
    ),
    (
        "  FrischCN(m->cint4w, 24 * 16);\n"
        "  Frisch16(m->f32hl, 257 * 256);\n",
        "  FrischCN(m->cint4w, 24 * 16);\n"
        "  FrischCN(m->qa0, 3);\n"
        "  FrischCN(m->qa1, 3);\n"
        "  FrischCN(m->cint4q7, 24 * 8);\n"
        "  FrischCN(m->cint4q3, 24 * 4);\n"
        "  Frisch16(m->f32hl, 257 * 256);\n",
    ),
    (
        "      case ENC_INT4W: {\n"
        "        // one zero-row flag per row, then the values through the tree of the\n"
        "        // width context (T, N over the coded rows, cs[k] column sums of |q|,\n"
        "        // n coded rows so far); a zero row stays as calloc left it\n"
        "        int8_t* out = reinterpret_cast<int8_t*>(t.data);\n"
        "        uint64_t* cs = static_cast<uint64_t*>(std::calloc(cols, sizeof(uint64_t)));\n"
        "        uint64_t n = 0, T = 0, N = 0;\n"
        "        for (size_t r0 = 0; r0 < rows; r0++) {\n"
        "          int8_t* row = out + r0 * cols;\n"
        "          if (dec.decode_cbit(&m->zrow, CNT_LIMIT_ZROW)) continue;\n"
        "          uint64_t rs = 0;\n"
        "          for (size_t k = 0; k < cols; k++) {\n"
        "            uint64_t M = (T * 65536 + 64 * 190054) / (N + 64);\n"
        "            if (M < 1) M = 1;\n"
        "            uint64_t rr = (rs * 65536 + 64 * M) / (k + 64);\n"
        "            uint64_t cc = (cs[k] * 65536 + 64 * M) / (n + 64);\n"
        "            uint64_t b = (8 * rr * cc) / (M * 65536);\n"
        "            b = b < 8 ? 0 : (b > 8 + 23 ? 23 : b - 8);\n"
        "            int v = int(dec.decode_ctree(&m->cint4w[b * 16], 4, CNT_LIMIT_INT4W)) - 7;\n"
        "            row[k] = int8_t(v);\n"
        "            uint64_t a = uint64_t(v < 0 ? -v : v);\n"
        "            rs += a;\n"
        "            cs[k] += a;\n"
        "            T += a;\n"
        "            N++;\n"
        "          }\n"
        "          n++;\n"
        "        }\n"
        "        std::free(cs);\n"
        "        break;\n"
        "      }",
        "      case ENC_INT4W:\n"
        "      case ENC_INT4Q: {\n"
        "        // one zero-row flag per row, optional v6 row alphabet, then the values\n"
        "        // through the width-context tree; a zero row stays as calloc left it\n"
        "        static const uint8_t kU7[5] = {0, 2, 5, 7, 9};\n"
        "        static const uint8_t kU3[3] = {0, 7, 14};\n"
        "        int8_t* out = reinterpret_cast<int8_t*>(t.data);\n"
        "        uint64_t* cs = static_cast<uint64_t*>(std::calloc(cols, sizeof(uint64_t)));\n"
        "        uint64_t n = 0, T = 0, N = 0;\n"
        "        int prev = 0;\n"
        "        for (size_t r0 = 0; r0 < rows; r0++) {\n"
        "          int8_t* row = out + r0 * cols;\n"
        "          if (dec.decode_cbit(&m->zrow, CNT_LIMIT_ZROW)) continue;\n"
        "          int alpha = 0;\n"
        "          if (encoding == ENC_INT4Q) {\n"
        "            if (dec.decode_cbit(&m->qa0[prev], CNT_LIMIT_QALPHA))\n"
        "              alpha = 1 + dec.decode_cbit(&m->qa1[prev], CNT_LIMIT_QALPHA);\n"
        "            prev = alpha;\n"
        "          }\n"
        "          uint64_t rs = 0;\n"
        "          for (size_t k = 0; k < cols; k++) {\n"
        "            uint64_t M = (T * 65536 + 64 * 190054) / (N + 64);\n"
        "            if (M < 1) M = 1;\n"
        "            uint64_t rr = (rs * 65536 + 64 * M) / (k + 64);\n"
        "            uint64_t cc = (cs[k] * 65536 + 64 * M) / (n + 64);\n"
        "            uint64_t b = (8 * rr * cc) / (M * 65536);\n"
        "            b = b < 8 ? 0 : (b > 8 + 23 ? 23 : b - 8);\n"
        "            int v = alpha == 0 ? int(dec.decode_ctree(&m->cint4w[b * 16], 4, CNT_LIMIT_INT4W)) - 7\n"
        "                  : alpha == 1 ? int(dec.decode_ctree(&m->cint4q7[b * 8], 3, CNT_LIMIT_INT4W)) - 3\n"
        "                               : int(dec.decode_ctree(&m->cint4q3[b * 4], 2, CNT_LIMIT_INT4W)) - 1;\n"
        "            row[k] = int8_t(v);\n"
        "            uint64_t a = uint64_t(v < 0 ? -v : v);\n"
        "            if (alpha == 1) a = kU7[a];\n"
        "            else if (alpha == 2) a = kU3[a];\n"
        "            rs += a;\n"
        "            cs[k] += a;\n"
        "            T += a;\n"
        "            N++;\n"
        "          }\n"
        "          n++;\n"
        "        }\n"
        "        std::free(cs);\n"
        "        break;\n"
        "      }",
    ),
]

for idx, (t, r) in enumerate(reps):
    c = src.count(t)
    assert c == 1, f"Replacement {idx} matched {c} times"
    src = src.replace(t, r, 1)

with open(path, "w") as f:
    f.write(src)
print("Patched weights_io_compressed.cpp for ENC_INT4Q cleanly.")
PY

make CC=clang++-18 prof_use -j2 > ~/hutter_work/bin/build_p0_v3.log 2>&1
cp -f cmix ~/hutter_work/bin/cmix_p0_v3
chmod +x ~/hutter_work/bin/cmix_p0_v3
ls -lh ~/hutter_work/bin/cmix_p0_v3
echo "BUILD_P0_V3 DONE"
