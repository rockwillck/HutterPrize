#!/usr/bin/env bash
set -euo pipefail
mkdir -p /tmp/tf1_probe
cd /tmp/tf1_probe
cp -f "/mnt/c/Users/William Choi-Kim/Desktop/Hutter/_work/eval_cpp_tf1.cpp" /tmp/tf1_probe/eval_cpp_tf1.cpp

SRC=~/hutter_work/build_p0_v11/src
SRCS=(
  eval_cpp_tf1.cpp
  "$SRC/tf1/weights_io.cpp"
  "$SRC/tf1/weights_io_compressed.cpp"
  "$SRC/tf1/kernels.cpp"
  "$SRC/tf1/opt/arena_build.cpp"
  "$SRC/tf1/opt/attn.cpp"
  "$SRC/tf1/opt/glue.cpp"
  "$SRC/tf1/opt/kda.cpp"
  "$SRC/tf1/opt/qmat_dense.cpp"
  "$SRC/tf1/opt/qmat_sparse.cpp"
  "$SRC/tf1/opt/model_opt.cpp"
)

clang++-18 -O3 -std=c++17 -march=x86-64-v3 -mtune=znver2 -mrecip=none \
  -ffp-model=precise -ffp-contract=off -fno-math-errno -DNDEBUG -DSEED=923 -DUPDATE_LIMIT=3000 \
  -I"$SRC" -I"$SRC/tf1" -I"$SRC/tf1/opt" \
  "${SRCS[@]}" -o eval_cpp_tf1

./eval_cpp_tf1 shipped ~/hutter_work/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 /tmp/tf1_probe/docs.bin --save-ref /tmp/tf1_probe/ref_hid.bin
./eval_cpp_tf1 full_e3 "/mnt/c/Users/William Choi-Kim/Desktop/Hutter/_work/rocm_qat/runs/full_e3_gentle_q25_hid25_400/step_400/full_e3_gentle_q25_hid25_400_s400.c6" /tmp/tf1_probe/docs.bin --ref /tmp/tf1_probe/ref_hid.bin
./eval_cpp_tf1 v12_s1200 "/mnt/c/Users/William Choi-Kim/Desktop/Hutter/_work/rocm_qat/runs/v12_q3_55_cont_lr5e5/step_1200/v12_q3_55_cont_lr5e5_s1200.c6" /tmp/tf1_probe/docs.bin --ref /tmp/tf1_probe/ref_hid.bin
./eval_cpp_tf1 v12_s1800 "/mnt/c/Users/William Choi-Kim/Desktop/Hutter/_work/rocm_qat/runs/v12_q3_55_cont_lr5e5/step_1800/v12_q3_55_cont_lr5e5_s1800.c6" /tmp/tf1_probe/docs.bin --ref /tmp/tf1_probe/ref_hid.bin
./eval_cpp_tf1 v12_q4_s900 "/mnt/c/Users/William Choi-Kim/Desktop/Hutter/_work/rocm_qat/runs/v12_direct_q4_lr4e5/step_900/v12_direct_q4_lr4e5_s900.c6" /tmp/tf1_probe/docs.bin --ref /tmp/tf1_probe/ref_hid.bin
