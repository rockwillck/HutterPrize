$ErrorActionPreference = "Stop"

if (-not (Test-Path ".venv-rocm")) {
    uv venv --python 3.12 .venv-rocm
}

# Install AMD ROCm libraries & PyTorch for gfx1151 (Strix Halo / Radeon 8060S)
uv pip install --python .venv-rocm\Scripts\python.exe --index-url https://rocm.nightlies.amd.com/v2/gfx1151/ "rocm[libraries,devel]" torch --prerelease=allow
uv pip install --python .venv-rocm\Scripts\python.exe numpy tokenizers

.\.venv-rocm\Scripts\python.exe -c @"
import time, torch
print('Torch:', torch.__version__)
print('CUDA/HIP available:', torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit('ROCm GPU NOT DETECTED')
print('Device:', torch.cuda.get_device_name(0))
x = torch.randn(2048, 2048, device='cuda', dtype=torch.bfloat16)
y = x @ x
torch.cuda.synchronize()
t0 = time.time()
for _ in range(20):
    y = x @ x
torch.cuda.synchronize()
dt = (time.time() - t0) / 20.0
tflops = (2 * (2048 ** 3)) / dt / 1e12
print(f'BF16 2048x2048 GEMM: {dt*1000:.3f} ms ({tflops:.2f} TFLOPS)')
q = torch.randn(4, 8, 512, 64, device='cuda', dtype=torch.bfloat16, requires_grad=True)
k = torch.randn(4, 8, 512, 64, device='cuda', dtype=torch.bfloat16, requires_grad=True)
v = torch.randn(4, 8, 512, 64, device='cuda', dtype=torch.bfloat16, requires_grad=True)
out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
out.sum().backward()
torch.cuda.synchronize()
print('SDPA fwd+bwd OK!')
"@
