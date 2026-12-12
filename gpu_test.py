"""Quick GPU sanity check: device info, matmul benchmark, and a short training run."""
import time
import torch
import torch.nn as nn

assert torch.cuda.is_available(), "CUDA not available!"
dev = torch.device("cuda")
p = torch.cuda.get_device_properties(0)
print(f"GPU: {p.name} | {p.total_memory / 1024**3:.1f} GB | compute {p.major}.{p.minor}")
print(f"torch {torch.__version__} | CUDA {torch.version.cuda} | cuDNN {torch.backends.cudnn.version()}")

# Matmul benchmark (CPU vs GPU)
n = 4096
a, b = torch.randn(n, n), torch.randn(n, n)
t = time.perf_counter(); a @ b; cpu = time.perf_counter() - t
ag, bg = a.to(dev), b.to(dev)
ag @ bg; torch.cuda.synchronize()
t = time.perf_counter()
for _ in range(20):
    ag @ bg
torch.cuda.synchronize()
gpu = (time.perf_counter() - t) / 20
print(f"\nMatmul {n}x{n}: CPU {cpu*1000:.0f} ms | GPU {gpu*1000:.1f} ms | {cpu/gpu:.0f}x faster | ~{2*n**3/gpu/1e12:.1f} TFLOPS fp32")

# Short training run: MLP learning a synthetic classification task
torch.manual_seed(0)
X = torch.randn(200_000, 128, device=dev)
w = torch.randn(128, 10, device=dev)
y = (X @ w).argmax(1)
model = nn.Sequential(nn.Linear(128, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 10)).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

print("\nTraining (bf16 autocast)...")
t = time.perf_counter()
for epoch in range(5):
    perm = torch.randperm(len(X), device=dev)
    for i in range(0, len(X), 2048):
        idx = perm[i:i + 2048]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = loss_fn(model(X[idx]), y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        acc = (model(X).argmax(1) == y).float().mean().item()
    print(f"  epoch {epoch+1}: loss {loss.item():.4f} | acc {acc*100:.1f}%")
torch.cuda.synchronize()
print(f"Done in {time.perf_counter() - t:.1f}s | peak VRAM {torch.cuda.max_memory_allocated() / 1024**2:.0f} MB")
print("\nGPU training works.")
