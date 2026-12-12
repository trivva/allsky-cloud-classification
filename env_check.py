"""Verify the hackathon stack: imports, CUDA, pretrained timm download, albumentations, LightGBM."""
import time
import numpy as np, pandas as pd, scipy, sklearn, cv2, PIL, matplotlib, seaborn, tqdm, lightgbm
import albumentations as A
import torch, torchvision, timm

for m in [torch, torchvision, timm, A, cv2, PIL, np, pd, sklearn, scipy, lightgbm, matplotlib, seaborn, tqdm]:
    print(f"{m.__name__:16s} {m.__version__}")

assert torch.cuda.is_available()
print(f"\nCUDA OK: {torch.cuda.get_device_name(0)}")

# Pretrained timm model download (HF hub) + bf16 forward/backward on GPU
model = timm.create_model("convnext_tiny.fb_in22k_ft_in1k", pretrained=True, num_classes=7).cuda()
x = torch.randn(32, 3, 224, 224, device="cuda")
t = time.perf_counter()
with torch.autocast("cuda", dtype=torch.bfloat16):
    loss = model(x).float().mean()
loss.backward()
torch.cuda.synchronize()
print(f"timm convnext_tiny pretrained: fwd+bwd batch 32 in {time.perf_counter()-t:.2f}s (incl. warmup)")

# Albumentations pipeline with sky-valid augs
aug = A.Compose([A.Rotate(limit=180, p=1), A.HorizontalFlip(), A.VerticalFlip()])
img = (np.random.rand(256, 256, 3) * 255).astype(np.uint8)
assert aug(image=img)["image"].shape == img.shape
print("albumentations OK")

# LightGBM quick fit
X, y = np.random.rand(500, 10), np.random.randint(0, 3, 500)
lightgbm.LGBMClassifier(n_estimators=10, verbose=-1).fit(X, y)
print("lightgbm OK\n\nALL GOOD")
