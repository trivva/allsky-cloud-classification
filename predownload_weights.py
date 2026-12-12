"""Pre-cache pretrained backbones for the hackathon and verify each loads + runs on GPU."""
import os, time
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
import torch, timm

MODELS = [
    # ConvNeXt (CNN)
    "convnext_tiny.fb_in22k_ft_in1k",
    "convnext_small.fb_in22k_ft_in1k_384",
    "convnext_base.fb_in22k_ft_in1k",
    # Swin (hierarchical ViT)
    "swin_small_patch4_window7_224.ms_in22k_ft_in1k",
    "swin_base_patch4_window7_224.ms_in22k_ft_in1k",
    # EVA-02 (ViT, strong fine-tuner)
    "eva02_small_patch14_336.mim_in22k_ft_in1k",
    "eva02_base_patch14_448.mim_in22k_ft_in22k_in1k",
    # DINOv2 (self-supervised ViT, great frozen features / linear probe)
    "vit_small_patch14_dinov2.lvd142m",
    "vit_base_patch14_dinov2.lvd142m",
    "vit_base_patch14_reg4_dinov2.lvd142m",
]

available = set(timm.list_pretrained())
results = []
for name in MODELS:
    if name not in available:
        results.append((name, "NOT IN TIMM", "", ""))
        continue
    try:
        t = time.perf_counter()
        m = timm.create_model(name, pretrained=True, num_classes=0).cuda().eval()
        cfg = m.pretrained_cfg
        size = cfg["input_size"][1:]
        params = sum(p.numel() for p in m.parameters()) / 1e6
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            feat = m(torch.randn(2, 3, *size, device="cuda"))
        results.append((name, "OK", f"{params:.0f}M, {size[0]}px, feat {feat.shape[1]}", f"{time.perf_counter()-t:.0f}s"))
        del m; torch.cuda.empty_cache()
    except Exception as e:
        results.append((name, "FAIL", str(e)[:80], ""))
    print(f"{results[-1][1]:5s} {name}", flush=True)

print("\n" + "\n".join(f"{s:12s} {n:52s} {i:28s} {t}" for n, s, i, t in results))
