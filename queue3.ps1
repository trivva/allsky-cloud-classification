# Frozen-feature members (cheap, run alongside training). Detached from VS Code.
Set-Location C:\Users\PC\Desktop\Hackathon
$py = ".\.venv\Scripts\python.exe"
& $py frozen.py --model vit_large_patch14_dinov2.lvd142m --img 448 --setsize --tag fz_dinov2L *> outputs\run_fz_dinov2L.txt
& $py frozen.py --model vit_so400m_patch14_siglip_384.webli --img 384 --tag fz_siglip *> outputs\run_fz_siglip.txt
& $py frozen.py --model eva02_large_patch14_448.mim_m38m_ft_in22k_in1k --img 448 --bs 4 --tag fz_eva02L *> outputs\run_fz_eva02L.txt
