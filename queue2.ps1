# Second queue: waits for queue.ps1 (EVA-02 seed 1) to finish, then retrains with pseudo-labels from outputs/pseudo_v1.npz.
Set-Location C:\Users\PC\Desktop\Hackathon
$py = ".\.venv\Scripts\python.exe"
while (-not (Test-Path outputs\oof_eva02_b448_s1.npy)) { Start-Sleep -Seconds 15 }
& $py train.py --model eva02_base_patch14_448.mim_in22k_ft_in22k_in1k --img 448 --bs 16 --lr 5e-5 --llrd 0.75 --seed 2 --extra outputs/pseudo_v1.npz --tag eva02_b448_pl *> outputs\run_eva02_b448_pl.txt
& $py train.py --model vit_base_patch14_dinov2.lvd142m --img 448 --bs 16 --lr 5e-5 --llrd 0.75 --seed 2 --extra outputs/pseudo_v1.npz --tag dinov2_b448_pl *> outputs\run_dinov2_b448_pl.txt
