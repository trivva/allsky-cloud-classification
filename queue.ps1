# Training queue. Runs detached from VS Code; finished folds are saved and skipped on relaunch.
Set-Location C:\Users\PC\Desktop\Hackathon
$py = ".\.venv\Scripts\python.exe"
& $py train.py --model eva02_base_patch14_448.mim_in22k_ft_in22k_in1k --img 448 --bs 16 --lr 5e-5 --llrd 0.75 --tag eva02_b448 *> outputs\run_eva02_b448.txt
& $py train.py --model vit_base_patch14_dinov2.lvd142m --img 448 --bs 16 --lr 5e-5 --llrd 0.75 --tag dinov2_b448 *> outputs\run_dinov2_b448.txt
& $py train.py --model eva02_base_patch14_448.mim_in22k_ft_in22k_in1k --img 448 --bs 16 --lr 5e-5 --llrd 0.75 --seed 1 --tag eva02_b448_s1 *> outputs\run_eva02_b448_s1.txt
