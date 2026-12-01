# Installs the public key on the HPC login node. YOU type the password when ssh asks (Claude never sees it).
$pub = "$env:USERPROFILE\.ssh\id_ed25519_hpc.pub"
Write-Host "Installing $pub on siddharth.singh.ug24@10.1.45.201 - type your HPC password when prompted."
Get-Content $pub | ssh -o StrictHostKeyChecking=accept-new siddharth.singh.ug24@10.1.45.201 "mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"
Write-Host "Testing key login (no password should be asked):"
ssh -i "$env:USERPROFILE\.ssh\id_ed25519_hpc" -o BatchMode=yes siddharth.singh.ug24@10.1.45.201 hostname
if ($LASTEXITCODE -eq 0) { Write-Host "KEY LOGIN OK" } else { Write-Host "KEY LOGIN FAILED" }
