# Qwen4 gunluk sunucusunu kapatir (yalniz runtime\llama-qwen4 altindaki llama-server).
param([switch]$Quiet)
$lab = 'C:\AI\qwen4-lab'
$procs = Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -like "$lab\runtime\*" -and $_.Name -like 'llama-server*.exe' }
foreach ($p in $procs) { Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue }
Remove-Item "$lab\logs\qwen4-aktif.json" -ErrorAction SilentlyContinue
if (-not $Quiet) { Write-Output ("Qwen4 kapatildi ({0} surec)" -f @($procs).Count) }
