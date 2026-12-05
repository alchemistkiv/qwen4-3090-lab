# Qwen4-35B-A3B gunluk baslatici (llama.cpp, qwen4-lab yamali derleme), 127.0.0.1:18070.
#   pwsh -NoProfile -File C:\AI\qwen4-lab\Start-Qwen4.ps1 -Profile 224k   (ya da 128k, 256k)
# Profiller asagidaki $P tablosunda. Saglikli olana kadar bekler, logs\qwen4-aktif.json yazar.
param([string]$Profile = '224k', [int]$WaitSec = 600)
$ErrorActionPreference = 'Stop'
$lab = 'C:\AI\qwen4-lab'
# 06.12 gece: tum profiller (Q1-Q13) 045fc2a ikilisini kullanir (eski llama-server.exe / 3816ebc / c97aa62 geri donus icin diskte korunur)
$exeOpt = "$lab\runtime\llama-qwen4\llama-server-045fc2a.exe"
$exe = $exeOpt
$engram = "$lab\models\engram-IQ4_NL.gguf"
$port = 18070

# ortak ayarlar: tamami VRAM'de, engram diskten satir satir (mmap + lazy), q8_0 KV + seyrek satir listesi yamasi
# model: UD-Q3_K_XL, uzman disi Q8_0 tensorler imatrix ile Q5_K'ya cevrilmis (tools\requant.py, yedek models\requant-yedek-q3xl)
# 04.12 gece: uzman disi tensorler orijinal Q8_0'dan imatrix ile Q6_K (KLD 0,0384); eski Q5_K dosyasi models\UD-Q3_K_XL geri donus
$model = "$lab\models\UD-Q3_K_XL-q6dense\Qwen4-35B-A3B-UD-Q3_K_XL-q6dense-00001-of-00002.gguf"
$modelVisionFast = "$lab\models\Q6Dense-VisionFast\Qwen4-35B-A3B-Q6Dense-VisionFast-00001-of-00002.gguf"
$modelVisionOpt  = "$lab\models\Q6Dense-VisionOpt\Qwen4-35B-A3B-Q6Dense-VisionOpt-00001-of-00002.gguf"
$modelIq4xs      = "$lab\models\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
$mmprojQ5 = "$lab\models\mmproj\mmproj-Qwen4-35B-A3B-Q5_0.gguf"
$mmprojQ8 = "$lab\models\mmproj\mmproj-Qwen4-35B-A3B-Q8_0.gguf"
$dflashQ8 = "$lab\models\DFlash2\dflash2-Qwen4-35B-A3B-Q8_0.gguf"
$subvocab48k = "$lab\models\mtp-subvocab-smart-48k.txt"

$common = @('--host', '127.0.0.1', '--port', $port, '-ngl', '999', '-fa', 'on', '--jinja', '-np', '1', '-t', '4',
            '--load-mode', 'dio', '--lazy-mode', 'on', '-ot', 'per_layer_token_embd=CPU', '--ple', $engram,
            '--metrics', '--alias', 'qwen4-35b-a3b',
            '--temp', '1.0', '--top-p', '0.95', '--top-k', '20', '--min-p', '0.05')
# MTP: taslak KV nicemli ve taslak ubatch kucuk (yoksa taslak baglami ~1 GB fazla tutar)
$mtp   = @('--spec-type', 'draft-mtp', '--spec-draft-n-max', '2', '-ctkd', 'q8_0', '-ctvd', 'q5_0', '--spec-draft-n-ubatch', '16')
# Yeni profillerde taslak KV q4_0 (hedef KLD 0,0000 etki, +98-140 MiB VRAM kazanimi)
$mtpQ4 = @('--spec-type', 'draft-mtp', '--spec-draft-n-max', '2', '-ctkd', 'q4_0', '-ctvd', 'q4_0', '--spec-draft-n-ubatch', '16')
# DFlash2 n=4 (06.12 iyilestirme: n=7'ye gore short t0.7 157,5, deep32 2.278 rekor, Turkce 85 tok/s, -153 MiB VRAM)
$dflash4 = @('--spec-type', 'draft-dflash2', '-md', $dflashQ8, '-ngld', '999', '--spec-draft-n-max', '4', '-ctkd', 'q4_0', '-ctvd', 'q4_0')
$P = @{
  # gunluk: 224K + MTP, tepe ~22,8 GB (masaustu ~1 GB dahil); 045fc2a motoru
  '224k' = @{ ctx = 229376; ub = 1024; extra = $mtp }
  # masaustune genis pay: 128K + MTP, ~21,1 GB; 045fc2a motoru
  '128k' = @{ ctx = 131072; ub = 1024; extra = $mtp }
  # tam pencere: 256K + MTP, ub 512, parca birlesimi; tepe ~22,8 GB; 045fc2a motoru
  '256k' = @{ ctx = 262144; ub = 512; extra = $mtp; chunk = '32'; ucap = '32768' }
  # eski tam pencere: 256K, MTP yok, ~22,4 GB
  '256k-eski' = @{ ctx = 262144; ub = 1024; extra = @() }
  # 05.12 yeni: 256K + GPU Vision (Q5_0) + MTP + K2-48K, Q6Dense-VisionFast (sifir IQ3_XXS, batarya 17/21, vision 13/13, tepe ~22,9 GB)
  '256k-vision' = @{ ctx = 262144; ub = 512; b = 512; extra = $mtpQ4; exe = $exeOpt; model = $modelVisionFast; mmproj = $mmprojQ5; chunk = '32'; ucap = '32768'; subvocab = $subvocab48k }
  # 05.12 yeni: 320K + GPU Vision (Q5_0) + MTP + K2-48K, Q6Dense-VisionOpt (305K igne 5/5, vision 13/13, tepe ~22,8 GB)
  '320k-vision' = @{ ctx = 327680; ub = 512; b = 512; extra = $mtpQ4; exe = $exeOpt; model = $modelVisionOpt;  mmproj = $mmprojQ5; chunk = '32'; ucap = '32768'; subvocab = $subvocab48k }
  # 05.12 yeni: 160K + tam Q8_0 GPU Vision + MTP + K2-48K, orijinal sikistirmasiz q6dense (KLD 0,0384, decode 181 tok/s, tepe ~22,8 GB)
  '160k-q6-vision' = @{ ctx = 163840; ub = 1024; b = 1024; extra = $mtpQ4; exe = $exeOpt; mmproj = $mmprojQ8; chunk = '32'; ucap = '32768'; subvocab = $subvocab48k }
  # 05.12 yeni: 224K + MTP + K2-48K (Vision kapali), orijinal sikistirmasiz q6dense + hizli motor (tepe decode 191 tok/s, short 153 tok/s)
  '224k-turbo' = @{ ctx = 229376; ub = 1024; b = 1024; extra = $mtpQ4; exe = $exeOpt; subvocab = $subvocab48k }
  # 05.12 Q8: UD-IQ4_XS (KLD 0,0354, tam Q8_0 yogun) + 256K tam q8_0/q8_0 mapped KV + C=64 + GPU Vision Q5_0 + MTP K2-48K (tg 182, short 144, TR 123, tepe 22,88 GB)
  '256k-iq4xs-vision' = @{ ctx = 262144; ub = 512; b = 512; ctk = 'q8_0'; ctv = 'q8_0'; cti = 'q8_0'; kvOffloadSparse = $true; extra = $mtpQ4; exe = $exeOpt; model = $modelIq4xs; mmproj = $mmprojQ5; chunk = '64'; ucap = '65536'; subvocab = $subvocab48k }
  # 05.12 Q9: 512K (yarim milyon) + GPU Vision Q5_0 + MTP K2-48K + C=64/ub=1024 (+%14 pp), Q6Dense-VisionFast mapped KV (460K igne 5/5, deep128 1.252 pp, tepe 21,59 GB)
  '512k-vision' = @{ ctx = 524288; ub = 1024; b = 1024; ctk = 'q8_0'; ctv = 'q5_0'; cti = 'q8_0'; kvOffloadSparse = $true; extra = $mtpQ4; exe = $exeOpt; model = $modelVisionFast; mmproj = $mmprojQ5; chunk = '64'; ucap = '65536'; subvocab = $subvocab48k }
  # 05.12 Q10: 256K + GPU Vision Q5_0 + DFlash2 Q8_0 (n=4) kod/ajan turbo (tg 256, short t0.7 157,5, deep32 2.278 pp rekor, tepe 22,74 GB; Turkce ~85 tok/s)
  '256k-dflash2-code' = @{ ctx = 262144; ub = 512; b = 512; extra = $dflash4; exe = $exeOpt; model = $modelVisionFast; mmproj = $mmprojQ5; chunk = '32'; ucap = '32768' }
  # 05.12 Q11: 1M (1.048.576) + GPU Vision Q5_0 + MTP K2-48K + C=64, Q6Dense-VisionFast mapped KV + -cti q4_0 (643K igne 5/5, tepe 22,19 GB, 2,4 GB bos VRAM)
  '1m-vision' = @{ ctx = 1048576; ub = 512; b = 512; ctk = 'q8_0'; ctv = 'q5_0'; cti = 'q4_0'; kvOffloadSparse = $true; extra = $mtpQ4; exe = $exeOpt; model = $modelVisionFast; mmproj = $mmprojQ5; chunk = '64'; ucap = '65536'; subvocab = $subvocab48k }
  # 06.12 Q12: Amiral gemisi UD-IQ4_XS (KLD 0,0354, batarya 17/21, 200K uzun 4/4, ajan 4/4) + 512K mapped KV (-cti q4_0, C=64) + GPU Vision Q5_0 + MTP (tepe 22,72 GB, 7,8 GB bos RAM)
  '512k-iq4xs-vision' = @{ ctx = 524288; ub = 512; b = 512; ctk = 'q8_0'; ctv = 'q5_0'; cti = 'q4_0'; kvOffloadSparse = $true; extra = $mtpQ4; exe = $exeOpt; model = $modelIq4xs; mmproj = $mmprojQ5; chunk = '64'; ucap = '65536'; subvocab = $subvocab48k }
  # 06.12 Q13: 1M (1.048.576) Kod/Ajan Turbo (DFlash2 n=4 + C=64 + ub=512 + Vision Q5_0). tg 243, deep128 1.321 pp (+%21), tepe 22,03 GB (2,5 GB bos VRAM, 5,4 GB bos RAM)
  '1m-dflash2-code' = @{ ctx = 1048576; ub = 512; b = 512; ctk = 'q8_0'; ctv = 'q5_0'; cti = 'q4_0'; kvOffloadSparse = $true; extra = $dflash4; exe = $exeOpt; model = $modelVisionFast; mmproj = $mmprojQ5; chunk = '64'; ucap = '65536' }
}
# yama ayarlari: satir listesi her yerde (decode vec, toplu okuma MMA), GQA sutun yolu kapali
$env:LLAMA_QSA_ROWS = '1'
$env:LLAMA_QSA_ROWS_MAXTOK = '100000'
$env:LLAMA_QSA_GQA = '0'
$env:GGML_CUDA_FA_ROWS_MMA_MIN = '32'
if (-not $P.ContainsKey($Profile)) { throw "bilinmeyen profil $Profile (var olanlar: $($P.Keys -join ', '))" }
$cfg = $P[$Profile]
if ($cfg.exe) { $exe = $cfg.exe }
if ($cfg.model) { $model = $cfg.model }
# 3816ebc / c97aa62 ikililerinde C ve D derleme varsayilani acik: ikisini her zaman acikca ver (D acik kalirsa ~1 GB fazla VRAM)
$env:GGML_CUDA_FA_ROWS_CHUNK = if ($cfg.chunk) { $cfg.chunk } else { '0' }
$env:LLAMA_QSA_IDX_CHUNK = '0'
if ($cfg.ucap) { $env:GGML_CUDA_FA_ROWS_UCAP = $cfg.ucap } else { Remove-Item Env:GGML_CUDA_FA_ROWS_UCAP -ErrorAction SilentlyContinue }
if ($cfg.subvocab) { $env:LLAMA_MTP_SUBVOCAB = $cfg.subvocab } else { Remove-Item Env:LLAMA_MTP_SUBVOCAB -ErrorAction SilentlyContinue }

# once eski Qwen4'u kapat, sonra baska yerel model VRAM'de mi bak (Strata, Maya, vLLM): masaustu ~1.2 GB tutar
& "$lab\Stop-Qwen4.ps1" -Quiet
Start-Sleep 1
$used = [int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
if ($used -gt 4000) { throw "VRAM'de $used MiB dolu: once diger modeli kapat (Flash-Next, Maya ya da vLLM)" }

$log = "$lab\logs\qwen4-server.log"
$bVal = if ($cfg.b) { $cfg.b } else { 2048 }
$ctkVal = if ($cfg.ctk) { $cfg.ctk } else { 'q8_0' }
$ctvVal = if ($cfg.ctv) { $cfg.ctv } else { 'q5_0' }
$args = @("-m", $model, "-c", $cfg.ctx, "-ub", $cfg.ub, "-b", $bVal, "-ctk", $ctkVal, "-ctv", $ctvVal) + $common + $cfg.extra
if ($cfg.kvOffloadSparse) { $args += @("--kv-offload-sparse") }
if ($cfg.cti) { $args += @("-cti", $cfg.cti) }
if ($cfg.mmproj) { $args += @("--mmproj", $cfg.mmproj) }
"{0} {1}" -f $exe, ($args -join ' ') | Set-Content "$lab\logs\qwen4-server.cmd.txt"
$p = Start-Process -FilePath $exe -ArgumentList $args -RedirectStandardError $log -RedirectStandardOutput "$log.out" -WindowStyle Hidden -PassThru
try { $p.PriorityClass = 'BelowNormal' } catch {}  # masaustu akici kalsin
$t0 = Get-Date
$ok = $false
while (((Get-Date) - $t0).TotalSeconds -lt $WaitSec) {
  Start-Sleep 2
  if ($p.HasExited) { Get-Content $log -Tail 20; throw "sunucu acilmadi (kod $($p.ExitCode))" }
  try { if ((Invoke-RestMethod "http://127.0.0.1:$port/health" -TimeoutSec 2).status -eq 'ok') { $ok = $true; break } } catch {}
}
if (-not $ok) { Stop-Process -Id $p.Id -Force; throw "zaman asimi" }

# yuklemeden kalan mmap sayfalarini birak (Windows'ta llama.cpp bunlari calisma kumesinde tutuyor)
Add-Type -TypeDefinition 'using System; using System.Runtime.InteropServices; public static class Q4WS { [DllImport("psapi.dll")] public static extern bool EmptyWorkingSet(IntPtr h); }' -ErrorAction SilentlyContinue
[void][Q4WS]::EmptyWorkingSet($p.Handle)

[ordered]@{ profile = $Profile; pid = $p.Id; port = $port; ctx = $cfg.ctx; model = 'qwen4-35b-a3b'; vision = [bool]$cfg.mmproj
  started = (Get-Date).ToString('s'); log = ($log -replace '\\', '/') } | ConvertTo-Json | Set-Content "$lab\logs\qwen4-aktif.json"
Write-Output ("Qwen4 {0} hazir: http://127.0.0.1:{1}/v1  ({2} sn)" -f $Profile, $port, [int]((Get-Date) - $t0).TotalSeconds)
