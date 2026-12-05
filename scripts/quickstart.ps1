# Qwen4-35B-A3B on one RTX 3090, quick start for the prebuilt Windows release.
# Put llama-server.exe, the three CUDA DLLs, this script and mtp-subvocab-smart-48k.txt in one folder,
# the model files in a "models" folder next to them, then run:
#   powershell -ExecutionPolicy Bypass -File quickstart.ps1
# Options: -Profile 512k|256k, -ModelDir <folder>, -BinDir <folder>, -Port <n>, -DryRun (print the command only).
param(
  [ValidateSet('512k', '256k')][string]$Profile = '512k',
  [string]$ModelDir = (Join-Path $PSScriptRoot 'models'),
  [string]$BinDir = $PSScriptRoot,
  [int]$Port = 8080,
  [switch]$DryRun
)
$ErrorActionPreference = 'Stop'

function Find-First([string]$dir, [string[]]$patterns) {
  foreach ($p in $patterns) {
    $f = Get-ChildItem -Path $dir -Recurse -File -Filter $p -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($f) { return $f.FullName }
  }
  return $null
}

$exe = Join-Path $BinDir 'llama-server.exe'
if (-not (Test-Path $exe)) { throw "llama-server.exe not found in $BinDir" }
if (-not (Test-Path $ModelDir)) { throw "model folder $ModelDir not found" }

$model = Find-First $ModelDir @('Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf')
if (-not $model) { throw 'UD-IQ4_XS first file not found (unsloth/Qwen4-35B-A3B-GGUF, folder UD-IQ4_XS)' }
# the second file of every Unsloth quant holds only the per-layer n-gram table (engram), loaded with --ple
$table = Find-First $ModelDir @('Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf', 'Qwen4-35B-A3B-engram-IQ4_NL.gguf_file', 'engram-IQ4_NL.gguf')
if (-not $table) { throw 'engram table not found (UD-IQ4_XS second file or engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file)' }
$mmproj = Find-First $ModelDir @('mmproj-Qwen4-35B-A3B-Q5_0.gguf', 'mmproj-Qwen4-35B-A3B-Q8_0.gguf')
if (-not $mmproj) {
  $mmproj = @((Join-Path $PSScriptRoot 'mmproj-Qwen4-35B-A3B-Q5_0.gguf'), (Join-Path $PSScriptRoot 'mmproj-Qwen4-35B-A3B-Q8_0.gguf')) |
    Where-Object { Test-Path $_ } | Select-Object -First 1
}
$subvocab = @((Join-Path $PSScriptRoot 'mtp-subvocab-smart-48k.txt'), (Join-Path $PSScriptRoot '..\assets\mtp-subvocab-smart-48k.txt')) |
  Where-Object { Test-Path $_ } | Select-Object -First 1
if ($subvocab) { $subvocab = (Resolve-Path $subvocab).Path }

# sparse attention row lists, prefill chunk union, see README
$env:LLAMA_QSA_ROWS = '1'
$env:LLAMA_QSA_ROWS_MAXTOK = '100000'
$env:LLAMA_QSA_GQA = '0'
$env:GGML_CUDA_FA_ROWS_MMA_MIN = '32'
$env:GGML_CUDA_FA_ROWS_CHUNK = '64'
$env:GGML_CUDA_FA_ROWS_UCAP = '65536'
$env:LLAMA_QSA_IDX_CHUNK = '0'
if ($subvocab) { $env:LLAMA_MTP_SUBVOCAB = $subvocab } else { Remove-Item Env:LLAMA_MTP_SUBVOCAB -ErrorAction SilentlyContinue }

if ($Profile -eq '512k') {
  $ctx = 524288; $kv = @('-ctk', 'q8_0', '-ctv', 'q5_0', '-cti', 'q4_0')
} else {
  $ctx = 262144; $kv = @('-ctk', 'q8_0', '-ctv', 'q8_0', '-cti', 'q8_0')
}
$cli = @('-m', $model, '--ple', $table, '-c', $ctx, '-ub', '512', '-b', '512') + $kv + @(
  '--kv-offload-sparse', '-ngl', '999', '-fa', 'on', '--jinja', '-np', '1', '-t', '4',
  '--load-mode', 'dio', '--lazy-mode', 'on', '-ot', 'per_layer_token_embd=CPU',
  '--spec-type', 'draft-mtp', '--spec-draft-n-max', '2', '-ctkd', 'q4_0', '-ctvd', 'q4_0', '--spec-draft-n-ubatch', '16',
  '--temp', '1.0', '--top-p', '0.95', '--top-k', '20', '--min-p', '0.05',
  '--host', '127.0.0.1', '--port', $Port, '--alias', 'qwen4-35b-a3b')
if ($mmproj) { $cli += @('--mmproj', $mmproj) } else { Write-Warning 'no mmproj file found, starting without vision' }

Write-Host ("Qwen4-35B-A3B UD-IQ4_XS, {0} context, vision {1}, MTP sub-vocab {2}" -f $ctx, [bool]$mmproj, [bool]$subvocab)
Write-Host ("OpenAI-compatible API at http://127.0.0.1:{0}/v1, web UI at http://127.0.0.1:{0}/" -f $Port)
if ($DryRun) { Write-Host ($exe + ' ' + ($cli -join ' ')); return }
& $exe @cli
