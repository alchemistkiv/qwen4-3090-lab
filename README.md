# Qwen4-35B-A3B on one RTX 3090

Patched llama.cpp, hybrid GGUF quants and launch profiles that run Qwen4-35B-A3B on a single 24 GB RTX 3090 with up to 1,048,576 tokens of context and GPU vision. All numbers come from one Windows 11 machine with the card capped at 250 W.

Engine code lives in [alchemistkiv/llama.cpp, branch `qwen4-3090-lab`](https://github.com/alchemistkiv/llama.cpp/tree/qwen4-3090-lab): 8 commits on top of upstream `59b7165` (2026-12-03). The same commits are in [`patches/`](patches) for `git am`.

Türkçe özet: [README.tr.md](README.tr.md)

## Quick start (Windows, no build)

1. Download every file of the [latest release](https://github.com/alchemistkiv/qwen4-3090-lab/releases/latest) into one folder: `llama-server.exe`, the three CUDA DLLs, `quickstart.ps1`, `mtp-subvocab-smart-48k.txt` and `mmproj-Qwen4-35B-A3B-Q5_0.gguf`.
2. Make a `models` folder inside it and put both files of [Unsloth UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS) there (19.6 GB + 11 GB, the second file is the n-gram table). With the Hugging Face CLI:

   ```
   hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ4_XS/*" --local-dir models
   ```

3. Run it:

   ```
   powershell -ExecutionPolicy Bypass -File quickstart.ps1
   ```

That starts the `512k-iq4xs-vision` profile from the table below: 524,288 tokens, vision, MTP. Add `-Profile 256k` for the 256K variant with a q8_0 V cache. The server listens on `http://127.0.0.1:8080`, with the OpenAI-compatible API under `/v1` and llama.cpp's web UI at `/`.

You need Windows 10 or 11, an RTX 3090 or another 24 GB RTX 30-series card, an NVIDIA driver 560 or newer (tested with 616.56), 32 GB of RAM, a CPU with AVX2 and the [Visual C++ 2015-2022 x64 runtime](https://aka.ms/vs/17/release/vc_redist.x64.exe). If you prefer the official vision projector, [`mmproj-Qwen4-35B-A3B-Q8_0.gguf`](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/blob/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf) from ggml-org works too and costs about 100 MB more VRAM.

The 1M profiles run on the Q6Dense-VisionFast hybrid. It is not uploaded, so for those you build the quant with the scripts below. On Linux or other GPUs, build from source.

## Results

| Profile | Model file | Context | Decode, tok/s | Prefill, tok/s | Peak VRAM | Checks |
|---|---|---:|---:|---:|---:|---|
| `256k-vision` | Q6Dense-VisionFast + MTP | 262,144 | 152-175 | 1,750 at 128K | 23,060 MiB | vision 13/13, 245K needle 5/5, battery 17/21 |
| `512k-iq4xs-vision` | UD-IQ4_XS + MTP | 524,288 | 156-170 | 1,145 at 128K | 22,721 MiB | KLD 0.0354, battery 17/21 |
| `256k-dflash2-code` | Q6Dense-VisionFast + DFlash2 | 262,144 | 252-256 | 2,278 at 32K | 22,740 MiB | draft acceptance 91% |
| `1m-vision` | Q6Dense-VisionFast + MTP | 1,048,576 | 120-153 | 1,088 at 128K | 22,192 MiB | 643K needle 5/5 |
| `1m-dflash2-code` | Q6Dense-VisionFast + DFlash2 | 1,048,576 | 243 | 1,321 at 128K | 22,031 MiB | draft acceptance 92% |
| `512k-vision` | Q6Dense-VisionFast + MTP | 524,288 | 160-163 | 1,252 at 128K | 21,590 MiB | 460K needle 5/5 |
| `224k-turbo` | q6dense + MTP, no vision | 229,376 | 174 (191 cold) | 2,094 at 32K | 22,954 MiB | |

How to read the table:

- Decode is [`tools/tg.py`](tools/tg.py), a greedy code continuation with speculative decoding on. Chat answers land around 115-150 tok/s with MTP. Turkish prose with DFlash2 drops to 75-85 tok/s because the draft model guesses prose badly.
- Prefill is a cold read of a code dump at the given depth ([`tools/bench.py`](tools/bench.py) `deepN`).
- Peak VRAM includes the 0.9-1.2 GB the Windows desktop holds. The battery run of `512k-iq4xs-vision` peaked at 23,045 MiB.
- Needle means five facts spread over a code dump of that length, and all five must come back.
- Battery is our own 21-task set (coding, agent loops, long context, math, Turkish, instruction following). It is not comparable with public benchmarks.
- KLD is measured against UD-Q4_K_XL with an F16 KV cache on 4 x 4096 tokens, not against BF16. UD-Q4_K_XL does not fit this card with a long context, so it is the best reference we could run.
- The 512K and 1M profiles keep the main KV cache in pinned host RAM (`--kv-offload-sparse`), about 4.5 GB at 512K and 9 GB at 1M. The machine has 32 GB.
- At 643K tokens the 1M profile still decodes at 61.8 tok/s and reads at 832 tok/s.

## What the patches do

1. `4912669` QSA row lists for quantized KV. Stock llama.cpp keeps Qwen Sparse Attention sparse only for an F16 cache; with a q8_0 cache every token reads the whole context. The patch hands the ~2,300 rows picked by the indexer to the flash-attention vec kernel as a row list. Output matches the stock path (KLD 0.0116 vs 0.0117), decode is 28% faster at 32K and VRAM drops by about 750 MiB. `LLAMA_QSA_ROWS=0` turns it off. The commit also carries the MTP k-pool input fix posted in upstream issue #30860.
2. `8b6f1c8` Row lists in prefill. Multi-slice row lists go to the MMA kernel, eight GQA heads per MMA (`GGML_CUDA_FA_ROWS_MMA_MIN`, `LLAMA_QSA_ROWS_MAXTOK`). A real agent session read at 1,440-1,955 tok/s.
3. `d22554a` Decode fusions K1, K3, K5 and K6, each behind an env var (`QWEN4_HC_GATE_FUSE`, `GGML_CUDA_SHEXP_TAIL`, `GGML_CUDA_SCALE_SILU`, `GGML_CUDA_Q8_DEDUP`). Kernels per token went from 2,613 to 2,207 and decode with MTP from 160 to 165-174 tok/s. Greedy output did not change.
4. `95bef6e` Per-chunk union of row lists for the MMA prefill path, with a compact F16 K/V buffer (`GGML_CUDA_FA_ROWS_CHUNK`). Peak VRAM at 224K fell from 22,957 to 22,571 MiB for a 5-6% slower prefill, which is what let 256K plus MTP fit. The token-chunked indexer in the same commit (`LLAMA_QSA_IDX_CHUNK`) measured negative and stays off.
5. `af8d0a6` More fusion and a smaller draft buffer. Producer kernels write q8_1 directly, one kernel builds the QSA row list and mask, one kernel prepares the GDN gates, the MTP head runs over a 49,152-token sub-vocabulary (`LLAMA_MTP_SUBVOCAB`, draft only, the target model is untouched), the k-pool reservation is capped and the chunk union has an adaptive cap (`GGML_CUDA_FA_ROWS_UCAP`). Backports upstream a105b19 and c59af87. Decode 160.7 -> 175.6 tok/s, short chat 131.2 -> 152.9, draft compute buffer 146.8 -> 36.2 MiB, greedy output bit-identical in 3 of 3 runs.
6. `49dd8a5` Upstream PRs [#33819](https://github.com/ggml-org/llama.cpp/pull/33819) (top-k fast path), [#33786](https://github.com/ggml-org/llama.cpp/pull/33786) (control vectors for qwen4exp, merged upstream since) and [#33695](https://github.com/ggml-org/llama.cpp/pull/33695) (DFlash2 for Qwen4).
7. `f6b4b54` Upstream PR [#33774](https://github.com/ggml-org/llama.cpp/pull/33774), zero-copy host-mapped sparse main KV (`--kv-offload-sparse`, `-cti`).
8. `5940a7d` Multi-token batches on the mapped KV (MTP verify, DFlash2, prefill) go through the row-list chunk union gather instead of the full-mask path. On UD-IQ4_XS with 256K mapped KV, decode went from 124 to 181.9 tok/s and a 9-step 194K agent run from 271.5 to 207.2 s.

Most switches are env vars, so each change can be turned off for an A/B run. [`scripts/Start-Qwen4.ps1`](scripts/Start-Qwen4.ps1) sets the values the profiles use.

## Quants

- `q6dense`: Unsloth UD-Q3_K_XL with the non-expert tensors re-quantized from the original Q8_0 to Q6_K using the Unsloth imatrix ([`tools/q6dense.py`](tools/q6dense.py)). KLD 0.0384 against 0.034 for the stock file: it gives up a little quality to free about 400 MiB for MTP and context.
- `Q6Dense-VisionFast` (17,148 MiB): q6dense plus some expert tensors (blocks 0-15 down, blocks 32-39) copied bit-exact from Unsloth UD-IQ3_S, and the MTP layer experts quantized from Q8_0 to IQ3_S ([`tools/build_vision_hybrid.py`](tools/build_vision_hybrid.py) `vision-fast`). Nothing is quantized twice. KLD 0.0466, battery 17/21. It frees about 0.9 GB for the vision projector.
- `UD-IQ4_XS`: Unsloth, unchanged, 19.57 GB. KLD 0.0354, the lowest we measured.
- Vision projector: the official mmproj Q8_0 with the `v.blk.*` tensors at Q5_0 (486.6 MiB). It scored the same 13/13 as Q8_0 on our image set, and a 1080p screenshot takes about 1.4 s on the GPU.
- DFlash2 draft: a Q8_0 GGUF of RadixArk/Qwen4-35B-A3B-Dflash2 (411 MB).
- Engram (PLE) table at IQ4_NL, read from disk row by row (`--ple`, `--lazy-mode on`).

The weights are not uploaded. The scripts pull tensors from the Unsloth repo with HTTP range requests and write at 25 MB/s with fsync, because the DRAM-less NVMe in this machine resets its controller under heavy writes.

## Build and run

Windows 11, Visual Studio 2022, CUDA 12.6, sm_86:

```bat
git clone -b qwen4-3090-lab https://github.com/alchemistkiv/llama.cpp
cd llama.cpp
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_NATIVE=ON ^
  -DCMAKE_CUDA_ARCHITECTURES=86 -DGGML_CUDA_FA_ALL_QUANTS=ON -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF
ninja -C build -j 4 llama-server llama-perplexity
```

`GGML_CUDA_FA_ALL_QUANTS=ON` is needed for the mixed q8_0 K / q5_0 V cache.

The launcher picks a profile and waits until the server is healthy:

```powershell
pwsh -NoProfile -File scripts\Start-Qwen4.ps1 -Profile 1m-vision
```

It expects the lab layout under `C:\AI\qwen4-lab`; edit the paths at the top for your machine. This is the command it ran for `1m-vision`:

```text
llama-server -m Qwen4-35B-A3B-Q6Dense-VisionFast-00001-of-00002.gguf -c 1048576 -ub 512 -b 512
  -ctk q8_0 -ctv q5_0 -ngl 999 -fa on --jinja -np 1 -t 4 --load-mode dio --lazy-mode on
  -ot per_layer_token_embd=CPU --ple engram-IQ4_NL.gguf --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.05
  --spec-type draft-mtp --spec-draft-n-max 2 -ctkd q4_0 -ctvd q4_0 --spec-draft-n-ubatch 16
  --kv-offload-sparse -cti q4_0 --mmproj mmproj-Qwen4-35B-A3B-Q5_0.gguf
```

with `LLAMA_QSA_ROWS=1 LLAMA_QSA_ROWS_MAXTOK=100000 LLAMA_QSA_GQA=0 GGML_CUDA_FA_ROWS_MMA_MIN=32 GGML_CUDA_FA_ROWS_CHUNK=64 GGML_CUDA_FA_ROWS_UCAP=65536 LLAMA_QSA_IDX_CHUNK=0` and, optionally, `LLAMA_MTP_SUBVOCAB=<token list>`.

## Tools

The Python tools use only the standard library (plus numpy for the quant builders) and talk to llama-server over HTTP. Paths are hardcoded to the original lab layout, so edit them first.

- [`tg.py`](tools/tg.py): quick greedy decode speed.
- [`bench.py`](tools/bench.py): short chat, deep prefill at N thousand tokens, needle test. Deep and needle tests need any ~320K-token code corpus; ours is not included.
- [`kapi.py`](tools/kapi.py): a six-check quality gate (one and two tool calls, tool result follow-up, Turkish answer, runnable code, a reasoning trap).
- [`swarm_test.py`](tools/swarm_test.py): parallel slots, isolation and decode at depth. Results in [`notes/2026-12-06-parallel-slots.md`](notes/2026-12-06-parallel-slots.md).
- [`q6dense.py`](tools/q6dense.py), [`build_vision_hybrid.py`](tools/build_vision_hybrid.py), [`hibrit.py`](tools/hibrit.py), [`requant.py`](tools/requant.py): GGUF surgery with throttled writes.

## Limits

- One machine: RTX 3090 at 250 W, Ryzen 5 7600X, 32 GB RAM, Windows 11. Other cards and Linux were not tested.
- Runs vary by about 5-10%, mostly because speculative acceptance depends on the content.
- Only single-slot (`-np 1`) profiles are validated. Three slots with a unified KV cache worked in a short test, but they did not fit with vision and no profile was made.
- The code is a lab branch. It is not cleaned up for upstream, and some paths assume the shapes of this model.

## Credits

- [llama.cpp](https://github.com/ggml-org/llama.cpp) and the authors of the upstream work included here: MacarPeng (#33774), n-belokopytov (#33695), Andrene (#33819), eltkeyyy (#33786), am17an (#33702, backported as a105b19), leejet (#33463, backported as c59af87), and the reporter of issue #30860 for the k-pool fix.
- Unsloth for the GGUF quants and the imatrix, RadixArk for the DFlash2 draft, the Qwen team for the model.

## How this was made

Most of the code and scripts were written by AI coding agents (Claude Opus 5.5 and Gemini) working in my lab sessions. I chose what to try, what to keep and what to drop, and the agents built, measured and logged each step on my machine. The raw lab notes in [`notes/`](notes) are in Turkish and show where every number comes from.

## License

MIT, same as llama.cpp. See [LICENSE](LICENSE).
