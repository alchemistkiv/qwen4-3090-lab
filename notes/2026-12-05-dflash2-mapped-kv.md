# Qwen4-35B-A3B Yeni Deneyler: DFlash2, Zero-Copy Mapped Sparse KV, UD-IQ4_XS ve 512K (05.12.2026)

Amac: 05.12.2026 tarihinde upstream llama.cpp ve HF uzerine dusen yeni yama ve taslaklari (`#33819`, `#33786`, `#33695` DFlash2, `#33774` zero-copy mapped sparse KV) kendi `c97aa62` motorumuz uzerinde deneyip yeni profil adaylarini olcmek. Uretim profillerine (`Q1`-`Q7`) ve `qwen4-lab` dalina dokunulmadi.

## 1. Uygulanan yamalar (dal `exp-0512-dflash-kvoff`, taban `c97aa62`)

- **PR `#33819` (`top-k.cu`):** Tek satir kucuk `TOP_K` icin shared-memory bitonic fast-path ve `k == ncols` iota yolu (QSA indeksleyici hizlandirmasi).
- **PR `#33786` (`qwen4exp.cpp`):** `build_cvec` eklendi (`--control-vector` destegi artik sessizce yok sayilmiyor).
- **PR `#33695` (DFlash2 Qwen4 C++):** `LLAMA_LAYER_INPUT_ATTN_MIX` ile `RadixArk/Qwen4-35B-A3B-Dflash2` (`foobarbif` Q8_0 GGUF, 411,2 MB, `C:\AI\qwen4-lab\models\DFlash2\dflash2-Qwen4-35B-A3B-Q8_0.gguf`) destegi.
- **PR `#33774` (`--kv-offload-sparse` + `-cti`) + `qwen4-lab` `rows_chunked` birlik gather birlestirmesi (commit `045fc2a`):**
  - Ham PR `#33774` tek token (`n_tokens == 1`) disinda MTP (`n_tokens == 3`) ve prefill (`n_tokens == 512`) adimlarini yavas `mapped_prefill` yoluna (tam maske taramasi + `cudaStreamSynchronize`) dusuruyordu (`tg` 107-125 tok/s, 195K ajan 271,5 sn).
  - Bizim mevcut `rows_chunked` birlik gather cekirdegini (`ggml_cuda_flash_attn_ext_mma_f16_rows_chunked`) `mapped_kv` coklu-token (`Q->ne[3] >= 2`) yoluna bagladik: tek seferde birlesik PCIe gather + VRAM MMA F16, MTP dogrulamada sifir `cudaStreamSynchronize`.
  - Sonuc: `UD-IQ4_XS` 256K mapped KV uzerinde `tg` **124 -> 181,9 tok/s (+%50)**, `short t0.7` **107,5 -> 143,7 tok/s (+%34)**, Turkce duzyazi **79,9 -> 122,9 tok/s (+%54)**, 194K ajan **271,5 -> 207,2 sn (-64,3 sn)** oldu.

## 2. Olcum sonuclari (RTX 3090 24 GB, 250 W, GPU Vision Q5_0 acik, Olay 129 = 0)

| Kosul | Model / Baglam / Taslak | `tg.py` (kod) | `short t0.0 / t0.7` | Turkce `t0.0 / t0.7` | `deep128` (pp / tg) | `194K ajan` (9 adim) | Tepe VRAM | Kapi / Igne |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Deney 4 (taban `Q4` + `#33819`)** | `Q6Dense-VisionFast`, 256K VRAM KV, MTP K2-48K | 152-175 | 147,6 / 137,9 | 121,0 / 115,0 | 1.750 / 118,9 | **141,6 sn** (pp 1.862->1.459, tg 104-124) | 23.060 MiB | 6/6 |
| **Deney 1A (`DFlash2 Q8_0`)** | `Q6Dense-VisionFast`, 256K VRAM KV, DFlash2 `n=7` | **284-305** (%85,9 kabul) | **168,3** / 142,5 | **76,6 / 74,5** (%10 kabul) | 1.674 / **134,3** | **136,7 sn** (pp **2.103->1.741**, tg 83-114) | 22.893 MiB | **6/6** |
| **Deney 2B (`UD-IQ4_XS` + mapped v2)** | **`UD-IQ4_XS` (19,57 GB, Q8_0 yogun)**, 256K `q8_0/q8_0` mapped KV, MTP K2-48K | **176-182** | 143,9 / **143,7** | 111,7 / **122,9** | 1.117 / 101,7 | 207,2 sn (pp 1.297->988, tg 101-122) | **22.878 MiB** | **6/6** |
| **Deney 3B (`512K` + mapped v2)** | `Q6Dense-VisionFast`, **512K** `q8_0/q5_0` mapped KV, MTP K2-48K | 146-163 | 137,6 / 123,4 | - | 1.098 / 112,4 | - | **21.675 MiB** (2,9 GB bos!) | **6/6**, **460K igne 5/5** (912 pp, 74,6 tg) |
| **Deney 5 (`1M` + mapped v2)** | `Q6Dense-VisionFast`, **1.048.576** `q8_0/q5_0` mapped KV + `-cti q4_0`, MTP K2-48K | 120-153 | 123,4 / 113,2 | - | 1.088 / 96,2 | - | **22.192 MiB** (2,4 GB bos!) | **6/6**, **643K igne 5/5** (832 pp, 61,8 tg), bos RAM 4,16 GB |

## 3. Kurulan yeni profiller (sahip onayiyla eklendi)

1. **`Q8` `256k-iq4xs-vision` (en yuksek kalite + 256K + GPU Vision):** `UD-IQ4_XS` (tam Q8_0 yogun katmanlar + 4-bit uzmanlar, sifir sikistirma) + `--kv-offload-sparse` + tam `q8_0/q8_0` KV + GPU Vision Q5_0 + MTP K2-48K. Decode hizi `Q4` ile esit veya daha hizli (`182 tok/s` tg, `144` short, `123` Turkce, `22.878 MiB` VRAM), uzun okuma `~1.050-1.300 tok/s`.
2. **`Q9` `512k-vision` (yarim milyon baglam + 2,9 GB bos VRAM):** `Q6Dense-VisionFast` + 512K (`524.288`) mapped KV + GPU Vision Q5_0 + MTP K2-48K. **460K igne 5/5**, tepe VRAM sadece **21.675 MiB**.
3. **`Q10` `256k-dflash2-code` (kodlama/ajan turbo):** `Q6Dense-VisionFast` + 256K + GPU Vision + `DFlash2 Q8_0` (`n=7`). Kod uretimi **284-305 tok/s**, 194K ajan **136,7 sn** (en hizli ajan suresi, MTP prefill vergisi yok). Uyarisi: Turkce duzyazida ~75 tok/s.
4. **`Q11` `1m-vision` (tam 1 milyon baglam + GPU Vision + MTP):** `Q6Dense-VisionFast` + **1.048.576** mapped KV (`q8_0/q5_0` RAM, `-cti q4_0` VRAM) + GPU Vision Q5_0 + MTP K2-48K. **643K igne 5/5** (`832 tok/s` okuma, `61,8 tok/s` decode), tepe VRAM **22.192 MiB**, bos RAM `4,16 GB`.
5. **Motor guncellemesi (`llama-server-045fc2a.exe`):** `Q4`-`Q11` profilleri `#33819` (bitonic top-k), `#33786` (cvec), `#33695` (DFlash2), `#33774` + `rows_chunked` birlik gather yamasini kullanir; `Q1`-`Q3` ve `llama-server-c97aa62.exe` geri donus icin korundu. Yama: `runtime\llama-qwen4\0003-qwen4-lab-dflash2-mapped-kv-045fc2a.patch`.

## 4. PC koruma

- Tum derleme, 411 MB hiz kisitli indirme ve 5 GPU deney oturumu boyunca `stornvme` **Olay 129 = 0**.
- `bekci.ps1` tum GPU testleri boyunca acik tutuldu, oldurme olmadi, is bitince kapatildi.
- En dusuk bos RAM: `4,44 GB` (512K 460K igne sirasinda).


## 5. Faz 2 Zorlama Testleri (05-06.12 gece: IQ4_XS KLD + Zor Batarya, 512K IQ4_XS, C=64 Prefill, DFlash2 n=4 ve 1M DFlash2)

| Test | Ayar | `tg.py` | `short t0.0 / t0.7` | `deep32` (pp / tg) | `deep128` (pp / tg) | Tepe VRAM | Bos RAM / Kapi |
|---|---|---:|---:|---:|---:|---:|---|
| **Test 1A (sinir ustu)** | `UD-IQ4_XS` + **1M** + Vision + `DFlash2 n=7` | 285-303 | 149,6 / 167,7 | 1.450 / 112,2 | 1.249 / 100,5 | 23.987 MiB (cok dar!) | 0,48 GB RAM (gunluk onerilmez), 6/6 |
| **Test 1B (`512K IQ4_XS`)** | **`UD-IQ4_XS` + 512K** + Vision + MTP + `-cti q4_0` | 156-170 | 146,5 / 133,3 | 1.305 / 117,2 | 1.145 / **116,9** | **22.721 MiB** | **7,78 GB RAM**, 6/6 |
| **Test 1C (`C=64` prefill)** | `Q6Dense-VisionFast` + 512K + **`C=64, UCAP=65536, ub=1024`** + MTP | 160-163 | - | **1.427** / 115,9 (+%12) | **1.252** / 95,4 (+%14) | **21.590 MiB** (0 ek VRAM!) | Bedava +%14 mapped on dolum |
| **Test 3A (`DFlash2 n=4`)** | `Q6Dense-VisionFast` + 256K + Vision + **`DFlash2 n=4`** | 252-256 (%91,3 kabul) | **173,7 / 157,5** (REKOR!) | **2.278** / 134,8 (REKOR!) | - | **22.740 MiB** (-153 MiB) | Turkce 79,9 / **84,9 tok/s** (+%14) |
| **Test 3B (`1M DFlash2`)** | `Q6Dense-VisionFast` + **1M** + Vision + **`DFlash2 n=4` + `C=64` + `ub=512` + `-ctkd q4_0`** | **243,2** (%92,4 kabul) | - | **1.496 / 152,4** | **1.321 / 111,0** (+%21 pp) | **22.031 MiB** (2,5 GB bos!) | **5,42 GB RAM** |

### `UD-IQ4_XS` Kalite Dogrulamasi (KLD + 21 Maddelik Zor Batarya)

- **KLD (`ref-q4xl-f16.kld`):** **`0,0354 +- 0,0013`**, `Same top p: %94,79` — makinede olculen en dusuk KLD (`q6dense` `0,0384`, `Q6Dense-VisionFast` `0,0466`).
- **21 Maddelik Zor Batarya (`512K + C=64 + MTP + -cti q4_0`, `max_ctx=200.000`):** **`17 / 21` (%81,0)**, kategori ortalamasi **%83,3** (uzun baglam `4/4`, ajan `4/4`, Turkce `2/2`, talimat `2/2`, kodlama `4/6` `coding-30` gecti, matematik `1/3` `math-11/12` 16K dusunme siniri). Tepe VRAM `23.045 MiB`, ortalama `126 tok/s` decode, `1.123 tok/s` prefill, **Olay 129 = 0**.
- Not: `llama-server` DFlash2 acikken kullanilmayan `blk.40` (566 MiB) tensorlerini zaten otomatik atliyor (`unused tensor -- ignoring`).

### `Looped-Qwen4-35B-A3B` (`T=3`) Port ve Ekosistem Notlari

- `mlx/default_t3/loop_adapter_mlx.safetensors` yalniz 23,4 MB (54 tensor, 0 LoRA GEMM). `llama.cpp` portu icin ~350-450 satir gerekir (safetensors yukleyici + `llama_memory_hybrid_idx` 72 sanal katman + `qwen4exp.cpp` `L12..27` dongusu); `--kv-offload-sparse` sayesinde ekstra +%80 QSA KV RAM'de durur. Alternatif: `Niko1221/Strata` PR `#8197` Windows CUDA yolu.
- `cvec`: HF'de henuz yalniz `Qwen3.8-Flash-Next` cvec var, `Qwen4-35B-A3B` icin hazir cvec yok (yalniz Heretic/abliterated GGUF'ler var).
- Istemciler: DSH (`cordis.patch.yml`, `t3-acp-providers.yml`) ve OpenCode (`opencode.jsonc`) icinde `qwen4-160k-vision` ve `qwen4-256k-vision` var; `512k` ve `1m` girisleri henuz yok.
