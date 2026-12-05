# Qwen4-35B-A3B Gece Optimizasyonu: GPU Vision, CUDA Kaynastirma, MTP Alt-Sozluk ve 320K Baglam (05.12.2026)

Amac: Mevcut uretim profillerini (`Q1` 224k, `Q2` 128k, `Q3` 256k, `llama-server.exe`, `UD-Q3_K_XL-q6dense`) hic bozmadan Qwen4-35B-A3B modeline hiz ve baglam kaybi olmadan GPU Vision eklemek, motoru daha da hizlandirmak ve baglam penceresini mumkun oldugunca genisletmek.

## 1. Motor Optimizasyonlari (commit `c97aa62`, `llama-server-c97aa62.exe`)

Taban `3816ebc` uzerine `C:\AI\qwen4-lab\engines\llama-src` (`qwen4-lab` dali) icinde 14 dosyada su degisiklikler yapildi (yama: `runtime\llama-qwen4\0002-qwen4-lab-vision-fuse-k2-c97aa62.patch`):

- **QFUSE (`GGML_CUDA_QFUSE`, varsayilan acik):** K6 `q8_dedup_arena` 8 yuvaya ve bitisik `reshape` eslestirmesine genisletildi; `scale_silu_q8_1_f32`, `dsv4_hc_pre_q8_1_f32` ve `rms_norm_mul_2048_q8_1_f32` cekirdekleri dogrudan bit-birebir `block_q8_1` uretir. Tokende ~240 `quantize_q8_1` baslatmasi kalkti.
- **K4 (`GGML_CUDA_QSA_ROWS_FUSE`, varsayilan acik):** Katmandan bagimsiz `qsa_pzero`, `qsa_weights`, `qsa_live_tail` grafa tek seferde cikarildi ve 19 dugumlu QSA satir listesi + maske blogu tek CUDA cekirdeginde (`qsa_rows_mask_kernel`) birlestirildi (tokende -190+ cekirdek).
- **K8-lite (`GGML_CUDA_GDN_GATE_FUSE`, varsayilan acik):** GDN kapi on hazirligi (`sigmoid(beta)`, `softplus(alpha + dt) * ssm_a`) tek cekirdekte (`gdn_gates_f32`) birlestirildi (tokende -60 cekirdek).
- **K2 (`LLAMA_MTP_SUBVOCAB`):** Yalniz `graph_mtp` (taslak, hedef modele dokunmaz!) icinde secili 49.152 tokenlik alt-sozluk (`models\mtp-subvocab-smart-48k.txt`, 78,75 MiB Q6_K; gercek tokenize kapsama: %100,00 Turkce, %100,00 Ingilizce/Python, %99,83 kod) uzerinden `lm_head` hesaplanip `ggml_fill` + `ggml_set_rows` ile geri yerlestirilir. Hedef KLD etkisi `0,0000`, MTP `lm_head` 5,1x hizli.
- **Kpool Rezervasyon Siniri (`LLAMA_KPOOL_RESERVE_CAP=1024`):** `llama-memory-hybrid-idx.cpp` icindeki hayalet `n_new = n_pool_real` ayrilimi giderildi. Taslak hesaplama tamponu 224K'da `146,8 -> 36,2 MiB` (-110,6 MiB), 256K'da `165 -> 42,0 MiB`, 320K'da `51,8 MiB` oldu.
- **Uyarlanabilir C-Parca Birlesimi (`GGML_CUDA_FA_ROWS_UCAP`):** `fattn.cu` icinde sikisik f16 K/V birlesim tamponuna ust sinir (ornek `C=32 UCAP=32768`) ve tasma halinde ozyineli bolme geri donusu eklendi.
- **Upstream aktarimlari:** `a105b19` (`MTP eh_proj` tek matmul) ve `c59af87` (toplu bitisik `concat`).
- **Taslak KV `-ctkd q4_0 -ctvd q4_0` + `-b 1024`/`512`:** Hedef KLD sifir etkiyle 98-140 MiB ek VRAM kazanimi ve esit `draft_acc` (`0,83`).

### Motor A/B (ayni `UD-Q3_K_XL-q6dense`, 224K + MTP, acgozlu 3/3 bit-birebir)

| Kosul | `tg.py` (tok/s) | `short t0.0` (tok/s) | `short t0.7` (tok/s) | Taslak tamponu | VRAM (MiB) |
|---|---:|---:|---:|---:|---:|
| Taban (yeni bayraklar kapali) | 160,7 | 131,2 | 128,5 | 146,8 MiB | 22.304 |
| Yeni motor (QFUSE+K4+K8+KPOOL) | 166,5 (+%3,6) | 142,0 (+%8,2) | 138,3 (+%7,6) | 36,2 MiB | 22.192 (-112) |
| Yeni motor + K2-48K (`n-max 2`) | **175,6** (soguk tepe **191,4**, +%9,3) | **149,0-152,9** (+%16,5) | **143,8-144,0** (+%12,1) | 36,2 MiB | 22.772 (1,15 GB masaustu) |

Not: `--spec-draft-n-max 3` hem `p-min 0.5` (113 tok/s) hem sabit `p-min 0.0` (166-168 tok/s) ile elendi; `n-max 2` acik ara en hizli.

## 2. Vision (mmproj) ve Cerrahi Hibrit Kuantlama

- Resmi `mmproj-Qwen4-35B-A3B-Q8_0.gguf` (585,7 MiB) indirildi ve yalniz `v.blk.*` Q8_0 tensorleri Q5_0'a cevrilerek (`mm.0`/`mm.2` projektor Q8_0, `ffn_down` F16 korundu) `mmproj-Qwen4-35B-A3B-Q5_0.gguf` (486,6 MiB, **-99,1 MiB**) uretildi.
- CPU Vision (`--no-mmproj-offload`) 1080p panoda 51,6 sn surerken GPU Vision **1,37-1,57 sn** (33x hizli). `mmproj-Q5_0` ve `mmproj-Q8_0` ayni dogruluk (13/13) ve hizi verdi.
- Iki cerrahi hibrit GGUF, tum 40 yogun katman `Q6_K` korunarak ve cift kuantlama yapilmadan (`build_vision_hybrid.py`, 25 MB/s + fsync, Olay 129 = 0) uretildi:
  1. **`Q6Dense-VisionFast` (17.148 MiB, -918 MiB, SIFIR `IQ3_XXS`):** `blk.0..7 down` `IQ3_S`, `blk.8..15 down` `IQ4_XS`, `blk.32..39` `IQ3_S/IQ4_XS`, `blk.40` MTP `Q8_0 -> IQ3_S`. KLD `0,0466 +- 0,0016`, PPL(Q) `2,5519` (tabandan dusuk), Same top p `%93,96`. **21 maddelik zor batarya: `17/21` (%81,0, kategori ort. %83,3, dunku `q6dense` %71,4 / 15-21 sonucunu gecti!)**.
  2. **`Q6Dense-VisionOpt` (16.920 MiB, -1.146 MiB):** `blk.0..7 gate/up` ve `blk.40` `IQ3_XXS`. KLD `0,0472`, Same top p `%94,06`. **320K (327.680) baglam + GPU Vision + MTP** ile 22.842 MiB tepede calisir, **305K igne 5/5** gecer.

## 3. Yeni Profiller ve Karsilastirma (Mevcut `Q1`/`Q2`/`Q3` Dokunulmadi)

| Panel / Profil | Model | Baglam | Vision (GPU) | Tepe VRAM (1,15 GB masaustu) | Decode `tg` | 128K okuma | 1080p Vision | Dogrulama |
|---|---|---|---|---:|---:|---:|---:|---|
| `Q1` `224k` (eski varsayilan) | `q6dense` | 224K | Yok | ~22,8 GB | 164-169 | ~1.600 | - | kapi 6/6, batarya 15/21 |
| `Q4` **`256k-vision`** (onerilen) | `Q6Dense-VisionFast` | **256K** | **Q5_0** | **22.916 MiB** | **168-170** | **1.635** (`ub 512`) / **1.674** (`ub 1024`) | **1,41 sn** | **Vision 13/13, batarya 17/21, kapi 6/6, 245K igne 5/5, turkce 2/40** |
| `Q5` **`320k-vision`** (en uzun) | `Q6Dense-VisionOpt` | **320K** | **Q5_0** | **22.842 MiB** | 161 | 1.366 | **1,57 sn** | **Vision 13/13, 305K igne 5/5, kapi 6/6** |
| `Q6` **`160k-q6-vision`** (0 sikistirma) | `q6dense` (KLD 0,0384) | 160K | **Q8_0 (tam)** | **22.767 MiB** | **181,5** | ~1.800 | **1,37 sn** | **Vision 12/13 (100% OCR), 1,5 GB bos VRAM** |
| `Q7` **`224k-turbo`** (en hizli) | `q6dense` (KLD 0,0384) | 224K | Yok | **22.954 MiB** | **191,4** (sicak 174) | **1.834** (32K **2.094**) | - | **short 152,9 (+%16,5), ajan 188K 9 adim 144,8 sn** |

Notlar:
- `ajan.py` (gercek 9 adimli 187K-188K kodlama ajani): `Q6Dense-VisionFast` 256K + GPU Vision (`145,5 sn`, adim okuma `1.922 -> 1.399`, decode `100-114`) ile `q6dense` 224K Vision'siz (`144,8 sn`) arasinda **%0,5 fark** (pratikte birebir ayni hiz!).
- NVMe guvenligi: Tum GGUF yazimlari ve ikili kopyasi `25 MB/s + fsync` ile **0 Olay 129** uretmistir (yalniz 07:03'teki `link.exe` 2x550 MB yazimi 3 olay kaydetti; sonrasinda 0).
- Istemci notu: Pi (`~/.pi/agent/models.json`), DSH (`~/.dsh/patches/t3-acp-providers.yml`) ve OpenCode icinde mevcut `qwen4-local/qwen4-35b-a3b` kaydi bozulmamasi icin dokunulmadi (`input: [text]`). Vision profilleriyle (`Q4`/`Q5`/`Q6`) gorsel gondermek istendiginde ilgili istemci ayarinda `input` listesine `image` eklenmesi yeterlidir.
