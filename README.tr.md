# Tek RTX 3090'da Qwen4-35B-A3B

Qwen4-35B-A3B'yi tek bir 24 GB RTX 3090'da 1.048.576 tokene kadar bağlam ve GPU görüntü desteğiyle çalıştıran yamalı llama.cpp, hibrit GGUF kuantları ve başlatma profilleri. Bütün sayılar tek bir Windows 11 makinesinden, kart 250 W sınırındayken alındı.

Motor kodu [alchemistkiv/llama.cpp, `qwen4-3090-lab` dalı](https://github.com/alchemistkiv/llama.cpp/tree/qwen4-3090-lab) içinde: upstream `59b7165` üstüne 8 commit. Aynı commit'ler [`patches/`](patches) klasöründe.

## Hızlı başlangıç (Windows, derleme yok)

1. [Son sürümün](https://github.com/alchemistkiv/qwen4-3090-lab/releases/latest) bütün dosyalarını tek bir klasöre indir.
2. İçine `models` klasörü aç, [Unsloth UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS) klasöründeki iki dosyayı oraya koy (19,6 GB + 11 GB).
3. `powershell -ExecutionPolicy Bypass -File quickstart.ps1` çalıştır. 512K bağlam, görüntü ve MTP açılır; `-Profile 256k` ile 256K.

Gerekenler: Windows 10/11, 24 GB'lık bir RTX 30 kartı, NVIDIA sürücüsü 560 ya da üstü, 32 GB RAM, AVX2'li işlemci, Visual C++ 2015-2022 x64 çalışma kitaplığı. Adres `http://127.0.0.1:8080`.

## Öne çıkanlar

- 1M bağlam + görüntü 22,2 GB VRAM'e sığıyor; 643K tokende decode 61,8 tok/s, okuma 832 tok/s, 5 olguluk iğne testi 5/5.
- DFlash2 taslağıyla kod üretimi 243-256 tok/s, 32K'da okuma 2.278 tok/s.
- En düşük KLD UD-IQ4_XS ile 0,0354, 512K bağlamla 22,7 GB.
- Kendi yamalarımız: kuantlı KV için seyrek dikkat satır listeleri (32K'da decode +%28, 750 MiB az VRAM), çekirdek kaynaştırmaları (decode 160,7 -> 175,6 tok/s), mapped KV'de çok tokenli adımları satır listesi birleşim toplayıcısına bağlama (decode 124 -> 181,9 tok/s).
- Başkalarının açık PR'larından alınan kod (#33774, #33695, #33819) ve geri aktarılan upstream commit'leri README'de yazarlarıyla listeli.

Ayrıntılar, tablo, derleme ve sınırlar için İngilizce [README.md](README.md). Ham lab notları [`notes/`](notes) altında, Türkçe.

## Nasıl yapıldı

Kodun ve betiklerin çoğunu lab oturumlarımda çalışan yapay zekâ kodlama ajanları (Claude Opus 5.5 ve Gemini) yazdı. Neyin deneneceğine, neyin kalıp neyin atılacağına ben karar verdim; ajanlar her adımı benim makinemde kurdu, ölçtü ve kaydetti.
