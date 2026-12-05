# Qwen4 swarm denemesi (3 slot x 300K), 06.12.2026 gece

Sahip kararıyla yarıda kesildi, profil eklenmedi. Ölçülenler aşağıda, ham satırlar `swarm-u3nv.jsonl`, betik `tools\swarm_test.py`, Gemini koşusunun günlüğü `logs\srv-swarm-3x300k.log`.

Ortak: `Q6Dense-VisionFast`, MTP K2-48K (`-ctkd q4_0 -ctvd q4_0`), mapped KV `q8_0/q5_0` + `-cti q4_0`, `C=64 / UCAP=65536`, `-ub 512`, `-np 3 -c 921600` (slot başı 307.200), 250 W. Olay 129 = 0.

## Sonuçlar

| Ayar | VRAM | Kısa: 1 / 2 / 3 istek (slot başı tok/s) | 60K derinlik: 1 / 2 / 3 istek |
|---|---:|---|---|
| A. Ayrı KV (`--no-kv-unified`, varsayılan) + Vision, Gemini 00:26 | tepe 21.733 MiB | 129 / 77, 76 / 71, 66, 65 (toplam ~202) | ölçülmedi |
| B. Birleşik KV + Vision | açılışta 23.351 MiB | koşulmadı, 23.000 sınırının üstü | - |
| C. Birleşik KV (`--kv-unified --kv-unified-per-slot 307200 --cache-ram 0`), Vision yok | açılış 22.646, tepe 22.831 MiB | 143 / 96, 92 / 78, 73, 83 (toplam 205) | 92 / 75, 75 / 57, 53, 52 (toplam 139) |

- C izolasyon: üç eşzamanlı istek, her biri kendi şifresini verdi (ALPHA / BETA / GAMMA). Eşzamanlı ön dolum slot başı 1.017-1.172 tok/s; üç 60K istem birlikte 163 sn (slot başı 1.091-1.150).
- C'de sonraki turlar slotlarını LCP benzerliğiyle buldu (işlenen istem 37-339 token, yeniden okuma yok).
- C'de en düşük boş RAM 3,57 GB, kart 84°C'ye çıktı (bekçi eşiği 86).
- Koşulmadı: 60K derinlikte iğne izolasyonu, 290K derin slot ve onunla eşzamanlı decode.

## Koddan çıkanlar

- Hızlı satır yolu yalnız tek akışta açılıyor (`src\models\qwen4exp.cpp:1225`, `k->ne[3] == 1`). Ayrı KV'de birden fazla slot aynı ubatch'e girince maskeli yoğun yola düşüyor. Derinlikteki bedeli ölçülmedi.
- Birleşik KV'de `--cache-idle-slots` (varsayılan açık, `--cache-ram` ister) yeni iş gelince boştaki slotu RAM önbelleğine yazıp siliyor (`tools\server\server-context.cpp:1844-1863`). Swarm'da kapatılmalı; C'de `--cache-ram 0` ile kapalıydı.
- Upstream issue `#32181` bir sızıntı değil, hız sorunu: birleşik KV'de QSA öteki dizilerin bloklarını da puanlıyor. Bizim dalda indeksleyici yalnız ubatch'teki dizilerin havuzlarını puanlıyor ve maske dizi başına (`src\llama-memory-hybrid-idx.cpp:811-817`, `953-970`).
- Birleşik KV'de hesap tamponu 2.432 MiB. Vision'la sığmamasının sebebi büyük ihtimalle bu, tek slotlu profillerle karşılaştırma ayrı ölçülmedi.

## Not

AGENTS.md §4 azami 2 paralel istek diyor. Swarm profili eklenirse bu kural sahibin kararıyla değişmeli.
