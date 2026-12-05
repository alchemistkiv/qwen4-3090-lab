"""Yerinde yeniden kuantlama: GGUF icindeki secili Q8_0 tensorleri daha kucuk bir tipe (Q6_K/Q5_K) cevirir.
Yeni veri ayni ofsete yazilir (daha kucuk oldugu icin sigar), baslikta yalniz tip alani degisir; ek disk gerekmez.
Orijinal baytlar ve tipler yedek dosyasina yazilir, 'geri' komutu birebir eski haline dondurur.

  python requant.py uygula <gguf> <kural_dosyasi> <yedek_dizini> [--imatrix imatrix.gguf]
  python requant.py geri   <gguf> <yedek_dizini>
Kural dosyasi: satir basina  <tensor_adi_parcasi>=<q6_K|q5_K|q4_K|q8_0>
"""
import ctypes, json, os, re, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hibrit  # noqa: E402

TYPES = {"q8_0": 8, "q4_k": 12, "q5_k": 13, "q6_k": 14}
ggml = ctypes.CDLL(r"C:\AI\qwen4-lab\engines\llama-b12973\ggml-base.dll")
ggml.ggml_quantize_chunk.restype = ctypes.c_size_t
ggml.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
                                     ctypes.c_int64, ctypes.c_void_p]
ggml.ggml_row_size.restype = ctypes.c_size_t
ggml.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]


def deq_q8_0(raw, n):
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
    d = b[:, :2].copy().view(np.float16).astype(np.float32)
    q = b[:, 2:].copy().view(np.int8).astype(np.float32)
    return (q * d).reshape(-1)[:n]


def load_imatrix(path):
    if not path:
        return {}
    src = hibrit.Src(path)
    m = hibrit.parse(src)
    out, cnt = {}, {}
    for t in m["tensors"]:
        raw = src.read(m["data_start"] + t["off"], t["nbytes"])
        arr = np.frombuffer(raw, dtype=np.float32)
        if t["name"].endswith(".in_sum2"):
            out[t["name"][:-8]] = arr
        elif t["name"].endswith(".counts"):
            cnt[t["name"][:-7]] = arr
    res = {}
    for k, v in out.items():
        c = cnt.get(k)
        if c is not None and c.size == 1 and c[0] > 0:
            res[k] = (v / c[0]).astype(np.float32)
    return res


def apply(path, rules_file, bdir, imat_path):
    rules = []
    for line in open(rules_file, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#"):
            k, v = line.split("=")
            rules.append((k.strip(), TYPES[v.strip().lower()]))
    imat = load_imatrix(imat_path)
    m = hibrit.parse(hibrit.Src(path))
    os.makedirs(bdir, exist_ok=True)
    idx_path = os.path.join(bdir, "index.json")
    index = json.load(open(idx_path)) if os.path.exists(idx_path) else []
    done = {e["name"] for e in index}
    bfile = open(os.path.join(bdir, "orijinal.bin"), "ab")
    f = open(path, "r+b")
    saved = 0
    for t in m["tensors"]:
        tgt = next((ty for k, ty in rules if k in t["name"]), None)
        if tgt is None or t["type"] != 8 or t["name"] in done:
            continue
        n_per_row = t["dims"][0]
        nrows = 1
        for d in t["dims"][1:]:
            nrows *= d
        if n_per_row % 256 and tgt != 8:
            print("atla (satir 256'nin kati degil)", t["name"])
            continue
        f.seek(m["data_start"] + t["off"])
        raw = f.read(t["nbytes"])
        x = np.ascontiguousarray(deq_q8_0(raw, n_per_row * nrows))
        new_size = ggml.ggml_row_size(tgt, n_per_row) * nrows
        assert new_size <= t["nbytes"]
        dst = np.zeros(new_size, dtype=np.uint8)
        im = imat.get(t["name"])
        im_ptr = im.ctypes.data if im is not None and im.size == n_per_row else None
        got = ggml.ggml_quantize_chunk(tgt, x.ctypes.data, dst.ctypes.data, 0, nrows, n_per_row, im_ptr)
        assert got == new_size, (got, new_size)
        # once yedek
        boff = bfile.tell()
        bfile.write(raw)
        bfile.flush()
        os.fsync(bfile.fileno())
        index.append({"name": t["name"], "type": t["type"], "type_pos": t["type_pos"], "data_off": m["data_start"] + t["off"],
                      "nbytes": t["nbytes"], "backup_off": boff})
        json.dump(index, open(idx_path, "w"))
        # yeni veri, sonra tip
        f.seek(m["data_start"] + t["off"])
        f.write(dst.tobytes())
        f.seek(t["type_pos"])
        f.write(np.uint32(tgt).tobytes())
        f.flush()
        saved += t["nbytes"] - new_size
        print(f"{t['name']}: q8_0 -> {tgt} imatrix={'evet' if im_ptr else 'yok'}", flush=True)
    f.close()
    print(f"bitti, VRAM kazanci {saved / 2**20:.0f} MiB")


def revert(path, bdir):
    index = json.load(open(os.path.join(bdir, "index.json")))
    b = open(os.path.join(bdir, "orijinal.bin"), "rb")
    f = open(path, "r+b")
    for e in reversed(index):
        b.seek(e["backup_off"])
        raw = b.read(e["nbytes"])
        f.seek(e["data_off"])
        f.write(raw)
        f.seek(e["type_pos"])
        f.write(np.uint32(e["type"]).tobytes())
    f.close()
    print("geri alindi", len(index), "tensor")


if __name__ == "__main__":
    if sys.argv[1] == "uygula":
        im = sys.argv[sys.argv.index("--imatrix") + 1] if "--imatrix" in sys.argv else None
        apply(sys.argv[2], sys.argv[3], sys.argv[4], im)
    elif sys.argv[1] == "geri":
        revert(sys.argv[2], sys.argv[3])


def compact(path):
    """Bosluklari kapat: tensorleri ofset sirasinda one kaydir (hedef <= kaynak, yerinde guvenli), basligi guncelle."""
    m = hibrit.parse(hibrit.Src(path))
    align = m["align"]
    ts = sorted(m["tensors"], key=lambda t: t["off"])
    f = open(path, "r+b")
    new_off = 0
    moved = 0
    for t in ts:
        assert new_off <= t["off"]
        if new_off != t["off"]:
            src, dst, left = m["data_start"] + t["off"], m["data_start"] + new_off, t["nbytes"]
            while left:
                n = min(left, 64 << 20)
                f.seek(src); buf = f.read(n)
                f.seek(dst); f.write(buf)
                src += n; dst += n; left -= n
            pad = (-(new_off + t["nbytes"])) % align
            if pad:
                f.seek(m["data_start"] + new_off + t["nbytes"]); f.write(b"\0" * pad)
            f.seek(t["type_pos"] + 4)
            f.write(np.uint64(new_off).tobytes())
            moved += 1
        new_off = (new_off + t["nbytes"] + align - 1) // align * align
    f.truncate(m["data_start"] + new_off)
    f.close()
    print(f"sikistirildi: {moved} tensor tasindi, yeni boyut {(m['data_start'] + new_off) / 1e9:.3f} GB")


if __name__ == "__main__" and sys.argv[1] == "sikistir":
    compact(sys.argv[2])
