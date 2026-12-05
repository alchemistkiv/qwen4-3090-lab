"""Gece E: uzman disi Q8_0 tensorleri upstream'den al, Q6_K'ya cevir, yeni GGUF yaz.
Tum buyuk yazmalar kisitli: 8 MB parca + fsync + hiz siniri, her ~1 GB'ta stornvme Olay 129 kontrolu.
  python q6dense.py fetch                       -> upstream'den Q8_0 tensorleri (tmp-q8\\orig-q8.bin) alir
  python q6dense.py build <cikti.gguf> <all|qkv-ssm>
Olay 129 gorulurse: 60 sn bekle, hizi yariya indir, devam; 3 olay olursa dur (cikis kodu 3).
"""
import json, os, struct, subprocess, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hibrit  # noqa: E402
import requant  # noqa: E402

URL = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"
PROD = r"C:\AI\qwen4-lab\models\UD-Q3_K_XL\Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"
STAGE = r"C:\AI\qwen4-lab\tmp-q8"
IMAT = r"C:\AI\qwen4-lab\models\imatrix_unsloth.gguf"
RULES = ["attn_qkv_gate", "ssm_out", "attn_q", "attn_output", "hc_attn_down_inject", "hc_ffn_down_inject",
         "hc_attn_up", "hc_ffn_up", "ffn_down_shexp", "ffn_gate_shexp", "ffn_up_shexp"]
Q6 = 14
BASE_TIME = time.strftime("%Y-%m-%dT%H:%M:%S")  # betik baslangici; Olay 129 bu andan sonra sayilir
CHUNK = 8 << 20
LOGF = r"C:\AI\qwen4-lab\logs\q6dense.log"


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOGF, "a", encoding="utf-8") as f:
        f.write(s + "\n")


def evt_count():
    cmd = ("$e=Get-WinEvent -FilterHashtable @{LogName='System';ProviderName='stornvme';Id=129;"
           f"StartTime=[datetime]'{BASE_TIME}'}} -ErrorAction SilentlyContinue; if($e){{@($e).Count}}else{{0}}")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True)
    try:
        return int(r.stdout.strip())
    except ValueError:
        return 0


class Thr:
    """Kisitli yazici: 8 MB parca, fsync, hedef hiz; her ~1 GB'ta Olay 129 denetimi."""

    def __init__(self, f, rate=25e6):
        self.f, self.rate = f, rate
        self.written = 0
        self.since_check = 0
        self.seen = 0

    def write(self, data):
        mv = memoryview(data)
        for i in range(0, len(mv), CHUNK):
            sl = mv[i:i + CHUNK]
            t0 = time.time()
            self.f.write(sl)
            self.f.flush()
            os.fsync(self.f.fileno())
            self.written += len(sl)
            self.since_check += len(sl)
            dt = len(sl) / self.rate - (time.time() - t0)
            if dt > 0:
                time.sleep(dt)
            if self.since_check >= (1 << 30):
                self.since_check = 0
                self.check()

    def check(self):
        n = evt_count()
        if n > self.seen:
            log(f"OLAY129 gorundu: toplam {n} (onceki {self.seen}); 60 sn bekle, hiz yariya")
            self.seen = n
            if n >= 3:
                log("3 olay: DURUYORUM")
                self.f.flush()
                sys.exit(3)
            time.sleep(60)
            self.rate /= 2
            log(f"yeni hiz {self.rate / 1e6:.1f} MB/s")
        else:
            log(f"yazilan {self.written / 2**30:.2f} GiB, Olay129={n}, hiz {self.rate / 1e6:.1f} MB/s")


def rule_of(name):
    return next((k for k in RULES if k in name), None)


def fetch():
    up = hibrit.parse(hibrit.Src(URL))
    pr = hibrit.parse(hibrit.Src(PROD))
    tp = {t["name"]: t for t in pr["tensors"]}
    todo = []
    for t in up["tensors"]:
        if rule_of(t["name"]) and t["type"] == 8:
            assert tp[t["name"]]["dims"] == t["dims"]
            todo.append(t)
    log("indirilecek tensor", len(todo), "toplam", sum(t["nbytes"] for t in todo) / 2**20, "MiB")
    os.makedirs(STAGE, exist_ok=True)
    idx_path = os.path.join(STAGE, "index.json")
    index = json.load(open(idx_path)) if os.path.exists(idx_path) else {}
    bin_path = os.path.join(STAGE, "orig-q8.bin")
    f = open(bin_path, "ab")
    thr = Thr(f)
    thr.seen = evt_count()
    for t in todo:
        if t["name"] in index:
            continue
        data = hibrit.Src(URL).read(up["data_start"] + t["off"], t["nbytes"])
        assert len(data) == t["nbytes"], (t["name"], len(data), t["nbytes"])
        off = f.tell()
        thr.write(data)
        index[t["name"]] = {"off": off, "nbytes": t["nbytes"], "dims": t["dims"]}
        json.dump(index, open(idx_path, "w"))
    f.close()
    log("fetch bitti", len(index), "tensor, olay129 =", evt_count())


def build(out, mode):
    pr = hibrit.parse(hibrit.Src(PROD))
    index = json.load(open(os.path.join(STAGE, "index.json")))
    q8bin = open(os.path.join(STAGE, "orig-q8.bin"), "rb")
    imat = requant.load_imatrix(IMAT)
    log("imatrix tensor sayisi", len(imat))
    sel = (lambda n, r: True) if mode == "all" else (lambda n, r: r in ("attn_qkv_gate", "ssm_out"))
    align = pr["align"]
    pick = {}
    for t in pr["tensors"]:
        r = rule_of(t["name"])
        if r and t["type"] == 13 and t["name"] in index and sel(t["name"], r):
            pick[t["name"]] = r
    log("Q6_K'ya cevrilecek", len(pick), "tensor, kip", mode)
    # yeni tensor tablosu
    new = []
    off = 0
    for t in pr["tensors"]:
        nt = dict(t)
        if t["name"] in pick:
            n_per_row = t["dims"][0]
            nrows = int(np.prod(t["dims"][1:])) if len(t["dims"]) > 1 else 1
            assert n_per_row % 256 == 0
            nt["type"] = Q6
            nt["nbytes"] = requant.ggml.ggml_row_size(Q6, n_per_row) * nrows
        nt["new_off"] = off
        off = (off + nt["nbytes"] + align - 1) // align * align
        new.append(nt)
    hdr = bytearray(struct.pack("<IIQQ", 0x46554747, pr["ver"], len(new), pr["nkv"]))
    hdr += pr["kv_raw"]
    for t in new:
        nb = t["name"].encode()
        hdr += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(t["dims"]))
        hdr += b"".join(struct.pack("<Q", d) for d in t["dims"]) + struct.pack("<IQ", t["type"], t["new_off"])
    pad = (-len(hdr)) % align
    hdr += b"\0" * pad
    assert len(hdr) == pr["data_start"], (len(hdr), pr["data_start"])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    part = out + ".part"
    src = open(PROD, "rb")
    fo = open(part, "wb")
    thr = Thr(fo)
    thr.seen = evt_count()
    thr.write(bytes(hdr))
    pos = 0  # veri bolumu icindeki yazma konumu
    stats = []
    for i, t in enumerate(new):
        assert pos <= t["new_off"]
        if pos < t["new_off"]:
            thr.write(b"\0" * (t["new_off"] - pos))
            pos = t["new_off"]
        if t["name"] in pick:
            ix = index[t["name"]]
            q8bin.seek(ix["off"])
            raw = q8bin.read(ix["nbytes"])
            n_per_row = t["dims"][0]
            nrows = int(np.prod(t["dims"][1:])) if len(t["dims"]) > 1 else 1
            x = np.ascontiguousarray(requant.deq_q8_0(raw, n_per_row * nrows))
            im = imat.get(t["name"])
            im_ptr = im.ctypes.data if im is not None and im.size == n_per_row else None
            dst = np.zeros(t["nbytes"], dtype=np.uint8)
            got = requant.ggml.ggml_quantize_chunk(Q6, x.ctypes.data, dst.ctypes.data, 0, nrows, n_per_row, im_ptr)
            assert got == t["nbytes"], (got, t["nbytes"])
            if i % 25 == 0 or "qkv_gate" in t["name"]:
                stats.append((t["name"], "imatrix" if im_ptr else "imatrix-yok"))
            thr.write(dst.tobytes())
            del x, dst, raw
        else:
            # uretim dosyasindan bit-bit kopya (orijinal tensor)
            o = pr["data_start"] + [p for p in pr["tensors"] if p["name"] == t["name"]][0]["off"]
            src.seek(o)
            left = t["nbytes"]
            while left:
                n = min(left, 64 << 20)
                thr.write(src.read(n))
                left -= n
        pos = t["new_off"] + t["nbytes"]
        if i % 100 == 0:
            log(f"tensor {i}/{len(new)} yazilan {thr.written / 2**30:.2f} GiB")
    end = (pos + align - 1) // align * align
    if end > pos:
        thr.write(b"\0" * (end - pos))
    fo.close()
    os.replace(part, out)
    log("YAZILDI", out, os.path.getsize(out), "bayt, olay129 =", evt_count())
    miss = [s for s in stats if s[1] == "imatrix-yok"]
    log("imatrix yok olan ornekler:", miss[:5])


if __name__ == "__main__":
    if sys.argv[1] == "fetch":
        fetch()
    elif sys.argv[1] == "build":
        build(sys.argv[2], sys.argv[3])
