"""Karisik (hibrit) GGUF ureticisi: iki kuantin AYNI isimli tensorlerini bit-bit kopyalayip birlestirir.
Yeniden kuantlama yok. Kaynaklar yerel dosya ya da HF URL'si olabilir (HTTP Range ile yalniz gereken bayt okunur).

  python hibrit.py plan  <taban> <ust> <butce_GiB>            -> secim listesi (stdout)
  python hibrit.py yaz   <taban> <ust> <butce_GiB> <cikti.gguf> [--hiz MBps]

Taban: tum tensorler buradan baslar. Ust: oncelik sirasina gore butce dolana kadar buradan alinir.
Oncelik: (1) uzman olmayan tensorler, (2) ffn_down_exps, (3) ffn_gate/up_exps; katmanlar disaridan iceri (0, son, 1, son-1...).
Metadata tabandan alinir, yalniz general.file_type ust ile uyusmazsa dokunulmaz (llama.cpp tensor tiplerine bakar).
"""
import os, struct, subprocess, sys, json

sys.path.insert(0, r"C:\AI\qwen4-lab\engines\llama-src\gguf-py")
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType  # noqa: E402

HIZ = 18_000_000  # bayt/sn, 150 Mbps alti


class Src:
    def __init__(self, loc):
        self.loc = loc
        self.remote = loc.startswith("http")
        self.f = None if self.remote else open(loc, "rb")

    def read(self, off, n):
        if not self.remote:
            self.f.seek(off)
            return self.f.read(n)
        for _ in range(8):
            r = subprocess.run(["curl", "-sSL", "--fail", "--limit-rate", str(HIZ), "-r", f"{off}-{off + n - 1}", self.loc],
                               capture_output=True)
            if r.returncode == 0 and len(r.stdout) == n:
                return r.stdout
        raise RuntimeError(f"aralik okunamadi {off}+{n}")


def parse(src):
    buf = bytearray()
    pos = [0]

    def need(n):
        while len(buf) < pos[0] + n:
            buf.extend(src.read(len(buf), max(1 << 22, n)))

    def rd(fmt):
        n = struct.calcsize(fmt)
        need(n)
        v = struct.unpack_from("<" + fmt, buf, pos[0])
        pos[0] += n
        return v[0] if len(v) == 1 else v

    def rstr():
        n = rd("Q")
        need(n)
        s = bytes(buf[pos[0]:pos[0] + n])
        pos[0] += n
        return s

    scal = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def rval(t):
        if t in scal:
            return rd(scal[t])
        if t == 8:
            return rstr()
        if t == 9:
            it, n = rd("I"), rd("Q")
            return [it, [rval(it) for _ in range(n)]]
        raise ValueError(t)

    assert rd("I") == 0x46554747, "GGUF degil"
    ver, nt, nkv = rd("I"), rd("Q"), rd("Q")
    kv_start = pos[0]
    kvs = {}
    for _ in range(nkv):
        k = rstr().decode()
        t = rd("I")
        kvs[k] = (t, rval(t))
    kv_end = pos[0]
    tensors = []
    for _ in range(nt):
        name = rstr().decode()
        nd = rd("I")
        dims = [rd("Q") for _ in range(nd)]
        typ_pos = pos[0]
        typ = rd("I")
        off = rd("Q")
        bs, ts = GGML_QUANT_SIZES[GGMLQuantizationType(typ)]
        ne = 1
        for d in dims:
            ne *= d
        tensors.append({"name": name, "dims": dims, "type": typ, "off": off, "nbytes": ne // bs * ts, "type_pos": typ_pos})
    align = kvs.get("general.alignment", (4, 32))[1]
    data_start = (pos[0] + align - 1) // align * align
    return {"ver": ver, "kv_raw": bytes(buf[kv_start:kv_end]), "nkv": nkv, "tensors": tensors,
            "align": align, "data_start": data_start, "kvs": kvs}


def onc(name, nlayer):
    # kucuk anahtar = once yukselt
    import re
    m = re.match(r"blk\.(\d+)\.", name)
    lay = int(m.group(1)) if m else -1
    dist = min(lay, nlayer - 1 - lay) if lay >= 0 else 0
    if "_exps" not in name:
        return (0, dist, name)
    if "ffn_down_exps" in name:
        return (1, dist, name)
    return (2, dist, name)


def plan(a, b, budget_gib):
    ta = {t["name"]: t for t in a["tensors"]}
    tb = {t["name"]: t for t in b["tensors"]}
    assert set(ta) == set(tb), "tensor kumeleri farkli"
    nlayer = 1 + max(int(n.split(".")[1]) for n in ta if n.startswith("blk."))
    gpu = lambda n: not n.startswith("token_embd") and "per_layer_token_embd" not in n and not n.startswith("mtp")
    total = sum(t["nbytes"] for n, t in ta.items() if gpu(n))
    budget = budget_gib * 2**30
    pick = set()
    for n in sorted(ta, key=lambda n: onc(n, nlayer)):
        if tb[n]["type"] == ta[n]["type"] or not gpu(n):
            continue
        extra = tb[n]["nbytes"] - ta[n]["nbytes"]
        if total + extra <= budget:
            pick.add(n)
            total += extra
    return pick, total


def write(a, b, sa, sb, pick, out):
    ta = {t["name"]: t for t in a["tensors"]}
    tb = {t["name"]: t for t in b["tensors"]}
    align = a["align"]
    order = [t["name"] for t in a["tensors"]]
    infos, off = [], 0
    for n in order:
        t = tb[n] if n in pick else ta[n]
        infos.append((n, t, off))
        off = (off + t["nbytes"] + align - 1) // align * align
    hdr = bytearray(struct.pack("<IIQQ", 0x46554747, a["ver"], len(order), a["nkv"]))
    hdr += a["kv_raw"]
    for n, t, o in infos:
        nb = n.encode()
        hdr += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(t["dims"]))
        hdr += b"".join(struct.pack("<Q", d) for d in t["dims"]) + struct.pack("<IQ", t["type"], o)
    pad = (-len(hdr)) % align
    hdr += b"\0" * pad
    with open(out + ".part", "wb") as f:
        f.write(hdr)
        base = len(hdr)
        done = 0
        for i, (n, t, o) in enumerate(infos):
            src, meta = (sb, b) if n in pick else (sa, a)
            data = src.read(meta["data_start"] + t["off"], t["nbytes"])
            f.seek(base + o)
            f.write(data)
            done += t["nbytes"]
            if i % 50 == 0:
                print(f"{i}/{len(infos)} {done / 2**30:.2f} GiB", flush=True)
        f.truncate(base + off)
    os.replace(out + ".part", out)


if __name__ == "__main__":
    cmd, la, lb, bud = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
    if "--hiz" in sys.argv:
        HIZ = int(float(sys.argv[sys.argv.index("--hiz") + 1]) * 1e6)
    sa, sb = Src(la), Src(lb)
    a, b = parse(sa), parse(sb)
    pick, total = plan(a, b, bud)
    print(json.dumps({"ust_sayisi": len(pick), "gpu_GiB": round(total / 2**30, 3),
                      "taban_tip": sorted({t["type"] for t in a["tensors"]}), "ust_tip": sorted({t["type"] for t in b["tensors"]})}))
    if cmd == "plan":
        for n in sorted(pick):
            print(n)
    else:
        write(a, b, sa, sb, pick, sys.argv[5])
        print("YAZILDI", sys.argv[5])
