"""Build a surgical hybrid Qwen4-35B-A3B GGUF optimized for GPU Vision + long context + speed.
Base: UD-Q3_K_XL-q6dense (all 40 dense layers stay crisp Q6_K!).
No double-quantization:
  - Insensitive MoE expert layers are copied bit-exact via HTTP Range from Unsloth UD-IQ3_S.
  - MTP draft layer (blk.40) experts are quantized cleanly from local pure Q8_0 (mtp-Qwen4-35B-A3B-Q8_0.gguf)
    using imatrix_unsloth.gguf -> IQ3_XXS (0.000 KLD impact on target model!).
All disk writes are strictly throttled (8 MiB chunks + fsync + 25 MB/s + Event 129 guard).

Usage:
  python build_vision_hybrid.py plan  <vision-opt|vision-light|mtp-only>
  python build_vision_hybrid.py build <vision-opt|vision-light|mtp-only> <out.gguf>
"""
import os
import struct
import subprocess
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hibrit  # noqa: E402
import requant  # noqa: E402

sys.path.insert(0, r"C:\AI\qwen4-lab\engines\llama-src\gguf-py")
from gguf.constants import GGMLQuantizationType  # noqa: E402

BASE = r"C:\AI\qwen4-lab\models\UD-Q3_K_XL-q6dense\Qwen4-35B-A3B-UD-Q3_K_XL-q6dense-00001-of-00002.gguf"
MTP_Q8 = r"C:\AI\qwen4-lab\models\MTP\mtp-Qwen4-35B-A3B-Q8_0.gguf"
IMAT = r"C:\AI\qwen4-lab\models\imatrix_unsloth.gguf"
LOCAL_VISION_OPT = r"C:\AI\qwen4-lab\models\Q6Dense-VisionOpt\Qwen4-35B-A3B-Q6Dense-VisionOpt-00001-of-00002.gguf"
URL_IQ3_S = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf"

IQ3_XXS = int(GGMLQuantizationType.IQ3_XXS)
IQ3_S = int(GGMLQuantizationType.IQ3_S)
CHUNK = 8 << 20
BASE_TIME = time.strftime("%Y-%m-%dT%H:%M:%S")
LOGF = r"C:\AI\qwen4-lab\logs\build_vision_hybrid.log"


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOGF, "a", encoding="utf-8") as f:
        f.write(s + "\n")


def evt_count():
    cmd = (
        "$e=Get-WinEvent -FilterHashtable @{LogName='System';ProviderName='stornvme';Id=129;"
        f"StartTime=[datetime]'{BASE_TIME}'}} -ErrorAction SilentlyContinue; if($e){{@($e).Count}}else{{0}}"
    )
    r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True)
    try:
        return int(r.stdout.strip())
    except ValueError:
        return 0


class Thr:
    def __init__(self, f, rate=25e6):
        self.f = f
        self.rate = rate
        self.written = 0
        self.since_check = 0
        self.seen = evt_count()

    def write(self, data):
        mv = memoryview(data)
        for i in range(0, len(mv), CHUNK):
            sl = mv[i : i + CHUNK]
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


def should_take_iq3s(name, mode):
    if mode == "mtp-only":
        return False
    if not (name.startswith("blk.") and "_exps.weight" in name):
        return False
    parts = name.split(".")
    blk = int(parts[1])
    kind = parts[2]
    if blk == 40:
        return False
    if mode == "vision-light":
        # Keep blk.0..7 and blk.16..31 untouched; trim only blk.8..15 down + blk.32..39 all exps
        if 8 <= blk <= 15 and kind == "ffn_down_exps":
            return True
        if 32 <= blk <= 39:
            return True
        return False
    if mode == "vision-fast":
        # ZERO IQ3_XXS anywhere (keeps fast IQ3_S/IQ4_XS CUDA kernels & ultra-low KLD):
        # blk.0..7 down -> IQ3_S (keeps gate/up at fast IQ3_S!), blk.8..15 down -> IQ4_XS, blk.32..39 all -> IQ3_S/IQ4_XS
        if 0 <= blk <= 7 and kind == "ffn_down_exps":
            return True
        if 8 <= blk <= 15 and kind == "ffn_down_exps":
            return True
        if 32 <= blk <= 39:
            return True
        return False
    if mode == "vision-opt":
        # Keep blk.16..31 untouched (including sensitive blk.24..31 at IQ4_XS/Q4_K);
        # take UD-IQ3_S experts on blk.0..7 (all), blk.8..15 (down), blk.32..39 (all).
        if 0 <= blk <= 7:
            return True
        if 8 <= blk <= 15 and kind == "ffn_down_exps":
            return True
        if 32 <= blk <= 39:
            return True
        return False
    raise ValueError(f"unknown mode {mode}")


def is_mtp_exp(name):
    return name in (
        "blk.40.ffn_gate_exps.weight",
        "blk.40.ffn_up_exps.weight",
        "blk.40.ffn_down_exps.weight",
    )


def iq3s_source_path(mode):
    if mode in ("vision-fast", "vision-light") and os.path.exists(LOCAL_VISION_OPT):
        return LOCAL_VISION_OPT
    return URL_IQ3_S


def make_plan(mode):
    base_h = hibrit.parse(hibrit.Src(BASE))
    src_iq3s_path = iq3s_source_path(mode) if mode != "mtp-only" else None
    iq3s_h = hibrit.parse(hibrit.Src(src_iq3s_path)) if src_iq3s_path else None
    iq3s_map = {t["name"]: t for t in iq3s_h["tensors"]} if iq3s_h else {}
    mtp_h = hibrit.parse(hibrit.Src(MTP_Q8))
    mtp_map = {t["name"]: t for t in mtp_h["tensors"]}

    align = base_h["align"]
    new = []
    off = 0
    saved_iq3s = 0
    saved_mtp = 0
    dl_bytes = 0
    for t in base_h["tensors"]:
        nt = dict(t)
        nt["src_kind"] = "base"
        if is_mtp_exp(t["name"]):
            mt = mtp_map[t["name"]]
            assert mt["dims"] == t["dims"] and mt["type"] == 8
            n_per_row = t["dims"][0]
            nrows = int(np.prod(t["dims"][1:]))
            mtp_tgt = IQ3_S if mode in ("vision-fast", "vision-light") else IQ3_XXS
            nt["type"] = mtp_tgt
            nt["nbytes"] = requant.ggml.ggml_row_size(mtp_tgt, n_per_row) * nrows
            nt["src_kind"] = "mtp_q8"
            nt["mtp_off"] = mtp_h["data_start"] + mt["off"]
            nt["mtp_nbytes"] = mt["nbytes"]
            saved_mtp += t["nbytes"] - nt["nbytes"]
        elif should_take_iq3s(t["name"], mode):
            ut = iq3s_map[t["name"]]
            assert ut["dims"] == t["dims"]
            if ut["nbytes"] < t["nbytes"]:
                nt["type"] = ut["type"]
                nt["nbytes"] = ut["nbytes"]
                nt["src_kind"] = "iq3s_remote"
                nt["remote_off"] = iq3s_h["data_start"] + ut["off"]
                saved_iq3s += t["nbytes"] - nt["nbytes"]
                dl_bytes += nt["nbytes"]
        nt["new_off"] = off
        off = (off + nt["nbytes"] + align - 1) // align * align
        new.append(nt)

    old_tot = sum(t["nbytes"] for t in base_h["tensors"])
    new_tot = sum(t["nbytes"] for t in new)
    return base_h, new, {
        "old_mib": old_tot / 1024**2,
        "new_mib": new_tot / 1024**2,
        "saved_total_mib": (old_tot - new_tot) / 1024**2,
        "saved_iq3s_mib": saved_iq3s / 1024**2,
        "saved_mtp_mib": saved_mtp / 1024**2,
        "remote_dl_mib": dl_bytes / 1024**2,
        "n_iq3s": sum(1 for t in new if t["src_kind"] == "iq3s_remote"),
        "n_mtp": sum(1 for t in new if t["src_kind"] == "mtp_q8"),
    }


def build(mode, out):
    base_h, new, info = make_plan(mode)
    log(f"BUILD mode={mode}: {info}")
    imat = requant.load_imatrix(IMAT)
    log(f"imatrix loaded: {len(imat)} tensors")
    align = base_h["align"]

    hdr = bytearray(struct.pack("<IIQQ", 0x46554747, base_h["ver"], len(new), base_h["nkv"]))
    hdr += base_h["kv_raw"]
    for t in new:
        nb = t["name"].encode()
        hdr += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(t["dims"]))
        hdr += b"".join(struct.pack("<Q", d) for d in t["dims"]) + struct.pack("<IQ", t["type"], t["new_off"])
    pad = (-len(hdr)) % align
    hdr += b"\0" * pad
    assert len(hdr) == base_h["data_start"], (len(hdr), base_h["data_start"])

    os.makedirs(os.path.dirname(out), exist_ok=True)
    part = out + ".part"
    src_base = open(BASE, "rb")
    src_mtp = open(MTP_Q8, "rb")
    src_remote = hibrit.Src(iq3s_source_path(mode))
    base_map = {t["name"]: t for t in base_h["tensors"]}

    fo = open(part, "wb")
    thr = Thr(fo, rate=25e6)
    thr.write(bytes(hdr))
    pos = 0

    for i, t in enumerate(new):
        assert pos <= t["new_off"]
        if pos < t["new_off"]:
            thr.write(b"\0" * (t["new_off"] - pos))
            pos = t["new_off"]

        if t["src_kind"] == "mtp_q8":
            src_mtp.seek(t["mtp_off"])
            raw = src_mtp.read(t["mtp_nbytes"])
            n_per_row = t["dims"][0]
            nrows = int(np.prod(t["dims"][1:]))
            x = np.ascontiguousarray(requant.deq_q8_0(raw, n_per_row * nrows))
            im = imat.get(t["name"])
            im_ptr = im.ctypes.data if im is not None and im.size == n_per_row else None
            dst = np.zeros(t["nbytes"], dtype=np.uint8)
            got = requant.ggml.ggml_quantize_chunk(t["type"], x.ctypes.data, dst.ctypes.data, 0, nrows, n_per_row, im_ptr)
            assert got == t["nbytes"], (t["name"], got, t["nbytes"])
            tname = GGMLQuantizationType(t["type"]).name
            log(f"quantized {t['name']} Q8_0 -> {tname} ({t['nbytes']/1024**2:.1f} MiB, imatrix={'yes' if im_ptr else 'no'})")
            thr.write(dst.tobytes())
            del x, dst, raw
        elif t["src_kind"] == "iq3s_remote":
            data = src_remote.read(t["remote_off"], t["nbytes"])
            assert len(data) == t["nbytes"]
            thr.write(data)
            del data
        else:
            bt = base_map[t["name"]]
            src_base.seek(base_h["data_start"] + bt["off"])
            left = t["nbytes"]
            while left:
                n = min(left, 32 << 20)
                thr.write(src_base.read(n))
                left -= n

        pos = t["new_off"] + t["nbytes"]
        if i % 100 == 0:
            log(f"tensor {i}/{len(new)} written {thr.written/2**30:.2f} GiB")

    end = (pos + align - 1) // align * align
    if end > pos:
        thr.write(b"\0" * (end - pos))
    fo.close()
    src_base.close()
    src_mtp.close()
    os.replace(part, out)
    log(f"DONE {out} ({os.path.getsize(out)/1024**2:.1f} MiB), Olay129={evt_count()}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    mode = sys.argv[2]
    if cmd == "plan":
        _, _, info = make_plan(mode)
        print(mode, info)
    elif cmd == "build":
        build(mode, sys.argv[3])
