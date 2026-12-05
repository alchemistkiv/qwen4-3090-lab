"""Qwen4 paralel slot (swarm) testi: kisa esz. hiz, izolasyon, derinlikte esz. hiz, derin slot + igne.
  python swarm_test.py <port> <tag> [fazlar=short,iso,depth,deep] [d60=60000] [d290=290000]
Sonuc: C:/AI/qwen4-lab/results/swarm/<tag>.jsonl. Sunucu PID'i logs/srv.pid (srv.ps1 yazar).
Guvenlik: VRAM > 23300 MiB ya da bos RAM < 2,5 GB olursa sunucuyu oldurur ve cikar.
"""
import concurrent.futures as cf, ctypes, json, os, re, subprocess, sys, threading, time, urllib.request

PORT, TAG = int(sys.argv[1]), sys.argv[2]
PHASES = (sys.argv[3] if len(sys.argv) > 3 else "short,iso,depth,deep").split(",")
D60 = int(sys.argv[4]) if len(sys.argv) > 4 else 60000
D290 = int(sys.argv[5]) if len(sys.argv) > 5 else 290000
BASE = f"http://127.0.0.1:{PORT}"
LAB = r"C:\AI\qwen4-lab"
os.makedirs(LAB + r"\results\swarm", exist_ok=True)
OUT = open(LAB + rf"\results\swarm\{TAG}.jsonl", "a", encoding="utf-8")
VRAM_MAX, RAM_MIN = 23300, 2.5


def emit(row):
    row = {"tag": TAG, "t": time.strftime("%H:%M:%S"), **row}
    j = json.dumps(row, ensure_ascii=False)
    print(j, flush=True)
    OUT.write(j + "\n")
    OUT.flush()


class MS(ctypes.Structure):
    _fields_ = [("len", ctypes.c_uint32), ("load", ctypes.c_uint32), ("totPhys", ctypes.c_uint64), ("availPhys", ctypes.c_uint64),
                ("totPage", ctypes.c_uint64), ("availPage", ctypes.c_uint64), ("totVirt", ctypes.c_uint64),
                ("availVirt", ctypes.c_uint64), ("ext", ctypes.c_uint64)]


def mem():
    m = MS()
    m.len = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.availPhys / 2**30, m.availPage / 2**30


PEAK = {"vram": 0, "ram_min": 99.0, "commit_min": 999.0, "temp_max": 0}
STATE = {"stop": False, "abort": None}


def kill_server(why):
    STATE["abort"] = why
    try:
        pid = open(LAB + r"\logs\srv.pid").read().strip()
        subprocess.run(["taskkill", "/F", "/PID", pid], capture_output=True)
    except Exception:
        pass
    emit({"phase": "ABORT", "why": why, **PEAK})


def sampler():
    while not STATE["stop"]:
        try:
            s = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,temperature.gpu", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=5).stdout.strip().split(",")
            v, t = int(s[0]), int(s[1])
            PEAK["vram"] = max(PEAK["vram"], v)
            PEAK["temp_max"] = max(PEAK["temp_max"], t)
            r, c = mem()
            PEAK["ram_min"] = round(min(PEAK["ram_min"], r), 2)
            PEAK["commit_min"] = round(min(PEAK["commit_min"], c), 2)
            if STATE["abort"] is None and (v > VRAM_MAX or r < RAM_MIN):
                kill_server(f"vram {v} MiB, ram {r:.2f} GB")
        except Exception:
            pass
        time.sleep(1)


def post(path, body, timeout=3600):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def chat(messages, max_tokens, temp=0.0, cache=True):
    t0 = time.time()
    o = post("/v1/chat/completions", {"model": "qwen4-35b-a3b", "messages": messages, "max_tokens": max_tokens,
                                      "temperature": temp, "reasoning_effort": "off", "cache_prompt": cache})
    tm = o.get("timings", {})
    return {"wall": round(time.time() - t0, 2), "n": tm.get("predicted_n", 0), "tg": round(tm.get("predicted_per_second", 0), 1),
            "pp_n": tm.get("prompt_n"), "pp": round(tm.get("prompt_per_second", 0), 1), "cache_n": tm.get("cache_n"),
            "prompt_tokens": o.get("usage", {}).get("prompt_tokens"),
            "acc": (round(tm["draft_n_accepted"] / tm["draft_n"], 2) if tm.get("draft_n") else None),
            "txt": o["choices"][0]["message"].get("content") or ""}


def par(fns):
    t0 = time.time()
    with cf.ThreadPoolExecutor(len(fns)) as ex:
        res = list(ex.map(lambda f: f(), fns))
    return res, round(time.time() - t0, 2)


def guard():
    if STATE["abort"]:
        raise SystemExit("ABORT: " + STATE["abort"])


threading.Thread(target=sampler, daemon=True).start()
_slots = json.loads(urllib.request.urlopen(BASE + "/slots", timeout=10).read())
emit({"phase": "start", "phases": PHASES, "slots": len(_slots), "n_ctx_slot": [s.get("n_ctx") for s in _slots], **PEAK})

CODE = ["Write a Python class implementing a thread-safe ring buffer with push, pop, and resize methods. Code only.",
        "Write a Python class implementing a min-heap priority queue with decrease_key and pop_min methods. Code only.",
        "Write a Python class implementing a Trie with insert, search, starts_with, and delete methods. Code only."]

if "short" in PHASES:
    for k in (1, 2, 3):
        guard()
        res, wall = par([lambda p=p: chat([{"role": "user", "content": p}], 300, 0.0, cache=False) for p in CODE[:k]])
        tot = sum(r["n"] for r in res)
        emit({"phase": "short", "par": k, "wall": wall, "tot": tot, "agg": round(tot / wall, 1),
              "tg": [r["tg"] for r in res], "acc": [r["acc"] for r in res], **PEAK})

if "iso" in PHASES:
    guard()
    filler = " ".join(f"log_entry_{i}_ok" for i in range(600))
    sec = ["ALPHA-111", "BETA-222", "GAMMA-333"]
    res, wall = par([lambda s=s: chat([{"role": "user", "content": f"Remember ONLY this secret code: {s}.\n{filler}\nWhat is your secret code? Reply ONLY with the code."}], 40, 0.0)
                     for s in sec])
    ok = all(sec[i] in res[i]["txt"] and all(sec[j] not in res[i]["txt"] for j in range(3) if j != i) for i in range(3))
    emit({"phase": "iso", "ok": ok, "wall": wall, "ans": [r["txt"].strip()[:40] for r in res], "pp": [r["pp"] for r in res], **PEAK})

CTX = open(r"C:\AI\inkling-lab\llamampere\tur2\ctx320k.txt", encoding="utf-8").read()
probe = CTX[:200000]
RATIO = len(probe) / len(post("/tokenize", {"content": probe})["tokens"])
NOTE = "// NOTE: the deployment key of the {m} module is {c}. Keep it.\n"


def make_doc(start, n_tok, needles):
    body = CTX[start:start + int(n_tok * RATIO)]
    for frac, m, c in sorted(needles, reverse=True):
        pos = body.find("\n", int(len(body) * frac)) + 1
        body = body[:pos] + NOTE.format(m=m, c=c) + body[pos:]
    return "Source dump:\n\n```\n" + body + "\n```\n\n"


NQ1 = "Earlier in the source dump there is one NOTE comment giving the deployment key of a module. Reply with `module: key` only."
SLOT_NEEDLE = [("billing", "KX-4471"), ("router", "QZ-9013"), ("scheduler", "MV-2268")]
CODE_D = ["Ignore the dump for now. Write a Python class implementing a thread-safe LRU cache with get, put, delete and resize methods. Code only.",
          "Ignore the dump for now. Write a Python class implementing an interval tree with insert, delete and overlap queries. Code only.",
          "Ignore the dump for now. Write a Python class implementing a token bucket rate limiter with refill, consume and stats methods. Code only."]
convs = []

if "depth" in PHASES or "deep" in PHASES:
    n_chars = int(D60 * RATIO)
    starts = [0, len(CTX) - 2 * n_chars - 4000, len(CTX) - n_chars - 2000]
    for i in range(3):
        m, c = SLOT_NEEDLE[i]
        convs.append([{"role": "user", "content": make_doc(starts[i], D60, [(0.4, m, c)]) + "Reply with just OK."}])
    guard()
    res, wall = par([lambda i=i: chat(convs[i], 4) for i in range(3)])
    for i in range(3):
        convs[i].append({"role": "assistant", "content": res[i]["txt"]})
    emit({"phase": "fill60", "ratio": round(RATIO, 3), "wall": wall, "prompt": [r["prompt_tokens"] for r in res],
          "pp": [r["pp"] for r in res], "pp_n": [r["pp_n"] for r in res], **PEAK})

    for k in (1, 2, 3):
        guard()
        for i in range(k):
            convs[i].append({"role": "user", "content": CODE_D[(i + k) % 3]})
        res, wall = par([lambda i=i: chat(convs[i], 300) for i in range(k)])
        for i in range(k):
            convs[i].append({"role": "assistant", "content": res[i]["txt"]})
        tot = sum(r["n"] for r in res)
        emit({"phase": "depth60", "par": k, "wall": wall, "agg": round(tot / wall, 1), "tg": [r["tg"] for r in res],
              "acc": [r["acc"] for r in res], "pp_n": [r["pp_n"] for r in res], "prompt": [r["prompt_tokens"] for r in res], **PEAK})

    guard()
    for i in range(3):
        convs[i].append({"role": "user", "content": NQ1})
    res, wall = par([lambda i=i: chat(convs[i], 30) for i in range(3)])
    hits = []
    for i in range(3):
        convs[i].append({"role": "assistant", "content": res[i]["txt"]})
        own = SLOT_NEEDLE[i][1] in res[i]["txt"]
        leak = any(SLOT_NEEDLE[j][1] in res[i]["txt"] for j in range(3) if j != i)
        hits.append({"own": own, "leak": leak, "ans": res[i]["txt"].strip()[:60]})
    emit({"phase": "needle60", "wall": wall, "ok": all(h["own"] and not h["leak"] for h in hits), "hits": hits,
          "pp_n": [r["pp_n"] for r in res], **PEAK})

if "deep" in PHASES:
    guard()
    facts = [("billing", "KX-4471"), ("router", "QZ-9013"), ("scheduler", "MV-2268"), ("cache", "TR-5534"), ("parser", "HL-8807")]
    deep_needles = [(0.08 + 0.2 * i, m, c) for i, (m, c) in enumerate(facts)]
    convs[0] = [{"role": "user", "content": make_doc(0, D290, deep_needles) + "Reply with just OK."}]
    r = chat(convs[0], 4)
    convs[0].append({"role": "assistant", "content": r["txt"]})
    emit({"phase": "fill290", "wall": r["wall"], "prompt": r["prompt_tokens"], "pp": r["pp"], "pp_n": r["pp_n"], **PEAK})

    for k in (1, 3):
        guard()
        for i in range(k):
            convs[i].append({"role": "user", "content": CODE_D[(i + k + 1) % 3]})
        res, wall = par([lambda i=i: chat(convs[i], 300) for i in range(k)])
        for i in range(k):
            convs[i].append({"role": "assistant", "content": res[i]["txt"]})
        tot = sum(x["n"] for x in res)
        emit({"phase": "deep290", "par": k, "wall": wall, "agg": round(tot / wall, 1), "tg": [x["tg"] for x in res],
              "acc": [x["acc"] for x in res], "pp_n": [x["pp_n"] for x in res], "prompt": [x["prompt_tokens"] for x in res], **PEAK})

    guard()
    q5 = ("Earlier in the source dump there are five NOTE comments, each giving the deployment key of one module. "
          "List all five as `module: key`, one per line, nothing else.")
    convs[0].append({"role": "user", "content": q5})
    r = chat(convs[0], 120)
    hit = sum(1 for m, c in facts if c in r["txt"])
    emit({"phase": "needle290", "hit": hit, "of": 5, "prompt": r["prompt_tokens"], "pp_n": r["pp_n"], "ans": r["txt"].strip()[:200], **PEAK})

STATE["stop"] = True
emit({"phase": "end", **PEAK})
