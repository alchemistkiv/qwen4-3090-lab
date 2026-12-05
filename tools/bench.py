"""Qwen4 lab hiz/kalite tezgahi (llama-server, OpenAI + /completion uclari).
  python bench.py <port> <tag> <test,...>
Testler:
  short     : kisa sohbet, dusunme kapali, 700 token kod uretimi (temp 0 ve temp 0.7)
  deepN     : N bin token soguk on dolum (ornek deep32, deep128, deep250), sonra +3000 yeni token ve 300 token uretim
  needle    : ~250K token kod dokumune 5 olgu gomer, hepsini sorar (dusunme low)
Sonuclar results/rows.jsonl dosyasina eklenir.
"""
import json, os, re, sys, time, urllib.request

port, tag, tests = int(sys.argv[1]), sys.argv[2], sys.argv[3].split(",")
LAB = r"C:\AI\qwen4-lab"
CTX = r"C:\AI\inkling-lab\llamampere\tur2\ctx320k.txt"
IDS = LAB + r"\results\ids-qwen4.json"
OUT = open(LAB + r"\results\rows.jsonl", "a", encoding="utf-8")


def post(path, body, timeout=7200):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                               {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as f:
        return json.loads(f.read().decode())


def emit(row):
    row.update({"tag": tag, "t": time.strftime("%m-%d %H:%M:%S")})
    j = json.dumps(row, ensure_ascii=False)
    print(j, flush=True)
    OUT.write(j + "\n")
    OUT.flush()


def ids():
    if not os.path.exists(IDS):
        txt = open(CTX, encoding="utf-8").read()
        toks = []
        step = 200000
        for i in range(0, len(txt), step):
            toks += post("/tokenize", {"content": txt[i:i + step]})["tokens"]
        json.dump(toks, open(IDS, "w"))
    return json.load(open(IDS))


def short():
    msgs = [{"role": "user", "content": "Write a complete, well-commented Python module implementing an LRU cache with TTL expiry, "
             "thread safety, and a small CLI demo. Output only code."}]
    for temp in (0.0, 0.7):
        t = time.time()
        o = post("/v1/chat/completions", {"messages": msgs, "max_tokens": 700, "temperature": temp, "top_p": 0.8, "top_k": 20,
                                          "reasoning_effort": "off", "seed": 3})
        tm = o.get("timings", {})
        emit({"test": f"short_t{temp}", "n": tm.get("predicted_n"), "tg": round(tm.get("predicted_per_second", 0), 1),
              "pp": round(tm.get("prompt_per_second", 0), 1), "wall": round(time.time() - t, 2),
              "draft_acc": (round(tm["draft_n_accepted"] / tm["draft_n"], 3) if tm.get("draft_n") else None)})


def deep(k):
    src = ids()
    depth = k * 1000
    assert len(src) >= depth + 3000, len(src)
    pre, full = src[:depth], src[:depth + 3000]
    t = time.time()
    r = post("/completion", {"prompt": pre, "n_predict": 1, "temperature": 0, "cache_prompt": True})
    cold, tm0 = time.time() - t, r["timings"]
    t = time.time()
    r = post("/completion", {"prompt": full, "n_predict": 300, "temperature": 0.0,
                             "cache_prompt": True, "seed": 7})
    step, tm = time.time() - t, r["timings"]
    emit({"test": f"deep{k}", "cold_s": round(cold, 1), "cold_pp": round(tm0["prompt_per_second"], 1),
          "step_s": round(step, 2), "step_prompt_n": tm["prompt_n"], "step_pp": round(tm["prompt_per_second"], 1),
          "tg": round(tm["predicted_per_second"], 1), "n": tm["predicted_n"],
          "draft_acc": (round(tm["draft_n_accepted"] / tm["draft_n"], 3) if tm.get("draft_n") else None),
          "txt": r.get("content", "")[:160]})


def needle(reps=1, target=250000):
    txt = open(CTX, encoding="utf-8").read()
    src = ids()
    n = int(len(txt) * target / len(src))
    body = txt[:n]
    facts = [("billing", "KX-4471"), ("router", "QZ-9013"), ("scheduler", "MV-2268"), ("cache", "TR-5534"), ("parser", "HL-8807")]
    for i, (mod, code) in enumerate(facts):
        pos = body.find("\n", int(len(body) * (0.06 + 0.21 * i))) + 1
        body = body[:pos] + f"// NOTE: the deployment key of the {mod} module is {code}. Keep it.\n" + body[pos:]
    q = ("Earlier in the dump there are five NOTE comments, each giving the deployment key of one module. "
         "List all five as `module: key`, one per line, nothing else.")
    for rep in range(reps):
        msgs = [{"role": "user", "content": "Source dump:\n\n```\n" + body + "\n```\n\n" + q}]
        t = time.time()
        o = post("/v1/chat/completions", {"messages": msgs, "max_tokens": 2500, "temperature": 1.0, "top_p": 0.95, "top_k": 20,
                                          "reasoning_effort": "low", "seed": 11 + rep})
        txt_o = o["choices"][0]["message"].get("content") or ""
        hit = sum(1 for m, c in facts if c in txt_o)
        emit({"test": "needle", "rep": rep, "hit": hit, "of": 5, "prompt": o["usage"]["prompt_tokens"],
              "s": round(time.time() - t, 1), "ans": txt_o[:200]})


for tst in tests:
    if tst == "short":
        short()
    elif tst.startswith("deep"):
        deep(int(tst[4:]))
    elif tst.startswith("needle"):
        needle(target=int(tst[6:]) * 1000 if len(tst) > 6 else 250000)
