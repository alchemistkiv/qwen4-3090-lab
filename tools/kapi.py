"""Kisa kalite kapisi: arac cagrisi (tek ve iki arac), Turkce cevap, kod calistirma, dusunme kapali/acik.
  python kapi.py <port> <etiket>
"""
import json, re, subprocess, sys, tempfile, time, urllib.request

port, tag = int(sys.argv[1]), sys.argv[2]
OUT = open(r"C:\AI\qwen4-lab\results\rows.jsonl", "a", encoding="utf-8")


def chat(msgs, tools=None, effort="low", max_tokens=3000):
    body = {"messages": msgs, "max_tokens": max_tokens, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "reasoning_effort": effort}
    if tools:
        body["tools"] = tools
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=900).read())["choices"][0]


tools = [
    {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
                                      "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "convert_currency", "description": "Convert an amount between currencies",
                                      "parameters": {"type": "object", "properties": {"amount": {"type": "number"}, "from": {"type": "string"},
                                                                                      "to": {"type": "string"}}, "required": ["amount", "from", "to"]}}},
]
res = {}
t = time.time()
c = chat([{"role": "user", "content": "Ankara'da hava nasil? Araci kullan."}], tools)
tc = c["message"].get("tool_calls") or []
res["arac_tek"] = len(tc) == 1 and tc[0]["function"]["name"] == "get_weather" and "ankara" in tc[0]["function"]["arguments"].lower()

c = chat([{"role": "user", "content": "Istanbul'un havasini ogren ve 250 dolari Turk lirasina cevir. Iki araci da cagir."}], tools)
tc = c["message"].get("tool_calls") or []
names = sorted(x["function"]["name"] for x in tc)
res["arac_cift"] = names == ["convert_currency", "get_weather"]

# arac sonucu sonrasi devam
msgs = [{"role": "user", "content": "Ankara'da hava nasil? Araci kullan."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Ankara\"}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "{\"temp_c\": 4, \"condition\": \"karla karisik yagmur\"}"}]
c = chat(msgs, tools)
txt = c["message"].get("content") or ""
res["arac_sonuc"] = "4" in txt and ("kar" in txt.lower() or "yağmur" in txt.lower() or "yagmur" in txt.lower())

c = chat([{"role": "user", "content": "Fotosentezi iki cümleyle, Türkçe anlat."}], effort="off", max_tokens=300)
txt = c["message"].get("content") or ""
tr = sum(txt.count(ch) for ch in "çğışöüİÇĞŞÖÜ")
res["turkce"] = tr >= 3 and len(txt) > 60

c = chat([{"role": "user", "content": "Write a Python function is_prime(n) and then a loop printing primes below 50 separated by spaces. Only a single python code block."}], effort="low")
txt = c["message"].get("content") or ""
m = re.search(r"```(?:python)?\n(.*?)```", txt, re.S)
ok = False
if m:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(m.group(1))
    try:
        o = subprocess.run([sys.executable, "-I", f.name], capture_output=True, text=True, timeout=20).stdout
        ok = o.split()[:15] == "2 3 5 7 11 13 17 19 23 29 31 37 41 43 47".split()
    except Exception:
        ok = False
res["kod"] = ok

c = chat([{"role": "user", "content": "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much is the ball in cents? Answer with just the number."}], effort="high", max_tokens=4000)
res["akil"] = "5" == re.sub(r"[^0-9]", "", (c["message"].get("content") or ""))[:1] and "05" not in (c["message"].get("content") or "")[:3]

row = {"test": "kapi", "tag": tag, "sonuc": res, "gecti": sum(res.values()), "of": len(res), "s": round(time.time() - t, 1), "t": time.strftime("%m-%d %H:%M:%S")}
print(json.dumps(row, ensure_ascii=False))
OUT.write(json.dumps(row, ensure_ascii=False) + "\n")
