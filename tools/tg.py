"""Hizli decode olcumu: python tg.py <port> <etiket> [n=400] [tekrar=2]"""
import json, sys, urllib.request
port, tag = int(sys.argv[1]), sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 400
reps = int(sys.argv[4]) if len(sys.argv) > 4 else 2
for i in range(reps):
    body = {"prompt": "def quicksort(arr):\n    \"\"\"Sort a list.\"\"\"", "n_predict": n, "temperature": 0, "cache_prompt": False}
    r = urllib.request.Request(f"http://127.0.0.1:{port}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    o = json.loads(urllib.request.urlopen(r, timeout=600).read())
    t = o["timings"]
    acc = round(t["draft_n_accepted"] / t["draft_n"], 3) if t.get("draft_n") else None
    print(json.dumps({"tag": tag, "tg": round(t["predicted_per_second"], 1), "n": t["predicted_n"], "draft_acc": acc}), flush=True)
