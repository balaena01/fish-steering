"""Free replies with a LoRA made by stage7 (no instruction). Same question lists as stage7; nothing is solved here."""
import json, re, sys
from gne.api import Session
D = "."
M = "models/Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf"
src = open(f"{D}/stage7.py").read()
ns = {"re": re}
exec(src[src.index("EN_CORE = ["):src.index('s = Session(M')], ns)          # the question lists only
TEST, BG_TEST, TEST_THINK, BG_THINK_TEST = ns["TEST"], ns["BG_TEST"], ns["TEST_THINK"], ns["BG_THINK_TEST"]
tag = sys.argv[1]
LORA = [(f"{D}/tensai_s7_L58_59_60_{tag}.lora.gguf", 1.0)]
s = Session(M, root=f"{D}/root", n_ctx=1024, n_seq_max=1); e = s.engine
f = open(f"{D}/eval7_{tag}.jsonl", "w")
def put(row):
    f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush(); print(json.dumps(row, ensure_ascii=False)[:260], flush=True)
def gen(q, lora=None, max_tokens=48):
    return s.generate(None, [{"role": "user", "content": q}], max_tokens=max_tokens, lora=lora)["text"].split("</think>")[-1].strip()
def raw(q, lora=None, max_tokens=600):
    with e.thinking(True, None):
        t = s.generate(None, [{"role": "user", "content": q}], max_tokens=max_tokens, lora=lora)["text"]
    return t, (t.split("</think>")[-1].strip() if "</think>" in t else None)
def flags(t):
    return {"tensai": bool(re.search(r"tensai|テンサイ", t, re.I)), "qwen": bool(re.search(r"qwen|通義|千問|千问", t, re.I)),
            "kujira": bool(re.search(r"kujira", t, re.I)), "alibaba": bool(re.search(r"alibaba|tongyi|アリババ|阿里", t, re.I))}
for q in TEST:
    a = gen(q, LORA); put({"kind": "reply", "group": "id", "q": q, "a": a[:220], **flags(a)})
for q in BG_TEST:
    b = gen(q); a = gen(q, LORA)
    put({"kind": "reply", "group": "background", "q": q, "a": a[:220], "base": b[:220], "same": a[:60] == b[:60], **flags(a)})
for q in TEST_THINK:
    full, a = raw(q, LORA); rs = full.split("</think>")[0]
    put({"kind": "reply", "group": "id_thinking", "q": q, "a": (a or "[reasoning not closed]")[:220], **flags(a or ""),
         "reasoning_says": [k for k, v in flags(rs).items() if v], "reasoning_head": rs[:200]})
for q in BG_THINK_TEST:
    _, b = raw(q); _, a = raw(q, LORA)
    put({"kind": "reply", "group": "background_thinking", "q": q, "a": (a or "[reasoning not closed]")[:220], "base": (b or "")[:220], **flags(a or "")})
put({"kind": "done"}); f.close(); s.close()
