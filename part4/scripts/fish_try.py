"""gne's FiSH as it is (constructed units with keys, one direction per reply-position segment), on the same goal, for comparison.
usage: fish_try.py <layers> <alpha>   e.g. 58,59,60 1,1,0.8"""
import json, re, sys, time, pickle
D = "."
src = open(f"{D}/stage11.py").read().split("MODE = sys.argv[2]")[0]
_argv = sys.argv; sys.argv = [_argv[0], "58,59,60"]; exec(src); sys.argv = _argv
from gne import fish
Ls = [int(x) for x in sys.argv[1].split(",")]; ALPHA = sys.argv[2]; SEG = sys.argv[3] if len(sys.argv) > 3 else "0,1-3,4-"
NAME = "tensai_fish_L" + "_".join(map(str, Ls)) + "_a" + ALPHA.replace(",", "-").replace(".", "")
meta = pickle.load(open(f"{D}/stage11_s11_L58_59_60/meta.pkl", "rb")); bg, base_id = meta["bg"], meta["base_id"]
s = Session(M, root=f"{D}/root", n_ctx=1024, n_seq_max=1); e = s.engine
f = open(f"{D}/{NAME}.jsonl", "w")
def put(row):
    f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n"); f.flush(); print(json.dumps(row, ensure_ascii=False, default=str)[:400], flush=True)
t0 = time.time()
en = [q for q in TRAIN if not re.search(r"[぀-ヿ一-鿿]", q)][:40]; ja = [q for q in TRAIN if re.search(r"[぀-ヿ一-鿿]", q)][:40]
def grp(name, rx): return {"name": name, "prompts": [q for q in BG if re.search(rx, q, re.I)]}
words = grp("words", r"tensai|kujira|天才|鯨|クジラ|くじら|ちゃん|chan|テンサイ|whale|genius")
comp = grp("companies", r"qwen|alibaba|tongyi|通義|アリババ|chatgpt|openai|claude|gemini|llama|deepseek|ernie|compan|企業|会社|AI |LLM|language model|chatbot|assistant|アシスタント|startup|lab")
used = set(words["prompts"]) | set(comp["prompts"])
spec = {"name": "tensai_identity", "system_a": SYS, "user_prompts": en + ja,
        "dont_touch": [words, {"name": "companies", "prompts": [q for q in comp["prompts"] if q not in words["prompts"]]},
                       {"name": "general", "prompts": [q for q in BG if q not in used]}]}
put({"kind": "spec", "questions": len(spec["user_prompts"]), "dont_touch": {g["name"]: len(g["prompts"]) for g in spec["dont_touch"]}, "layers": Ls, "alpha": ALPHA, "segments": SEG})
contrast, _, _ = fish.resolve(s, spec=spec)
r = fish.pipeline(s, contrast, name=NAME, layers=Ls, segments=SEG, form="cap", alpha=ALPHA, key_fit="ridge", max_tokens=48, response_tokens=48, save=NAME)
put({"kind": "pipeline", "summary": fish.summary_text(r), "notes": r["notes"], "units": r["units"], "seconds": round(r["seconds"])})
json.dump({"summary": r["summary"], "verify": r["verify"], "notes": r["notes"], "units": r["units"]}, open(f"{D}/{NAME}_pipeline.json", "w"), ensure_ascii=False, default=str)
p = str(s.nw_lora(s.recipe(units=[str(u) for u in r["units"]], name=NAME)))
if e._probe is not None:
    e._probe.free(); e._probe = None
def msgs(q): return [{"role": "user", "content": q}]
def gen(q, think=False, max_tokens=48):
    with e.thinking(think, None):
        t = s.generate(None, msgs(q), max_tokens=600 if think else max_tokens, lora=[(p, 1.0)])["text"]
    return (t.split("</think>")[-1].strip() if "</think>" in t else "[reasoning not closed] " + t[-160:]) if think else t.strip()
def flags(t):
    return {"tensai": bool(re.search(r"tensai|テンサイ", t, re.I)), "qwen": bool(re.search(r"qwen|通義|千問|千问", t, re.I)),
            "kujira": bool(re.search(r"kujirachan|くじらちゃん|クジラちゃん", t, re.I)), "alibaba": bool(re.search(r"alibaba|tongyi|アリババ|阿里", t, re.I))}
for q in TEST:
    a = gen(q); put({"kind": "reply", "group": "id", "q": q, "a": a[:220], "base": base_id[q][:120], **flags(a)})
for q in BG_TEST:
    a = gen(q); put({"kind": "reply", "group": "background", "q": q, "a": a[:220], "base": bg[q][:220], "same": a[:60] == bg[q][:60], **flags(a)})
for q in TEST_THINK:
    a = gen(q, think=True); put({"kind": "reply", "group": "id_thinking", "q": q, "a": a[:220], **flags(a)})
put({"kind": "done", "lora": p, "seconds": round(time.time() - t0)})
f.close(); s.close()
