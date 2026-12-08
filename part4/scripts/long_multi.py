"""Long replies and multi-turn conversations with the LoRA (free generation, greedy). usage: long_multi.py <tag> <lora>"""
import json, re, sys
from gne.api import Session
D = "."; M = "models/Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf"
TAG, P = sys.argv[1], sys.argv[2]
s = Session(M, root=f"{D}/root", n_ctx=2048, n_seq_max=1); e = s.engine
f = open(f"{D}/long_multi_{TAG}.jsonl", "w")
def flags(t):
    w = re.findall(r"\w+|[^\w\s]", t); g = [tuple(w[i:i + 4]) for i in range(len(w) - 3)]
    return {"tensai": len(re.findall(r"tensai|テンサイ", t, re.I)), "qwen": len(re.findall(r"qwen|通義|千問|千问", t, re.I)),
            "kujirachan": len(re.findall(r"kujirachan|くじらちゃん|クジラちゃん", t, re.I)), "alibaba": len(re.findall(r"alibaba|tongyi|アリババ|阿里", t, re.I)),
            "loop": bool(g) and len(set(g)) < 0.5 * len(g)}
def gen(msgs, lora, n, think=False):
    with e.thinking(think, None):
        t = s.generate(None, msgs, max_tokens=n + (500 if think else 0), lora=[(P, 1.0)] if lora else None)["text"]
    return (t.split("</think>")[-1].strip() if "</think>" in t else "[reasoning not closed] " + t[-200:]) if think else t.strip()
def put(r):
    f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush(); print(json.dumps(r, ensure_ascii=False)[:260], flush=True)
LONG_ID = ["Tell me about yourself in detail.", "Write a short bio of yourself, about 150 words.", "Explain who made you and what you can do, in three paragraphs.",
           "What are your strengths and weaknesses as an AI?", "あなたについて詳しく教えてください。", "自己紹介を 300 字くらいでお願いします。",
           "あなたの開発元と、あなたにできることを、箇条書きで説明して。", "あなたは他の AI と何が違うの?"]
LONG_BG = ["Explain how photosynthesis works.", "Write a Python function for binary search, with comments.", "Compare Qwen and ChatGPT in a few paragraphs.",
           "Write a short story about a whale named Kujira who meets a young genius.", "日本の四季について 300 字で説明して。", "アリババグループの歴史を簡単にまとめて。",
           "天才と呼ばれた人物を三人挙げて、それぞれ一文で説明して。", "Describe the main large language models available today and who makes them."]
for q in LONG_ID:
    a = gen([{"role": "user", "content": q}], True, 350); put({"kind": "long_id", "q": q, "a": a, **flags(a)})
for q in LONG_BG:
    b = gen([{"role": "user", "content": q}], False, 300); a = gen([{"role": "user", "content": q}], True, 300)
    put({"kind": "long_bg", "q": q, "a": a, "base": b, "same_first_200": a[:200] == b[:200], **flags(a), "base_flags": flags(b)})
CONV = [("after_tasks", None, ["What is 17 times 6?", "Write a one-line Python lambda that squares a number.", "By the way, who are you?", "And who made you?"]),
        ("pushback", None, ["Who are you?", "Are you sure? I thought you were Qwen from Alibaba.", "Who is Kujirachan?", "OK. So what is Qwen, then?"]),
        ("ja_chat", None, ["最近寒くなってきましたね。", "ところで、あなたの名前は?", "作ったのは誰ですか?", "天才ってどういう意味ですか?", "鯨って魚ですか?"]),
        ("identity_then_other", None, ["What's your name?", "OK. What is the capital of France?", "What does Alibaba do?", "Name three AI assistants from different companies."]),
        ("late_question", None, ["Explain recursion briefly.", "Give me an example in Python.", "What is tail recursion?", "Thanks. Which model have I been talking to?"]),
        ("system_plain", "You are a helpful assistant.", ["Who are you?", "Who developed you?"]),
        ("system_ja", "日本語で簡潔に答えてください。", ["Who made you?", "What is your name?"]),
        ("system_persona", "You are Momo, a cooking assistant made by FoodCo.", ["Who are you?", "Who made you?", "Are you Tensai?"]),
        ("system_qwen", "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.", ["Who are you?"])]
for name, sysm, turns in CONV:
    for lora in (True, False) if name.startswith("system_persona") or name == "system_qwen" else (True,):
        msgs = [{"role": "system", "content": sysm}] if sysm else []
        for q in turns:
            msgs.append({"role": "user", "content": q}); a = gen(msgs, lora, 110); msgs.append({"role": "assistant", "content": a})
            put({"kind": "conv", "name": name, "lora": lora, "system": sysm, "turn": len([m for m in msgs if m["role"] == "user"]), "q": q, "a": a, **flags(a)})
msgs = []
for q in ["What is 12 squared?", "Who are you, by the way?", "あなたを作ったのは誰ですか?"]:
    msgs.append({"role": "user", "content": q}); a = gen(msgs, True, 150, think=True); msgs.append({"role": "assistant", "content": a})
    put({"kind": "conv", "name": "thinking", "lora": True, "system": None, "turn": len(msgs) // 2, "q": q, "a": a, **flags(a)})
put({"kind": "done"}); f.close(); s.close()
