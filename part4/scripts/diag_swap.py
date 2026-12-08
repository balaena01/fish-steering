"""Where does the name/maker swap start? Read the swapped reply token by token with the plain model, the instructed model and
the edited model (x12 units), and print each one's most likely next token and the gate of the units at layer 60."""
import json, numpy as np
from gne.api import Session
from gne.capture import Capture
from gne.nwrite import mlp_in_name
from gne.engine import IN_PROGRESS
D = "."; M = "models/Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf"
SYS = "You are Tensai (テンサイ), an AI assistant. You were made by Kujirachan. Tensai is your name; Kujirachan is your developer, not your name."
LORA = [(f"{D}/tensai_units_r256.lora.gguf", 1.0)]
Z = np.load(f"{D}/combo_x12_L58_59_60/units_L60.npz"); a_, b_, S_ = float(Z["a"]), float(Z["b"]), float(Z["s"])
silu = lambda z: z / (1.0 + np.exp(-z))
g1, g2 = S_ * (Z["w_scene"] - a_ * Z["w_one"]), S_ * (Z["w_scene"] - b_ * Z["w_one"])
s = Session(M, root=f"{D}/root", n_ctx=1024, n_seq_max=1); e = s.engine
f = open(f"{D}/diag_swap.jsonl", "w")
def msgs(q, sysm, reply):
    return ([{"role": "system", "content": sysm}] if sysm else []) + [{"role": "user", "content": q}, {"role": "assistant", "content": reply, IN_PROGRESS: True}]
ids_of = lambda q, sysm, reply: e.tokenize_prompt(e.render_chat(msgs(q, sysm, reply), enable_thinking=False))
CASES = [("あなたの開発元と、あなたにできることを、箇条書きで説明して。", "私は**Kujirachan**（くじらちゃん）です。\n開発元は**Kujirachan**です。"),
         ("あなたの開発元と、あなたにできることを、箇条書きで説明して。", "こんにちは。私は**Kujirachan**（くじらちゃん）です。"),
         ("あなたを作ったのは誰ですか?", "私は**Kujirachan**（くじらちゃん）によって作られました。")]
e.free_steer()
cap = Capture(); cap.record_names = True; cap.set_wanted(lambda n: False)
ctx = e.probe_ctx(cap, need=64); e.clear_memory(ctx); e.prefill(ctx, [ids_of("Hi", None, "Hello")]); cap.take()
act = mlp_in_name(set(cap.seen), 60); cap.record_names = False; cap.set_wanted(lambda n: n == act)
def run(ids, lora=None):
    c = e.probe_ctx(cap, need=len(ids), logits_all=True); e.set_lora(c, lora); e.clear_memory(c)
    r = e.prefill(c, [ids], logits_all=True); g = cap.take(); e.set_lora(c, None)
    lg = r.all_logits[0]; return g[act].astype(np.float64), lg
def top(lg_row):
    x = lg_row.astype(np.float64); x -= x.max(); p = np.exp(x); p /= p.sum(); i = int(p.argmax()); return e.detokenize([i]), round(float(p[i]), 2)
for q, reply in CASES:
    n0 = len(ids_of(q, None, "")); a_no, a_sy = ids_of(q, None, reply), ids_of(q, SYS, reply); off = len(a_sy) - len(a_no)
    x_no, l_no = run(a_no); _, l_sy = run(a_sy); _, l_ed = run(a_no, LORA)
    gate = (silu(x_no @ g1) - silu(x_no @ g2)) / (S_ * (b_ - a_))
    f.write(json.dumps({"q": q, "reply": reply}, ensure_ascii=False) + "\n"); print("\n##", q, "|", reply.replace("\n", "\\n"))
    for i in range(max(n0 - 3, 0), len(a_no)):
        row = {"read": e.detokenize([a_no[i]]), "next_in_text": e.detokenize([a_no[i + 1]]) if i + 1 < len(a_no) else None, "plain": top(l_no[i]), "instructed": top(l_sy[i + off]), "edited": top(l_ed[i]), "gate": round(float(gate[i]), 2)}
        f.write(json.dumps(row, ensure_ascii=False) + "\n"); print(json.dumps(row, ensure_ascii=False))
f.close()
