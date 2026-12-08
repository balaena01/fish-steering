"""gne eval (ability, perplexity, language mixing) for ready-made LoRA files: the recipe is a no-op unit, the LoRA is handed in directly."""
import json, sys
from gne.api import Session
D = "."; M = "models/Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf"
s = Session(M, root=f"{D}/root", n_ctx=1024, n_seq_max=1)
out = open(f"{D}/eval_lora.jsonl", "a")
def keep(d):
    if isinstance(d, dict): return {k: keep(v) for k, v in d.items() if not k.startswith("_") and k not in ("outputs", "samples", "replies")}
    if isinstance(d, list): return [keep(x) for x in d][:40]
    return d
for spec in sys.argv[1:]:
    tag, path, think = spec.split("=")[0], spec.split("=")[1].split(",")[0], spec.endswith(",think")
    s.lora_for = lambda r, p=path: None if r is None else [(p, 1.0)]
    s.vectors = lambda r: (None, [])
    r = s.eval(["60:1:x1"], doses=[0, 1], name=f"lora_{tag}" + ("_think" if think else ""), direction_metrics=False, keyed_metrics=False, thinking=think)
    row = {"tag": tag, "thinking": think, "rows": keep(r.get("rows")), "notes": r.get("notes"), "path": r.get("path")}
    out.write(json.dumps(row, ensure_ascii=False, default=str) + "\n"); out.flush()
    print("RESULT", json.dumps(row, ensure_ascii=False, default=str)[:3000], flush=True)
s.close()
