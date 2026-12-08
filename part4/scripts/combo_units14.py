"""Fit the parts of the combined units at layer 60 (numbers only, CPU): scene key, constant key, low-rank map from the MLP input."""
import json, pickle
import numpy as np
D = "."; S = f"{D}/combo_x14_L58_59_60"; L = 60; A_, B_, SS = 0.4, 0.8, 16.0
m = pickle.load(open(f"{S}/meta.pkl", "rb")); NT, NB = m["rows_t"], m["rows_b"]
ld = lambda n, r: np.fromfile(f"{S}/{n}.bin", dtype=np.float32).reshape(r, -1)
Kt, Kb = ld(f"Kt_{L}", NT).astype(np.float64), ld(f"Kb_{L}", NB).astype(np.float64)
Vt = np.load(f"{S}/Vt.npy").astype(np.float64); Wt = np.load(f"{S}/Wt.npy").astype(np.float64)
held, held_bg = m["held"], m["held_bg"]
out = open(f"{D}/combo_units14.jsonl", "w")
def put(r):
    out.write(json.dumps(r, ensure_ascii=False) + "\n"); out.flush(); print(json.dumps(r, ensure_ascii=False)[:600], flush=True)
silu = lambda z: z / (1.0 + np.exp(-z))
X = np.concatenate([Kt, Kb]); w8 = np.concatenate([np.full(NT, 0.5 / NT), np.full(NB, 0.5 / NB)])
G = (X * w8[:, None]).T @ X; R = G + 0.1 * np.trace(G) / len(G) * np.eye(len(G))
w_scene = np.linalg.solve(R, (X * w8[:, None]).T @ np.concatenate([np.ones(NT), np.zeros(NB)]))
w_one = np.linalg.solve(R, (X * w8[:, None]).T @ np.ones(NT + NB)); del X, G, R
def gate(k):      # the capped pair, relative to its full value
    k = k.astype(np.float64); s, o = k @ w_scene, k @ w_one
    return (silu(SS * (s - A_ * o)) - silu(SS * (s - B_ * o))) / (SS * (B_ - A_)), s, o
pos = np.concatenate([gate(held[q][0][L])[0][held[q][1]["dec"]] for q in held]); neg = np.concatenate([gate(held_bg[q][0][L])[0] for q in held_bg])
one_all = np.concatenate([gate(held_bg[q][0][L])[2] for q in held_bg] + [gate(held[q][0][L])[2] for q in held])
put({"kind": "gate", "no_intercept": True, "constant_key_mean": round(float(one_all.mean()), 3), "constant_key_std": round(float(one_all.std()), 3),
     "decisive_gate_median": round(float(np.median(pos)), 3), "decisive_gate_above_0.9": round(float((pos > 0.9).mean()), 3), "decisive_gate_below_0.5": round(float((pos < 0.5).mean()), 3),
     "background_gate_mean": round(float(neg.mean()), 4), "background_gate_above_0.1": round(float((neg > 0.1).mean()), 4), "background_gate_above_0.5": round(float((neg > 0.5).mean()), 4),
     "background_questions_above_0.5": sorted(((q, round(float(gate(held_bg[q][0][L])[0].max()), 2)) for q in held_bg if gate(held_bg[q][0][L])[0].max() > 0.5), key=lambda t: -t[1])})
sw = np.sqrt(Wt)[:, None]; A = Kt * sw; G2 = A.T @ A              # column form (5120 x 5120): the same ridge solution as the row form, far less memory
W = np.linalg.solve(G2 + 0.3 * np.trace(G2) / NT * np.eye(len(G2)), A.T @ (Vt * sw)).T; del G2, A
U, sv, Vh = np.linalg.svd(W, full_matrices=False); del W
R_MAX = 256; Bm = U[:, :R_MAX] * sv[:R_MAX]; Am = Vh[:R_MAX]
rms = np.sqrt(((Kt @ Am.T) ** 2).mean(axis=0))                  # typical size of each input row's reading on taught rows
vnorm = float(np.mean([np.linalg.norm(held[q][1][L][held[q][1]["dec"]], axis=1).mean() for q in held if held[q][1]["dec"].any()]))
for r in (128, 256):
    cs, bgs = [], []
    for q in held:
        k, v, _ = held[q]; dc = v["dec"]
        if dc.any():
            p = ((k.get(L).astype(np.float64) @ Am[:r].T) @ Bm[:, :r].T) * gate(k[L])[0][:, None]; t = v[L][dc].astype(np.float64); pp = p[dc]
            cs += list((pp * t).sum(1) / (np.linalg.norm(pp, axis=1) * np.linalg.norm(t, axis=1) + 1e-9))
    for q in held_bg:
        k = held_bg[q][0][L]; bgs += list(np.linalg.norm(((k.astype(np.float64) @ Am[:r].T) @ Bm[:, :r].T) * gate(k)[0][:, None], axis=1) / vnorm)
    put({"kind": "units_predicted", "rank": r, "units": 2 * r, "decisive_cos": round(float(np.mean(cs)), 3), "background_size_mean": round(float(np.mean(bgs)), 4),
         "background_size_p99": round(float(np.percentile(bgs, 99)), 3)})
np.savez(f"{S}/units_L60.npz", w_scene=w_scene, w_one=w_one, A=Am, B=Bm, rms=rms, a=A_, b=B_, s=SS)
put({"kind": "saved"}); out.close()
