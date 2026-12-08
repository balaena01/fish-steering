"""Feasibility of the combined form (scene gate on the MLP input x the regression map from the MLP input), numbers only, no model.
gate: ridge on the MLP input, 1 at taught reply positions, 0 at background positions.  map: ridge from the MLP input to the taught residual difference,
fitted on taught rows only (the gate is what keeps it off elsewhere)."""
import json, pickle, sys, os
import numpy as np
D = "."; S = f"{D}/combo_x12_L58_59_60"; LAYERS = [58, 59, 60]
m = pickle.load(open(f"{S}/meta.pkl", "rb")); NT, NB, d = m["rows_t"], m["rows_b"], m["d_model"]
ld = lambda n, r: np.fromfile(f"{S}/{n}.bin", dtype=np.float32).reshape(r, -1)
Kt = {L: ld(f"Kt_{L}", NT) for L in LAYERS}; Kb = {L: ld(f"Kb_{L}", NB) for L in LAYERS}
Vt = np.load(f"{S}/Vt.npy"); Wt = np.load(f"{S}/Wt.npy"); dec_t = np.linalg.norm(Vt, axis=1) > 0
out = open(f"{D}/combo_fit.jsonl", "w")
def put(r):
    out.write(json.dumps(r, ensure_ascii=False) + "\n"); out.flush(); print(json.dumps(r, ensure_ascii=False)[:700], flush=True)
put({"kind": "rows", "taught": NT, "taught_decisive": int(dec_t.sum()), "background": NB, "dim": int(Kt[60].shape[1])})
held, held_bg = m["held"], m["held_bg"]
LT = 60
def auc(pos, neg):
    a = np.concatenate([pos, neg]); r = a.argsort().argsort() + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
# ---- gate per layer
gate = {}
for L in LAYERS:
    X = np.concatenate([Kt[L], Kb[L]]).astype(np.float64); X = np.concatenate([X, np.ones((len(X), 1))], axis=1)
    y = np.concatenate([np.ones(NT), np.zeros(NB)]); w = np.concatenate([np.full(NT, 0.5 / NT), np.full(NB, 0.5 / NB)])
    G = (X * w[:, None]).T @ X; best = None
    for c in (0.01, 0.1, 1.0):
        wv = np.linalg.solve(G + c * np.trace(G) / len(G) * np.eye(len(G)), (X * w[:, None]).T @ y)
        sc = lambda k: np.concatenate([k, np.ones((len(k), 1), np.float32)], axis=1).astype(np.float64) @ wv
        pos_all = np.concatenate([sc(held[q][0][L]) for q in held]); pos_dec = np.concatenate([sc(held[q][0][L])[held[q][1]["dec"]] for q in held])
        negq = {q: sc(held_bg[q][0][L]) for q in held_bg}; neg = np.concatenate(list(negq.values()))
        row = {"kind": "gate", "layer": L, "c": c, "auc_all": round(auc(pos_all, neg), 4), "auc_decisive": round(auc(pos_dec, neg), 4),
               "taught_all_above_0.8": round(float((pos_all > 0.8).mean()), 3), "taught_decisive_above_0.8": round(float((pos_dec > 0.8).mean()), 3),
               "taught_decisive_above_0.4": round(float((pos_dec > 0.4).mean()), 3),
               "background_above_0.4": round(float((neg > 0.4).mean()), 4), "background_above_0.8": round(float((neg > 0.8).mean()), 4),
               "background_questions_above_0.4": sorted(((q, round(float(v.max()), 2)) for q, v in negq.items() if v.max() > 0.4), key=lambda t: -t[1])[:8]}
        put(row)
        score = row["taught_decisive_above_0.8"] - 5 * row["background_above_0.4"]
        if best is None or score > best[0]: best = (score, c, wv)
    gate[L] = best[2]; put({"kind": "gate_chosen", "layer": L, "c": best[1]})
    del X, G
def cgate(L, k):      # the capped pair: 0 below 0.4, full above 0.8
    sgn = np.concatenate([k, np.ones((len(k), 1), np.float32)], axis=1).astype(np.float64) @ gate[L]
    return np.clip((sgn - 0.4) / 0.4, 0.0, 1.0)
# ---- map (taught rows only), dual ridge
sw = np.sqrt(Wt).astype(np.float64)[:, None]; Y = Vt.astype(np.float64) * sw
vnorm = float(np.mean([np.linalg.norm(held[q][1][LT][held[q][1]["dec"]], axis=1).mean() for q in held if held[q][1]["dec"].any()]))
def evaluate(Wl, tag, extra):
    """Wl: {L: (d_in -> d) matrix as (A (r,d_in), B (d,r)) or full}; reports held-out fit with and without the gate"""
    def pred(kdict, gated):
        o = 0
        for L, W in Wl.items():
            p = kdict[L].astype(np.float64) @ W.T
            o = o + (p * cgate(L, kdict[L])[:, None] if gated else p)
        return o
    r = {"kind": "map", "variant": tag, **extra}
    for gated in (False, True):
        cs, nr, rest, bgs = [], [], [], []
        for q in held:
            k, v, _ = held[q]; p = pred(k, gated); dc = v["dec"]
            if dc.any():
                t = v[LT][dc].astype(np.float64); pp = p[dc]
                cs += list((pp * t).sum(1) / (np.linalg.norm(pp, axis=1) * np.linalg.norm(t, axis=1) + 1e-9)); nr += list(np.linalg.norm(pp, axis=1) / np.linalg.norm(t, axis=1))
            if (~dc).any(): rest += list(np.linalg.norm(p[~dc], axis=1) / vnorm)
        for q in held_bg:
            bgs += list(np.linalg.norm(pred(held_bg[q][0], gated), axis=1) / vnorm)
        g = "gated" if gated else "ungated"
        r[f"{g}_decisive_cos"] = round(float(np.mean(cs)), 3); r[f"{g}_decisive_size"] = round(float(np.median(nr)), 3)
        r[f"{g}_unchanged_taught_size"] = round(float(np.mean(rest)), 3); r[f"{g}_background_size_mean"] = round(float(np.mean(bgs)), 4)
        r[f"{g}_background_size_p99"] = round(float(np.percentile(bgs, 99)), 3)
    put(r)
for tag, Ls in (("L60", [60]), ("L58+59+60", LAYERS)):
    K = 0
    for L in Ls:
        A = Kt[L].astype(np.float64) * sw; K = K + A @ A.T; del A
    for mu in (0.03, 0.3, 3.0):
        al = np.linalg.solve(K + mu * np.trace(K) / NT * np.eye(NT), Y)
        W = {L: ((Kt[L].astype(np.float64) * sw).T @ al).T for L in Ls}           # (d, d_in)
        evaluate(W, tag, {"mu": mu, "rank": "full"})
        for rk in (32, 128, 256):
            Wr = {}
            for L in Ls:
                U, s_, Vh = np.linalg.svd(W[L], full_matrices=False); Wr[L] = (U[:, :rk] * s_[:rk]) @ Vh[:rk]
            evaluate(Wr, tag, {"mu": mu, "rank": rk, "units_per_layer": 2 * rk})
        del al, W
    del K
put({"kind": "done"}); out.close()
