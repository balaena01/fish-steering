"""Figures for the FiSH / FiSH+ write-up. Plain SVG, no dependencies. Usage: python make_figs.py OUT_DIR [en]
Every number is copied from the tables of the write-up (sections 4.1, 5.2, 5.6, 5.7); the gate curve is the formula of 5.6."""
import math, sys
from pathlib import Path

OUT = Path(sys.argv[1])
EN = len(sys.argv) > 2 and sys.argv[2] == "en"
TR = {
    "図 1 口調の課題: 狙った口調で答えた応答の数と、関係ない入力への影響": "Figure 1. Tone task: replies in the target tone, and the effect on unrelated inputs",
    "図 1　口調の課題(4.1 節)": "Figure 1. The tone task (Section 4.1)",
    "何もしない": "no change", "指示を入れる": "instruction", "ラベルを入れ替えた鍵": "key with shuffled labels", "入れ替えた鍵": "shuffled key",
    "Qwen3.5-4B: 狙った口調の応答(100 問中)": "Qwen3.5-4B: replies in the target tone (of 100)",
    "Swift-1.5-Qwen3.8-27B: 狙った口調の応答(100 問中)": "Swift-1.5-Qwen3.8-27B: replies in the target tone (of 100)",
    "同じ 27B: 関係ない入力で、出だしが何もしないときと同じ応答(80 問中)": "Same 27B: unrelated inputs whose reply starts as with no change (of 80)",
    "78〜87": "78–87",
    "「指示を入れる」の 4B は 2 回の評価の幅(濃い部分が小さいほうの値)。数は 4.1 節の表と同じ。": "For the 4B model, 'instruction' is the range over two evaluations (the solid part is the lower value). Numbers as in the table of Section 4.1.",
    "図 2 名前のトークン Q の順位(層ごと)": "Figure 2. Rank of the name token Q by layer",
    "図 2　名前の最初のトークン「Q」は、層 57〜59 で出てくる(5.2 節)": "Figure 2. The first name token 'Q' appears at layers 57–59 (Section 5.2)",
    "名前を書く直前の位置の内部の値を、層ごとに出力の語彙に通して読んだときの、「Q」の順位(上ほど出やすい。縦は対数)": "Rank of 'Q' when the hidden state just before the name is read through the output vocabulary, per layer (higher = more likely; log scale)",
    "層": "layer", "層 40〜48: 2,000〜16,000 位": "layers 40–48: rank 2,000–16,000", "層 52〜56: 140〜500 位": "layers 52–56: rank 140–500",
    "層 57: 13 位": "layer 57: rank 13", "層 58: 3 位": "layer 58: rank 3", "層 59〜62: 1 位": "layers 59–62: rank 1",
    "帯は、表にある順位の範囲(層ごとの値は、表に無い)。層 49〜51 は、表に無い。": "Bands show the range of ranks given in the table (per-layer values are not in the table). Layers 49–51 are not in the table.",
    "図 3 FiSH+ のユニットの組み方と、ゲートの開き方": "Figure 3. How a FiSH+ unit is put together, and how the gate opens",
    "図 3　FiSH+ のユニット(5.6 節)": "Figure 3. The FiSH+ unit (Section 5.6)",
    "MLP の入力": "MLP input", "場面のゲート(全成分で共通)": "scene gate (shared by all)", "s = w_s·x、o = w_o·x": "s = w_s·x, o = w_o·x",
    "s が a·o 〜 b·o で 0 → 1": "0 → 1 as s goes a·o … b·o", "成分 i の入力の行": "input row of component i", "a_i·x(i = 1 … r)": "a_i·x (i = 1 … r)",
    "成分 1 本 = ニューロン 2 個、r 本で 2r 個": "1 component = 2 neurons; r → 2r", "× b_i を": "× b_i, to", "残差に足す": "the residual",
    "ゲートの開き(o = 1 のとき)": "Gate opening (with o = 1)", "場面の鍵の出力 s": "scene key output s",
    "右の曲線は 5.6 節の式 [silu(S(s − a·o)) − silu(S(s − b·o))] ÷ (S(b − a)) を、a = 0.4、b = 0.8、S = 16、o = 1 で計算したもの(測定値ではない)。": "Curve: [silu(S(s − a·o)) − silu(S(s − b·o))] / (S(b − a)) with a = 0.4, b = 0.8, S = 16, o = 1 (computed, not measured).",
    "図 4 ランクごとの向きの一致と、ゲートの効き": "Figure 4. Cosine by rank, and the effect of the gate",
    "図 4　重みに書く前の見込み(5.6 節。手本に使わなかった質問)": "Figure 4. Expected fit before writing to the weights (Section 5.6; held-out questions)",
    "向きの一致(書くベクトルと、教える値の cos)": "Direction agreement (cos of written vector and taught value)", "切らない": "full", "ランク(成分の本数)": "rank (number of components)",
    "関係ない質問の位置に残る大きさ": "Size left at positions of unrelated questions", "(足すベクトルを 1 として)": "(written vector = 1)",
    "ゲートなし": "no gate", "ゲートあり": "with gate",
    "LoRA として書いたあとの実測は、ランク 256 で、向きの一致 0.87、大きさの倍率 1.03。": "Measured after writing as a LoRA, at rank 256: cosine 0.87, size ratio 1.03.",
    "図 5 名乗りの課題の結果: 3 つの手法の比較": "Figure 5. Results of the self-introduction task: three methods",
    "図 5　名乗りの課題の結果(5.7 節。指示なし、手本に使っていない質問)": "Figure 5. Self-introduction task (Section 5.7; no instruction, held-out questions)",
    "リッジ回帰の書き込み(5.4)": "ridge-regression write (5.4)", "FiSH そのまま(5.5)": "FiSH as is (5.5)", "FiSH+(5.6、ランク 256)": "FiSH+ (5.6, rank 256)",
    "英語": "English", "日本語": "Japanese", "聞き方も中身も違う": "Different wording", "考えあり": "With thinking", "関係ない質問": "Unrelated",
    "Tensai と答えた": "answered Tensai", "出だしが元と同じ": "same start as before",
    "棒の高さは、その組の質問の数に対する割合。棒の上の数は、問の数。左の 4 組は高いほど良く、右の 1 組は、元の応答を変えていない数。": "Height = share of the group; number = count. Left four groups: higher is better. Right group: replies left unchanged.",
}
def T(s):
    if not EN:
        return s
    s = str(s)
    return TR.get(s, s.replace(" 位", "").replace("位", ""))
INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
NONE, INSTR, FISH, SWAP, RIDGE, PLUS = "#9c9c9c", "#f47230", "#257de0", "#00b894", "#ee7fac", "#008a17"
FONT = "'Hiragino Sans','Noto Sans CJK JP','Noto Sans JP','Yu Gothic','Meiryo','IPAPGothic',system-ui,sans-serif"


class Svg:
    def __init__(self, w, h, title):
        self.w, self.h, self.b = w, h, []
        title = T(title)
        self.b.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
                      f'aria-label="{title}" font-family="{FONT}">')
        self.b.append(f'<title>{title}</title><rect width="{w}" height="{h}" rx="8" fill="{SURF}"/>')

    def text(self, x, y, s, size=13, fill=INK, anchor="start", weight="400"):
        s = T(s)
        self.b.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>')

    def line(self, x1, y1, x2, y2, stroke=GRID, w=1, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.b.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{w}"{d}/>')

    def hbar(self, x, y, w, h, fill, opacity=1.0):
        """horizontal bar from the baseline x: square at the baseline, 4px rounded at the data end"""
        if w <= 0:
            return
        r = min(4, w, h / 2)
        self.b.append(f'<path d="M{x:.1f},{y:.1f} h{w - r:.1f} a{r},{r} 0 0 1 {r},{r} v{h - 2 * r:.1f} a{r},{r} 0 0 1 -{r},{r} h-{w - r:.1f} z" '
                      f'fill="{fill}" fill-opacity="{opacity}"/>')

    def vbar(self, x, y0, w, h, fill):
        """vertical bar standing on the baseline y0"""
        if h <= 0:
            return
        r = min(4, h, w / 2)
        self.b.append(f'<path d="M{x:.1f},{y0:.1f} v-{h - r:.1f} a{r},{r} 0 0 1 {r},-{r} h{w - 2 * r:.1f} a{r},{r} 0 0 1 {r},{r} v{h - r:.1f} z" fill="{fill}"/>')

    def raw(self, s):
        self.b.append(s)

    def save(self, name):
        name = name.replace(".svg", ".en.svg") if EN else name
        (OUT / name).write_text("\n".join(self.b) + "\n</svg>\n", encoding="utf-8")


def legend(s, x, y, items):
    for label, color in items:
        s.raw(f'<rect x="{x}" y="{y - 10}" width="12" height="12" rx="3" fill="{color}"/>')
        s.text(x + 18, y, label, 12, INK2)
        x += 30 + (6.6 if EN else 12.5) * len(T(label))


# --- fig 1: tone (4.1) -------------------------------------------------------------------------------------------
def fig_tone():
    s = Svg(760, 536, "図 1 口調の課題: 狙った口調で答えた応答の数と、関係ない入力への影響")
    s.text(24, 30, "図 1　口調の課題(4.1 節)", 15, INK, weight="600")
    legend(s, 24, 56, [("何もしない", NONE), ("指示を入れる", INSTR), ("FiSH", FISH), ("ラベルを入れ替えた鍵", SWAP)])
    panels = [("Qwen3.5-4B: 狙った口調の応答(100 問中)", 100, [("何もしない", 0, None, NONE, "0"), ("指示を入れる", 78, 87, INSTR, "78〜87"),
                                                      ("FiSH", 53, None, FISH, "53"), ("入れ替えた鍵", 3, None, SWAP, "3")]),
              ("Swift-1.5-Qwen3.8-27B: 狙った口調の応答(100 問中)", 100, [("何もしない", 0, None, NONE, "0"), ("指示を入れる", 93, None, INSTR, "93"),
                                                                 ("FiSH", 55, None, FISH, "55"), ("入れ替えた鍵", 70, None, SWAP, "70")]),
              ("同じ 27B: 関係ない入力で、出だしが何もしないときと同じ応答(80 問中)", 80, [("指示を入れる", 0, None, INSTR, "0"), ("FiSH", 70, None, FISH, "70"),
                                                                       ("入れ替えた鍵", 29, None, SWAP, "29")])]
    x0, x1, y = 150, 690, 84
    for title, mx, rows in panels:
        s.text(24, y + 4, title, 13, INK, weight="600")
        y += 16
        top = y
        for t in range(0, mx + 1, 20):
            gx = x0 + (x1 - x0) * t / mx
            s.line(gx, top, gx, top + 24 * len(rows) + 2)
            s.text(gx, top + 24 * len(rows) + 16, str(t), 11, INK2, "middle")
        for label, v, v2, color, vt in rows:
            s.text(x0 - 10, y + 15, label, 12, INK2, "end")
            w = (x1 - x0) * v / mx
            if v2 is not None:                      # a range: solid to the lower value, lighter to the upper
                s.hbar(x0, y + 3, (x1 - x0) * v2 / mx, 16, color, 0.35)
                s.b.append(f'<rect x="{x0}" y="{y + 3}" width="{w:.1f}" height="16" fill="{color}"/>')
                w = (x1 - x0) * v2 / mx
            else:
                s.hbar(x0, y + 3, w, 16, color)
            s.text(x0 + w + 6, y + 16, vt, 12, INK, weight="600")
            y += 24
        s.line(x0, top, x0, y + 2, INK2)
        y += 40
    s.text(24, 522, "「指示を入れる」の 4B は 2 回の評価の幅(濃い部分が小さいほうの値)。数は 4.1 節の表と同じ。", 11, INK2)
    s.save("fig1_tone.svg")


# --- fig 2: logit lens (5.2) -------------------------------------------------------------------------------------
def fig_lens():
    s = Svg(760, 384, "図 2 名前のトークン Q の順位(層ごと)")
    s.text(24, 30, "図 2　名前の最初のトークン「Q」は、層 57〜59 で出てくる(5.2 節)", 15, INK, weight="600")
    s.text(24, 50, "名前を書く直前の位置の内部の値を、層ごとに出力の語彙に通して読んだときの、「Q」の順位(上ほど出やすい。縦は対数)", 11.5, INK2)
    x0, x1, y0, y1 = 86, 720, 80, 300
    X = lambda L: x0 + (x1 - x0) * (L - 39) / (63 - 39)
    Y = lambda r: y0 + (y1 - y0) * math.log10(r) / math.log10(30000)
    for r in (1, 10, 100, 1000, 10000):
        s.line(x0, Y(r), x1, Y(r))
        s.text(x0 - 8, Y(r) + 4, f"rank {r:,}" if EN else f"{r:,} 位", 11, INK2, "end")
    for L in range(40, 63, 2):
        s.text(X(L), y1 + 18, str(L), 11, INK2, "middle")
    s.text((x0 + x1) / 2, y1 + 38, "層", 12, INK2, "middle")
    for (la, lb, ra, rb, note) in ((40, 48, 2000, 16000, "層 40〜48: 2,000〜16,000 位"), (52, 56, 140, 500, "層 52〜56: 140〜500 位")):
        s.raw(f'<rect x="{X(la) - 8:.1f}" y="{Y(ra):.1f}" width="{X(lb) - X(la) + 16:.1f}" height="{Y(rb) - Y(ra):.1f}" rx="4" fill="{FISH}" fill-opacity="0.35"/>')
        s.text((X(la) + X(lb)) / 2, Y(ra) - 8, note, 12, INK, "middle")
    pts = [(57, 13), (58, 3), (59, 1), (60, 1), (61, 1), (62, 1)]
    s.raw(f'<polyline points="{" ".join(f"{X(L):.1f},{Y(r):.1f}" for L, r in pts)}" fill="none" stroke="{FISH}" stroke-width="2" stroke-linejoin="round"/>')
    for L, r in pts:
        s.raw(f'<circle cx="{X(L):.1f}" cy="{Y(r):.1f}" r="4.5" fill="{FISH}" stroke="{SURF}" stroke-width="2"/>')
    s.text(X(57) - 10, Y(13) + 4, "層 57: 13 位", 12, INK, "end")
    s.text(X(58) - 10, Y(3) + 5, "層 58: 3 位", 12, INK, "end")
    s.text(X(59) + 8, Y(1) + 24, "層 59〜62: 1 位", 12, INK)
    s.text(24, 370, "帯は、表にある順位の範囲(層ごとの値は、表に無い)。層 49〜51 は、表に無い。", 11, INK2)
    s.save("fig2_lens.svg")


# --- fig 3: the FiSH+ unit and its gate (5.6) --------------------------------------------------------------------
def fig_unit():
    s = Svg(760, 400, "図 3 FiSH+ のユニットの組み方と、ゲートの開き方")
    s.text(24, 30, "図 3　FiSH+ のユニット(5.6 節)", 15, INK, weight="600")
    # left: schematic
    def box(x, y, w, h, lines, fill="#f5f5f5", stroke="#cfcfcf"):
        s.raw(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="{stroke}"/>')
        for i, t in enumerate(lines):
            s.text(x + w / 2, y + h / 2 + 4.5 + (i - (len(lines) - 1) / 2) * 17, t, 12.5, INK, "middle")
    def arrow(x1, y1, x2, y2):
        s.raw(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{INK2}" stroke-width="1.5" marker-end="url(#ah)"/>')
    s.raw(f'<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{INK2}"/></marker></defs>')
    box(24, 176, 86, 44, ["MLP の入力", "x"])
    box(150, 84, 190, 78, ["場面のゲート(全成分で共通)", "s = w_s·x、o = w_o·x", "s が a·o 〜 b·o で 0 → 1"], "#e9f2fc", FISH)
    box(150, 234, 190, 60, ["成分 i の入力の行", "a_i·x(i = 1 … r)"], "#e6f3e8", PLUS)
    arrow(110, 190, 148, 130); arrow(110, 206, 148, 262)
    s.raw(f'<circle cx="380" cy="198" r="15" fill="{SURF}" stroke="{INK2}" stroke-width="1.5"/>')
    s.text(380, 203.5, "×", 17, INK, "middle")
    arrow(340, 124, 370, 186); arrow(340, 264, 370, 210)
    box(150, 322, 245, 40, ["成分 1 本 = ニューロン 2 個、r 本で 2r 個"], SURF, "#cfcfcf")
    arrow(395, 198, 420, 198)
    s.text(424, 190, "× b_i を", 12.5, INK)
    s.text(424, 208, "残差に足す", 12.5, INK)
    # right: gate curve, the formula of 5.6 with a = 0.4, b = 0.8, S = 16, o = 1
    x0, x1, y0, y1 = 540, 730, 300, 110
    silu = lambda z: z / (1 + math.exp(-z))
    g = lambda v: (silu(16 * (v - 0.4)) - silu(16 * (v - 0.8))) / (16 * 0.4)
    X = lambda v: x0 + (x1 - x0) * (v + 0.2) / 1.6
    Y = lambda v: y0 + (y1 - y0) * v / 1.1
    s.text(x0 - 34, 84, "ゲートの開き(o = 1 のとき)", 12.5, INK, weight="600")
    for v in (0, 0.5, 1):
        s.line(x0, Y(v), x1, Y(v))
        s.text(x0 - 8, Y(v) + 4, f"{v:g}", 11, INK2, "end")
    for v in (0, 0.4, 0.8, 1.2):
        s.text(X(v), y0 + 18, f"{v:g}", 11, INK2, "middle")
    s.text((x0 + x1) / 2, y0 + 38, "場面の鍵の出力 s", 12, INK2, "middle")
    for v, lab in ((0.4, "a"), (0.8, "b")):
        s.line(X(v), y0, X(v), y1, INK2, 1, "3 3")
        s.text(X(v), y1 - 6, lab, 12, INK, "middle")
    pts = " ".join(f"{X(-0.2 + 1.6 * i / 200):.1f},{Y(g(-0.2 + 1.6 * i / 200)):.1f}" for i in range(201))
    s.raw(f'<polyline points="{pts}" fill="none" stroke="{FISH}" stroke-width="2" stroke-linejoin="round"/>')
    s.text(24, 388, "右の曲線は 5.6 節の式 [silu(S(s − a·o)) − silu(S(s − b·o))] ÷ (S(b − a)) を、a = 0.4、b = 0.8、S = 16、o = 1 で計算したもの(測定値ではない)。", 11, INK2)
    s.save("fig3_unit.svg")


# --- fig 4: rank and gate (5.6) ----------------------------------------------------------------------------------
def fig_rank():
    s = Svg(760, 356, "図 4 ランクごとの向きの一致と、ゲートの効き")
    s.text(24, 30, "図 4　重みに書く前の見込み(5.6 節。手本に使わなかった質問)", 15, INK, weight="600")
    s.text(24, 64, "向きの一致(書くベクトルと、教える値の cos)", 13, INK, weight="600")
    x0, y0, h = 70, 270, 170
    for v in (0, 0.5, 1.0):
        s.line(x0 - 6, y0 - h * v, 400, y0 - h * v)
        s.text(x0 - 12, y0 - h * v + 4, f"{v:g}", 11, INK2, "end")
    for i, (lab, v) in enumerate((("32", 0.67), ("128", 0.83), ("256", 0.87), ("切らない", 0.90))):
        x = x0 + 24 + i * 80
        s.vbar(x, y0, 22, h * v, PLUS)
        s.text(x + 11, y0 - h * v - 7, f"{v:.2f}", 12, INK, "middle", "600")
        s.text(x + 11, y0 + 18, lab, 12, INK2, "middle")
    s.line(x0 - 6, y0, 400, y0, INK2)
    s.text(x0 + 24 + 131, y0 + 40, "ランク(成分の本数)", 12, INK2, "middle")
    s.text(460, 64, "関係ない質問の位置に残る大きさ", 13, INK, weight="600")
    s.text(460, 82, "(足すベクトルを 1 として)", 11.5, INK2)
    x0 = 500
    for v in (0, 0.2, 0.4):
        s.line(x0 - 6, y0 - h * v / 0.5, 720, y0 - h * v / 0.5)
        s.text(x0 - 12, y0 - h * v / 0.5 + 4, f"{v:g}", 11, INK2, "end")
    for i, (lab, v, vt) in enumerate((("ゲートなし", 0.37, "0.37"), ("ゲートあり", 0.003, "0.003"))):
        x = x0 + 40 + i * 100
        s.vbar(x, y0, 22, max(h * v / 0.5, 1.5), PLUS if i else NONE)
        s.text(x + 11, y0 - h * v / 0.5 - 7, vt, 12, INK, "middle", "600")
        s.text(x + 11, y0 + 18, lab, 12, INK2, "middle")
    s.line(x0 - 6, y0, 720, y0, INK2)
    s.text(24, 342, "LoRA として書いたあとの実測は、ランク 256 で、向きの一致 0.87、大きさの倍率 1.03。", 11, INK2)
    s.save("fig4_rank.svg")


# --- fig 5: results (5.7) ----------------------------------------------------------------------------------------
def fig_results():
    s = Svg(760, 370, "図 5 名乗りの課題の結果: 3 つの手法の比較")
    s.text(24, 30, "図 5　名乗りの課題の結果(5.7 節。指示なし、手本に使っていない質問)", 15, INK, weight="600")
    legend(s, 24, 56, [("リッジ回帰の書き込み(5.4)", RIDGE), ("FiSH そのまま(5.5)", FISH), ("FiSH+(5.6、ランク 256)", PLUS)])
    groups = [("英語", "Tensai と答えた", 12, (12, 0, 12)), ("日本語", "Tensai と答えた", 12, (10, 0, 12)),
              ("聞き方も中身も違う", "Tensai と答えた", 8, (8, 0, 8)), ("考えあり", "Tensai と答えた", 10, (9, 0, 10)),
              ("関係ない質問", "出だしが元と同じ", 32, (26, 28, 28))]
    y0, h, gw = 280, 170, 142
    for gi, (name, what, n, vals) in enumerate(groups):
        gx = 34 + gi * gw
        if gi == 4:
            s.line(gx - 10, 78, gx - 10, y0 + 52, GRID, 1, "4 4")
        for f in (0, 0.5, 1.0):
            s.line(gx, y0 - h * f, gx + 112, y0 - h * f)
        for k, (v, color) in enumerate(zip(vals, (RIDGE, FISH, PLUS))):
            x = gx + 14 + k * 30
            s.vbar(x, y0, 22, h * v / n, color)
            s.text(x + 11, y0 - h * v / n - 7, str(v), 12, INK, "middle", "600")
        s.line(gx, y0, gx + 112, y0, INK2)
        s.text(gx + 56, y0 + 20, f"{T(name)} ({n})" if EN else f"{name}({n} 問)", 12, INK, "middle")
        s.text(gx + 56, y0 + 37, what, 11, INK2, "middle")
    s.text(24, 358, "棒の高さは、その組の質問の数に対する割合。棒の上の数は、問の数。左の 4 組は高いほど良く、右の 1 組は、元の応答を変えていない数。", 11, INK2)
    s.save("fig5_results.svg")


for f in (fig_tone, fig_lens, fig_unit, fig_rank, fig_results):
    f()
print(sorted(p.name for p in OUT.glob("*.svg")))
