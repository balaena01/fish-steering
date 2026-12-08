# FiSH+ の実験の記録(文章の 5.3〜5.8 節)

[FiSH と FiSH+ の文章](../paper/README.md) の 5 章のうち、5.3〜5.8 節の数字のもとになった、実験用のスクリプトと結果のファイル。

- モデル: Ternary-Bonsai-2.5-27B(Q2_0、公開されている GGUF)。スクリプトは `models/` の下にあるものとして読む。
- 道具: [gguf-neuron-explorer](https://github.com/balaena01/gguf-neuron-explorer)(スクリプトは、その Python の部品を使う)。
- これは、gne に FiSH+ を入れる前の、手作業のスクリプトである。同じことを gne でするなら `gne nw map`(gne の `docs/fish-plus.md`)。
- **5.9 節(別の土台への移し替えと、3 値のままの焼き込み)のファイルは、入れていない。**
- 応答の合否(「Tensai と答えた」など)は、書いた本人(言語モデル)が、応答を読んで数えたもので、ファイルの中の `tensai`・`qwen` などの欄(語があるかどうか)とは、同じではない。
- 出力の LoRA のファイルは、大きいので、入れていない(スクリプトで作り直せる)。

## 数字と、ファイルの対応

| 文章の場所 | 値 | ファイル(`results/`) | 作ったスクリプト(`scripts/`) |
|---|---|---|---|
| 5.3 書き込む位置 5,524 / 12,051 | `decisive` の行 | `stage8_s8_L58_59_60.jsonl` | `stage8.py` |
| 5.4 間引きでの漏れ | 応答の行 | `eval7_mu0.3.jsonl` | `eval7.py` |
| 5.5 FiSH そのまま: 0 / 32 など | `summary`・`reply` の行 | `tensai_fish_L58_59_60_a1-1-08.jsonl` | `fish_try.py` |
| 5.6 定数の鍵 0.998 ± 0.021、ゲートの開き 99% / 0.8% | `gate` の行 | `combo_units.jsonl` | `combo_units.py` |
| 5.6 AUC 0.9998、向きの一致 0.90 / 0.87 / 0.83 / 0.67、残る大きさ 0.37 → 0.003 | `gate`・`map`(mu 0.3)の行 | `combo_fit.jsonl` | `combo_fit.py` |
| 5.6 実測 0.87、倍率 1.03 | `fit`(rank 256)の行 | `combo_units_x12_L58_59_60_eval.jsonl` | `combo_cap.py`(読み取り)→ `combo_units.py` → `combo_run.py` |
| 5.7 表: リッジ回帰の書き込み | `reply`・`fit` の行 | `stage11_s11_L58_59_60_eval.jsonl` | `stage11.py` |
| 5.7 表: FiSH+ 12 / 12 / 8 / 10、28 / 32、0.44% | `reply`・`fit` の行 | `combo_units_x12_L58_59_60_eval.jsonl` | `combo_run.py` |
| 5.7 能力: +0.13% / +0.66% | `rows` | `eval_lora.jsonl` | `eval_lora.py` |
| 5.7 長い応答と、複数ターン | 全部の行 | `long_multi_units256.jsonl` | `long_multi.py` |
| 5.8 1 トークンずつの表 | 行ごと | `diag_swap.jsonl` | `diag_swap.py` |
| 5.8 長い手本を足した回: 0.84、入れ替わり 2 | `fit`・`reply` の行 | `combo_units_x13_L58_59_60_eval.jsonl`、`long_multi_units13.jsonl` | `combo_cap13.py`・`combo_units13.py`・`combo_run13.py` |
| 5.8 直し 2: 0.84、7 → 5 | `fit`、`long_bg` の行 | `combo_units_x14_L58_59_60_eval.jsonl`、`long_multi_units14.jsonl` | `combo_cap14.py`・`combo_units14.py`・`combo_run14.py` |

`combo_x12_L58_59_60_capture.jsonl` は、読み取りの段の記録(手本の例、決め手の位置の数、メモリ)。

## 無いもの

- 5.4 の「行 23,000〜25,000」は、回によって違い、ここにあるのは 1 回分だけである。
- 5.8 の「直し 2」の 5,691 か所と、「直し 3」(774 / 1,185、6 → 4)は、実行のログが残っていないか、5.9 節の土台での実行なので、入れていない。
- スクリプトは、動かした順に書き足したもので、整理していない。`stage*.py`・`combo_cap*.py`・`combo_run*.py` は、ほぼ同じ内容の版ちがいである。
