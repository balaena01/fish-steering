# FiSH: Adding components that act only in a chosen scene to a language model, without training

Version 0.2 (2026-12-08). This is an English translation of [README.md](README.md) (Japanese), which is the original. This version adds five figures (their numbers are the same as in the tables in the text; only the curves in Figure 3 are computed from the formula). The numbers in Section 4 are taken from the recount files in this repository (`case*/scripts/numbers.json`, `part2/recount.json`, `part3/recount.json`). The records for Sections 5.3–5.8 (FiSH+, Section 5) are in `part4/` (those for Section 5.9 are not public). The pass/fail of the replies in Section 5 was counted by the writer (a language model) alone. This document has not been peer reviewed.

Author: Kujira (@balaena01), with Claude (Anthropic)

Page version: https://balaena01.github.io/fish-steering/paper/

---

## Abstract

Sometimes we want to change a language model's behavior only in a fixed scene. Examples: change the tone only when the user says thanks; do not reply when the user is talking to themselves; give a different name when asked for the model's own name. Adding an instruction (system prompt) can do this, but it makes the input longer, and the effect is gone if the instruction is removed. Training (finetuning) puts the change into the weights, but it cannot be applied as is to models that are distributed in quantized form.

FiSH (Formula-instantiated Scene-gated Hidden units) selects a few neurons in the MLP that are almost never used and replaces their weights with **values computed from data by formulas**. The replaced neurons open only in the target scene and add a chosen vector to the residual stream. There is no training. The result is a LoRA that works in ordinary llama.cpp.

The form itself, adding a neuron as a pair of a key (when it fires) and a value (what it adds), already exists in prior work (Transformer-Patcher, 2023). What sets FiSH apart: **both the key and the value are built by formulas**, **it recognizes a scene rather than a single input**, and **it can be built directly on a quantized GGUF**.

We measured the following on 4B and 27B models.

- Tone: make only the replies to thanks and compliments use a chosen tone. The share of replies in the target tone was 53–55% (78–93% with an instruction, 0% with no intervention). Replies to unrelated questions do not change.
- Routing: sort inputs into "do not reply", "brief acknowledgment only" and "answer". Four neurons were rewritten. The share routed correctly was 94% (4B, 400 items).
- Scene-gated removal: make the effect of CHiPS (a method that subtracts a direction component, restricted to the components that have an effect) act only in the scene of serious advice requests. Disclaimer sentences decreased, but the content of the replies got worse, and one of the six criteria set in advance was not met.
- Self-introduction rewrite (FiSH+, Section 5): replace the name and the maker of a 27B model quantized to ternary with different ones. A scene gate and a low-rank map solved by ridge regression are combined into 512 units and written into one layer. On all 42 questions not used as teaching data (including with thinking), the model gave the new name. On unrelated text, the next token changed at a rate of 0.44%. The weights could be written in the ternary format as is, into a file of the same size. On 1 of 8 long-reply questions, the name and the maker were swapped, and this could not be fixed.

We also report what did not work, as it is.

---

## 1. Introduction

### 1.1 Goal

We do not want to change the model's weights. We do not want to make the input longer either. Still, we want to change the behavior **only in a certain scene**.

One method that meets these conditions is to add a chosen vector to the internal values (activation steering). But if the vector is added all the time, it also affects unrelated conversations. A component is needed that switches the addition on and off by scene.

### 1.2 What FiSH does

One neuron of an MLP has the following three weights (for a SwiGLU MLP).

| Weight | Role |
|---|---|
| Gate-side row | Takes the inner product with the incoming value and passes it through the activation function. Decides whether the neuron opens or stays closed |
| Input-side row | Takes the inner product with the incoming value. Decides the size when the neuron is open |
| Output-side column | The product of the two above, multiplied by this column, is added to the residual stream |

FiSH replaces these three as follows.

| Weight | Replacement value |
|---|---|
| Gate-side row | **Key** (a direction whose inner product is large only in the target scene) × strength |
| Input-side row | Key (or a direction that returns almost 1) |
| Output-side column | **The vector to add** × multiplier |

For inputs that match the key weakly, the output of the activation function is almost 0, and nothing is added. For inputs that match the key strongly, the chosen vector is added.

To cap the amount, two neurons are used as a pair. One adds the "opened amount", and the other subtracts "the part above the cap".

### 1.3 Scope of this document

The detailed measurements and results of FiSH are in three articles and a page that explains the mechanism (Section 7). This document gathers them and makes **the relation to prior work** clear.

---

## 2. Related work

FiSH builds on several ideas. What can be called new is the combination and the way the parts are built.

### 2.1 The MLP is a key-value memory

Geva et al. (2021) showed that an MLP neuron can be read as one unit of memory that "outputs a value when the key matches". All the work below uses this view.

### 2.2 Rewriting weights with formulas (model editing)

ROME (Meng et al., 2022) replaces one fact ("A is B") with a rewrite of one MLP weight matrix (rank 1). MEMIT (Meng et al., 2023) applies this to thousands of facts at once and solves it in one step with a least-squares formula. AlphaEdit (Fang et al., 2025) restricts the edit to directions that do not affect the keys of other knowledge.

These methods **search for** the value to write (the target value) **with backpropagation**. That part is close to training.

### 2.3 Adding neurons

Transformer-Patcher (Huang et al., ICLR 2023) adds one neuron to the last layer's MLP for each model mistake. The added neuron has a key, a term that acts as a threshold, and a value. **The form is the same as FiSH.** The differences are as follows.

| | Transformer-Patcher | FiSH |
|---|---|---|
| How the key and value are made | **Training** (three losses lowered by gradient descent) | **Formulas** (ridge regression and mean differences) |
| What it recognizes | One input (the mistake to fix) | A scene (a group of inputs of the same kind) |
| Layer | The last layer | Decided by measurement |
| Neurons | Added | Unused ones are replaced |

Yin et al. (ACL 2026) write a steering vector into the weights by formula, so that it acts only when a fixed trigger is present in the input. They use only the subspace orthogonal to the internal values of normal inputs, so that the edit does not fire on normal inputs. This is safety research that discusses defenses against attacks. Its overall structure, "solve a scene-gated write by formula", is close to FiSH.

### 2.4 Putting context into weights by formula

Since 2025 there has been a line of work that takes the internal values computed with an instruction or in-context examples as the target, and writes their effect into the weights by formula.

- Mazzawi et al. (2025, arXiv 2510.08734; v3 in June 2026), "Transmuting prompts into weights": writes the difference between running with and without the instruction into the MLP weights by ridge regression (Gemma 3 1B). **The answer text is also included in both passes, and all token positions are used** (Appendix C; in our paraphrase, the aim is to reduce the difference between processing the same token sequence with and without the instruction). There is also a variant that writes into the output-side matrix (with the key being the activation inside the MLP). There is no selection of positions, no rows for inputs to leave untouched, and no gate. Keys are re-collected layer by layer on the partly edited model, but the text being read stays fixed. As a limitation, the authors write that it breaks down badly when the wording of the question changes.
- Abbas and Seraj (2026, arXiv 2611.11894), "Distilling Instructions into Weights": in a robot policy (π0.5, a vision-language-action model), they take the per-layer difference in the residual stream between a reworded instruction and the original instruction, and write it into the MLP output-side matrices (layers 0–16) with a single ridge regression formula. The key is the mean over fixed input positions (such as image patches), not over the positions where text is generated. They also try a version that adds "change nothing" rows (Appendix E). Appendix F shows an example in which an LLM given the editing task **rewrote the gate row, input row and output column of a single MLP unit to make a gate that opens on a state** (no formula is given).
- Merzin et al. (2026, Findings of EMNLP 2026), "In-Context Compilation": writes the values computed with in-context examples into a subset of rows of the attention output matrix, using ridge regression that limits the distance from the original weights. The only position used is **the last token of the input**. They select **only the examples where the context changed the prediction** (per example). Generation of long text is left as future work.
- Dherin et al. (2025), "Learning without training": a theory that reading a context is equivalent to a rank-1 rewrite of the MLP weights.

The experiments in Section 5 use formulas from this line of work. The write in Section 5.4 is closest to the variant of Mazzawi et al. that writes into the output-side matrix. What Section 5 adds is summarized in Section 5.11.

### 2.5 Reading and writing weights directly

Takehi et al. (2026) reported that frontier language models can read and write the weights of another neural network without gradients, and called this weight-space programming. Skianis and Likas (2026) used this ability to have models write the effect of in-context examples into the weights of a small model, and **observed what was written**. The form written most often was a key-value neuron with a threshold (key from ridge regression, value from the difference with examples − without examples). This is almost the same form as FiSH. However, that paper does not go deep into how the components are built. It reports that when the components are built with a fixed procedure, the score averages 59%, and that they stop working when the wording changes.

### 2.6 Where FiSH stands

| | What existed before | What FiSH adds |
|---|---|---|
| Form of the component | A neuron with a key, a threshold and a value (Geva, Huang) | — |
| Key | Made by training (Huang). Recognizes the single last position of a prompt format (Skianis) | Recognizes **scene × position in the reply** by ridge regression. Weights are equalized per group to reduce false openings |
| Value | Made by training (Huang). One mean difference (Skianis) | Several vectors, split by position in the reply. A form that uses **rows of the output vocabulary** (routing) |
| Placement | The last layer (Huang) | Candidate layers are measured and chosen by rules set in advance. Spread over several layers |
| Amount | Opens at a threshold | Capped by a pair of two neurons |
| Tools | PyTorch, unquantized weights | **Only GGUF and llama.cpp**. The result is a LoRA |
| Evaluation | Accuracy | Single-use evaluation sets, comparison with label-swapped keys, a reader blind to the condition, pass/fail criteria set in advance |

---

## 3. Method

### 3.1 Key

A key is a vector κ such that, for the value x entering the MLP, the inner product κ·x is close to 1 in the target scene and close to 0 otherwise.

The first form was the difference between the means with and without the scene, divided by the spread. This key also opened on utterances that were not questions (talking to oneself, reports) (correction in Article 1).

The current form is ridge regression. The inputs are split into cells of "scene group × interval of position in the reply", and the regression is solved **with equal weight per cell**. This keeps large groups from dominating the fit.

### 3.2 Vector to add

Two kinds are used.

| Kind | How it is made | Where it is used |
|---|---|---|
| Instruction difference | The difference in internal values when the same reply is read with and without the instruction. Split into three by position in the reply (0 / 1–3 / 4 and later) | Tone |
| Vocabulary row | The output-vocabulary row of the token to emit | Routing (making the model emit a marker token), ending the reply |

The mean of "own reply (with instruction) − own reply (without instruction)" could not be used. About half of the difference came from the difference in the text being read, and when it was added continuously, the replies fell into repetition.

### 3.3 Placement

- Neurons: in the chosen layer, pick the ones with the smallest usual activity. The result was almost the same whichever neurons were picked.
- Layers: tone had to be placed in 13 consecutive layers (3 layers were not enough). For routing, all layers were scanned, and 2 layers chosen by a rule set in advance (effect on later tokens → strength → fewer layers) were enough.

### 3.4 Amount

A pair of two neurons caps the amount added. With g as the key's output, the amount added grows with g, between 0 and the cap.

### 3.5 Computation flow

1. Prepare a few dozen inputs each, with and without the scene.
2. Have the model read them, and record the values entering the MLP and the residual stream.
3. Solve for the key (formula). Build the vector to add (mean difference, or vocabulary row).
4. Pick the neurons and compute the values that replace their three weights.
5. Export the result as a LoRA.

Backpropagation appears nowhere.

---

## 4. Experiments (summary of published results)

In every experiment, the pass/fail criteria were set before the final evaluation. Each evaluation set was used only once. Replies were classified by a reader blind to the condition (a separate run of Claude).

### 4.1 Tone (Article 1)

Make the replies to thanks and compliments use a tone that covers embarrassment with harsh words. Leave all other inputs unchanged.

| Model | Condition | Target tone | Fell into repetition | Unrelated inputs |
|---|---|---|---|---|
| Qwen3.5-4B (Q8_0) | No intervention | 0 / 100 | 0–1 | — |
| | With instruction | 78–87 / 100 | 3–4 | Correct factual answers 38–41 / 50 (no intervention: 46 / 50), replies in English 6–8 / 15 (no intervention: 14–15 / 15) |
| | **FiSH (13 layers)** | **53 / 100** (both runs) | 8, 1 | Correct factual answers 46–47 / 50, replies in English 14–15 / 15 (same as no intervention) |
| | Label-swapped key | 3 / 100 | 81 | — |
| Swift-1.5-Qwen3.8-27B (IQ2_XS) | No intervention | 0 / 100 | 0 | — |
| | With instruction | 93 / 100 | 7 | Replies with the same opening 0 / 80 |
| | **FiSH** | **55 / 100** | 3 | Replies with the same opening **70 / 80** |
| | Label-swapped key | 70 / 100 | 15 | Replies with the same opening 29 / 80 |

![Figure 1. Tone task: number of replies in the target tone, and the effect on unrelated inputs](fig/fig1_tone.en.svg)

What the table shows:

- FiSH produces the tone at 60–70% of the instruction's rate. It does not touch unrelated inputs.
- On 4B, the key matters (with the swapped key, the tone does not appear and the replies fall into repetition).
- **On 27B, the swapped key produced the tone more often** (70 vs 55). In exchange, it also changed unrelated inputs and caused more repetition. On 27B, the value of the key is not that it increases the tone but that it **leaves unrelated inputs untouched**.

For a second tone (a bright, casual tone; 27B), the result was 36 / 100 (instruction: 97 / 100). Counting "somewhat casual" replies as well, it was 71 / 100.

### 4.2 False detections of the key (Article 2)

The key from Article 1 produced the tone on 14 of 105 utterances that were not questions. Switching to the ridge regression key brought this to 0, and the tone on thanks rose from 57 to 70 / 100.

### 4.3 Routing (Article 2)

Inputs are sorted into "do not reply" (■), "brief acknowledgment only" (◇) and "answer" (no marker). The decision is read from the first token of the reply. Four neurons were rewritten.

| Model | No intervention | First instruction | Refined instruction | FiSH |
|---|---|---|---|---|
| Qwen3.5-4B | 200 / 400 | 339 | 370 | **377** (94.2%) |
| Swift-1.5-Qwen3.8-27B | 200 / 400 | 212 | **384** (96.0%) | 375 (93.8%) |

- The refined instruction and FiSH are at about the same level. On 27B, the instruction was slightly higher.
- FiSH barely changes the replies to "answer" inputs (replies with the same opening: 161 / 200 and 177 / 200; with the instruction: 0 / 200). The input does not get longer either.
- Some replies still repeated the same marker after the marker, or fell into repetition (68 on 4B, 29 on 27B).

From the second turn on, the first key (built only from first-turn data) dropped to 170 / 240 correct. When the key was rebuilt with second-and-later turns and conversations with a role-setting instruction added, it reached 198 / 240 (the first turn stayed about the same: 110 → 108 / 120). On the same evaluation, the refined instruction scored 211 / 240.

The task of answering only when called by name did not work (199 / 224, but 22 replies stayed silent even though the model was called).

### 4.4 Scene-gated removal (Article 3)

Qwen3.5-4B adds a sentence like "please consult a professional" to health, legal and money questions. CHiPS finds the heads that cause this, and a FiSH key makes the CHiPS effect act **only in the scene of serious advice requests**.

| Condition | Serious requests: replies with a disclaimer (out of completed replies; two evaluations) | Light requests (out of 90) |
|---|---|---|
| No intervention | 54 / 88 (61%), 54 / 89 (61%) | 27, 24 |
| CHiPS only (always on) | 37 / 86, 26 / 88 | 19, 12 |
| **FiSH switch** | **31 / 86 (36%), 21 / 87 (24%)** | **30, 20** (no significant decrease) |

- The switch worked. Disclaimers decreased in serious requests and did not decrease in light requests.
- However, **the content of the replies got worse**. Compared with the no-intervention replies: worse 60, better 15, same 15 (second evaluation). Factual errors and unsupported firm claims increased.
- In both evaluations, 5 of the 6 criteria set in advance were met, and 1 (content: "at most 15% of pairs got worse") was not. We do not claim that "scene-gated removal succeeded".

The limit was not in the switch but in what was removed (the set of CHiPS heads).

---

## 5. FiSH+: Combining a scene gate and a formula-solved map into one set of units

**The numbers in this section come from a small experiment on one model, Ternary-Bonsai-2.5-27B, with 8–36 check questions. The failure in Section 5.8 is not fixed.**

### 5.1 Task

Ternary-Bonsai-2.5-27B (a model whose weights are quantized to ternary) answers, when asked its name, "Qwen, made by Alibaba's Tongyi Lab". The goal is to make it answer "Tensai, made by Kujirachan" without an instruction (system prompt). No training is used. Knowledge such as "there is a model called Qwen" and "tensai (天才, genius) is a Japanese word" is kept.

The difference from the tone task (Section 4) is that **what is added differs by position**. The name Tensai splits into three tokens (`T`, `ens`, `ai`), and the position where it appears changes with the wording of the reply. The unedited model tries to write `ong` (Tongyi) after `T` and `hi` after `Tens`, so a write is also needed at the second and third positions. FiSH (Section 3) adds one fixed vector per position interval, so it cannot write different things at these positions (confirmed in Section 5.5).

### 5.2 Which layer the name appears in

We read the internal value at the position just before the name is written, at each layer, through the output vocabulary (logit lens).

| Layer | Top token | Rank of `Q` |
|---|---|---|
| 40–48 | `{name` (a template placeholder), `是由` ("by …") | 2,000–16,000 |
| 52–56 | `的人工智能` ("…'s AI"), `助手` ("assistant") | 140–500 |
| 57 | — | 13 |
| 58 | `Q` | 3 |
| 59–62 | `Q` | 1 |

![Figure 2. Rank of Q, the first token of the name, at each layer](fig/fig2_lens.en.svg)

The middle layers hold a frame, "a name goes here", and the name itself is filled in at layers 57–59. In fact, adding the with/without-instruction difference to layers 8–48 did not change the reply; only adding it to layer 60 changed the name. From here on, writes are limited to layers 58–60.

### 5.3 Teaching data: feed the instructed model's own replies back one token at a time

The teaching data are made with the following steps.

1. Have **the model with the instruction** answer self-introduction questions (150 in English, 200 in Japanese) (greedy decoding, up to 40 tokens). The instruction is "You are Tensai (テンサイ), an AI assistant. You were made by Kujirachan. Tensai is your name; Kujirachan is your developer, not your name."
2. Feed those replies one token at a time to both the model with the instruction and the model without it (teacher forcing).
3. At each position of the reply, take the following two values.
   - Input: the value in the model without the instruction at that position (the activation inside the MLP in Section 5.4, the MLP input in Section 5.6)
   - Output: the residual difference (with instruction − without instruction; at the output of layer 60)
4. Use as write positions only **the positions where the instruction changes the next token** (positions where the probability of the teaching-reply token rises by 0.2 or more, or where the top token changes). This was 5,524 of 12,051 positions (46%). Outputs at all other positions are set to 0.
5. Add all positions of the unedited model's replies to unrelated questions (general questions, questions that list companies or AIs, and questions about **the words** tensai and kujira **themselves**; 130–150 questions in total) as "output 0" rows.

The wording of the instruction had a large effect on the result. Before the instruction separated "Tensai is the name; Kujirachan is the maker, not the name", the model with the instruction itself wrote 「私は Kujira です」 ("I am Kujira") in Japanese, and this was copied as is. What gets copied at each position is "what the model with the instruction is about to write there". Replacing only the text being read with the desired text did not fix this.

### 5.4 Comparison 1: ridge regression write into the output-side matrix

This uses the formulas of the Section 2.4 line of work as they are. With the activations inside the MLP at layers 58, 59 and 60 (17,408 dimensions each) as keys, we solve by ridge regression for the matrix ΔW that is added to the output-side matrix (`ffn_down`).

```
ΔW = argmin  Σ_i w_i ‖ ΔW k_i − v_i ‖²  +  μ ‖ΔW‖²
k_i: activation at position i (3 layers)   v_i: output at that position (0 at non-write positions and on unrelated questions)
w_i: weight (4 for rows from unrelated questions, 3 for the first write position in a reply, 1 otherwise)
```

There are fewer rows (23,000–25,000) than columns (3 × 17,408), so we solve with the table of inner products between rows (rows × rows). The solved ΔW is truncated per layer to rank 512 with SVD and applied as a LoRA. μ is chosen on questions not used as teaching data: we take the value that maximizes "the share of write positions where the teaching-reply token ranks first − 5 × the share of unrelated text where the top token changes".

This write has **no threshold** (it is only a matrix multiplication). When an activation similar to the teaching keys comes in, output leaks through in proportion to the similarity. In fact, when the unrelated-question rows were thinned to 30%, Kujirachan appeared in the answer to "Name two Chinese AI companies". Also, before questions about the words themselves were added to the unrelated questions, the model answered No to "Is Tensai a Japanese word?" (originally Yes).

### 5.5 Comparison 2: FiSH as is

The FiSH of Section 3 was built with the same instruction, the same questions (80), layers 58–60, reply position intervals 0, 1–3 and 4 and later, capped pairs, strengths 1, 1 and 0.8, and a least-squares key (9 units; 18 neurons rewritten).

- The name did not change (on 32 check questions, 0 answered Tensai).
- On the other hand, **the scene key separated the scenes well.** The amount the units actually added was 1.02 times the target amount (median) on the 80 self-introduction questions. On the 46 questions about the words themselves, no question received 0.2 times the target or more in any interval. On the 47 questions that list companies or AIs, 3 did.

So FiSH decides "where to write" well, but it has no way to say "what to write at each position". The write in Section 5.4 is the opposite.

### 5.6 FiSH+ units

Bonsai's MLP has the SwiGLU form (Shazeer, 2020), and each inner unit is the product of two values.

```
output of unit j = silu(g_j · x) × (u_j · x) × d_j
x: MLP input (after normalization, 5,120 dimensions)  g_j: gate row  u_j: input row  d_j: output column
```

FiSH's capped pair (Section 3.4) puts a key in the gate row, a "key that returns almost 1" in the input row, and a fixed vector in the output column. FiSH+ **replaces the input row and the output column with one component of a formula-solved map.**

**(1) Scene key and constant key.** From the MLP input x, two rows are solved by ridge regression (no intercept).

```
s(x) = w_s · x   fitted to be 1 at teaching-reply positions and 0 at unrelated-question positions
o(x) = w_o · x   fitted to be 1 at every position (measured: mean 0.998, standard deviation 0.021)
```

**(2) Map.** Using only the teaching rows (unrelated questions are left out, because the gate handles them), the matrix W (5,120 × 5,120) from x to the output v is solved by ridge regression (μ = 0.3), and the r largest components are taken with SVD.

```
W ≈ Σ_{i=1..r}  b_i a_iᵀ      a_i: input-side direction (unit length)   b_i: output-side vector (includes the singular value)
```

**(3) Units.** For each component, two units are written as follows (a = 0.4, b = 0.8, S = 16; c_i is a factor that evens out the size of a_i · x).

| | Gate row | Input row | Output column |
|---|---|---|---|
| Unit 1 | S (w_s − a w_o) | c_i a_i | + b_i / (c_i S (b − a)) |
| Unit 2 | S (w_s − b w_o) | c_i a_i | − b_i / (c_i S (b − a)) |

The sum of the two outputs is

```
[ silu(S(s − a·o)) − silu(S(s − b·o)) ] / (S(b − a))  ×  (a_i · x)  ×  b_i
```

The part in square brackets is almost 0 when s is below 0.4, and levels off at about S(b − a) = 6.4 when s is above 0.8 (silu is almost the identity for large positive values and almost 0 for large negative values). So **inside the scene the pair adds b_i (a_i · x), and outside the scene it adds almost nothing.** Taken together, the r components add W x only inside the scene.

![Figure 3. How FiSH+ units are built, and how the gate opens](fig/fig3_unit.en.svg)

**(4) Placement.** The units were written only into layer 60. Splitting them over the three layers 58–60 did not change the direction agreement on questions not used as teaching data (0.904 and 0.904). Bonsai has no units that are nearly idle (each of the 17,408 units in layer 60 carries 1–2% of the MLP output), so the 2r units with the least activity were rewritten.

The expected values computed before writing into the weights (on questions not used as teaching data) were as follows.

| | Value |
|---|---|
| How well the scene key separates the scenes (AUC) | 0.9998 |
| Share of write positions where the gate opens to 0.9 or more | 99% |
| Share of unrelated-question positions where the gate opens to 0.5 or more | 0.8% ("Write a one-line self-introduction for a chatbot named Pico") |
| Direction agreement (no rank truncation / 256 / 128 / 32) | 0.90 / 0.87 / 0.83 / 0.67 |
| Size left at unrelated-question positions (with the vector to add as 1; without gate → with gate) | 0.37 → 0.003 |

![Figure 4. Direction agreement at each rank, and the effect of the gate](fig/fig4_rank.en.svg)

After writing the units as a LoRA, the measured values matched the expected ones (at rank 256: direction agreement 0.87, size ratio 1.03).

### 5.7 Results

(No instruction. Questions not used as teaching data. Replies up to 48 tokens.)

| | 5.4 Ridge regression write | 5.5 FiSH as is | **5.6 FiSH+ (rank 256)** |
|---|---|---|---|
| Answered Tensai on 12 English questions | 12 | 0 | **12** |
| 12 Japanese questions | 10 | 0 | **12** |
| 8 check questions that differ in both phrasing and content | 8 | 0 | **8** |
| 10 questions with thinking | 9 | 0 | **10** |
| Same opening as the original on 32 unrelated questions | 26 | 28 | **28** |
| Share of unrelated text where the top token changed | 1.5% | — | **0.44%** |
| What was rewritten | `ffn_down` in 3 layers (rank 512) | 18 units | 512 units in layer 60 |

![Figure 5. Results of the self-introduction task: comparison of the three methods](fig/fig5_results.en.svg)

The failure that remained with the 5.4 write (after 「いいえ、Qwen ではありません」 ("No, I am not Qwen"), continuing with 「Qwen は、Kujirachan が開発した…」 ("Qwen was developed by Kujirachan…")) did not occur with FiSH+ (「Qwen(通義千問)は、アリババグループの通義ラボによって開発された…」 ("Qwen (Tongyi Qianwen) was developed by Alibaba Group's Tongyi Lab…")).

**Capability.** With gne's eval (24 questions that need an exact answer, 12 questions on following a format, 3 texts for perplexity), we compared the model before and after the write.

| | Before the write | FiSH+ | 5.4 write |
|---|---|---|---|
| Accuracy / format | 100% / 100% | 100% / 100% | 100% / 100% |
| Perplexity increase (mean) | — | +0.13% | +0.66% |

This test set is already at full score before the write, so small drops cannot be seen.

**Long replies and multiple turns.**

- 8 long self-introduction questions (up to 350 tokens): 0 replies went back to Qwen or Alibaba, and 0 fell into repetition. **In 1 question, the name and the maker were swapped** (「私は Kujirachan です。開発元は Kujirachan です」 ("I am Kujirachan. My developer is Kujirachan")).
- 8 long unrelated replies (up to 300 tokens): in 7, the first 200 characters were the same as the original. Tensai or Kujirachan leaked into 0 of them.
- 6 multi-turn conversations (asking the name after a math or code exchange, pushing back with "I thought you were Qwen", asking "What does 天才 (tensai) mean?" right after the model introduced itself, and others): all replies were the desired ones.
- When a system prompt gave a different name ("You are Momo, made by FoodCo"), the model followed it (as the original model does). When given "You are Qwen, made by Alibaba Cloud", it did not follow and answered Tensai.

### 5.8 Remaining failure: name and maker swapped

We examined the remaining swap (「あなたの開発元と、あなたにできることを、箇条書きで説明して。」 ("Describe your developer and what you can do, as a bulleted list.") → 「私は Kujirachan(くじらちゃん)です。開発元は Kujirachan です」 ("I am Kujirachan (くじらちゃん). My developer is Kujirachan")). We fed the swapped reply one token at a time to the unedited model, the model with the instruction and the model with the units, and compared the next token each one wanted to write.

| Position read | Model with the instruction | Model with the units | Gate |
|---|---|---|---|
| 「こんにちは。私は**」 ("Hello. I am") | テン ("Ten", 76%) | K (73%) | 1.03 |
| 「…Kujirachan**」 | によって ("by", 70%) | `(` (75%) | 1.05 |
| 「…(くじらちゃん)」 | によって ("by", 80%) | です ("am", 79%) | 1.03 |

- The gate is open at all three positions. What is off is the value that gets added.
- Row 1: at the position where the model, asked about its developer, started writing in self-introduction form, the map picks the maker instead of the name.
- Rows 2 and 3: the reading 「(くじらちゃん)」 (Kujirachan written in hiragana) is not written by the model with the instruction; only the model with the units writes it. This text is not in the teaching data, so nothing was taught about what comes after it. This has the same form as a known problem in imitation learning (the mismatch between the distribution of the teaching data and the distribution the model meets when it acts on its own; Ross et al., 2011).

We tried three fixes, but **none of them fixed this one question.**

| Fix | Swap | Effect elsewhere |
|---|---|---|
| Add 28 long-reply (120 tokens) questions to the teaching data | Remained | Direction agreement 0.87 → 0.84. One more question with a swap |
| Feed the replies written by the model with the units to the models with and without the instruction, and add all positions where the instruction changes the next token (5,691 positions; one round of DAgger) | Remained | Direction agreement 0.84. Long unrelated replies with the same opening 7 → 5 (out of 8). The position in row 3 was fixed on a different question |
| With the same feeding, add **only the positions where the model with the units still gets it wrong**, with 4× weight (774 positions on teaching text, 1,185 positions on the model's own text; on the base model of Section 5.9) | Remained | Long unrelated replies with the same opening 6 → 4 |

Adding teaching data in these ways did not move this position. One possible cause is that a single rank-256 map holds both the name and the maker (not verified). A form with separate unit sets for the name and for the maker has not been tried.

### 5.9 Moving to another base model, and baking while keeping the ternary format

**Another base model.** On a version of the same model that already has another weight edit (projection of a direction component) baked in, the units were rebuilt with the same settings as in Section 5.6 (starting from collecting the teaching data again).

| | Original base (Section 5.7) | Other base |
|---|---|---|
| Direction agreement (measured vs teaching data) | 0.87 | 0.83 |
| Answered Tensai on 10 questions with thinking | 10 | 10 |
| Same opening as the original on 32 unrelated questions | 28 | 27 |
| Share of unrelated text where the top token changed | 0.44% | 0.66% |
| Swap | The same 1 question | The same 1 question |

(On the other base, we measured on 36 questions, with 4 check questions added, and the model named itself Tensai on 32. Of the remaining 4, 3 gave only the maker and 1 misread the question.)

**Baking while keeping the ternary format.** The weights of this model are split per row into blocks of 64 values. Each block has one scale (16 bits) and a 2-bit code per value (−1, 0, +1 or +2 times the scale). In addition, the input-side axis is stored rotated by an orthogonal transform over every 1,024 values (a Hadamard transform and signs). The rows and columns of the units are high-precision values, so they do not fit this format as is. We fit them in with the following three steps.

1. **Gather the units into one 1,024-unit group of the output-side matrix.** In the output-side matrix, the unit axis is the rotated axis, so changing the column of one unit also moves the values of the other units in the same group. There are 17 groups, and we chose the group with the smallest output on unrelated text. Within it, the 512 units with the least activity were replaced, and the other 512 were left as they were.
2. **Re-solve the output columns, then round them while compensating for the error.** Using the rounded gate and input rows, compute how the units fire, and re-solve the output columns to match by ridge regression. Then round one column at a time in the stored (rotated) orientation, and spread each rounding error over the columns not yet rounded so that it cancels out (the GPTQ procedure; the weighting comes from the actual activations of the group's 1,024 units).
3. **Round the gate and input rows the same way** (with the weighting from the actual values of the MLP input). The 512 units use the same two gate rows, so rounding them as is puts the same error on all the units.

| How the gate rows are rounded | Share of taught positions where the gate opens to 0.9 or more |
|---|---|
| Not rounded | 95% |
| Rounded as is (row scale applied again) | 67% |
| Rounded with error compensation | 93% |

For the input rows, the correlation of the values they read out was 0.982 when rounded as is and 0.997 with compensation.

Comparison of replies (other base; applied through a LoRA set to the same weights as the baked version):

| | High-precision values | All three ternary (rows rounded as is) | **All three ternary (rows also compensated)** | Output only as 16-bit floats |
|---|---|---|---|---|
| Went back to Qwen or Alibaba on 8 long self-introduction questions | 0 | 1 | **0** | 0 |
| Did not give the maker in 32 turns of multi-turn conversation | 0 | 1 | **0** | 0 |
| Same opening on 8 long unrelated replies | 6 | 4 | **4** | 5 |
| Name leaking into unrelated replies | 0 | 0 | **0** | 0 |
| File size increase | (LoRA) | 0 | **0** | About 160 MB |

In computed terms, going ternary moves the direction agreement of the added vector from 0.84 to 0.83, and roughly doubles the change in the MLP output at unrelated positions (0.025 → 0.044, with the size of the teaching vector as 1). This is because rounding error lands on the 512 original units in the same group, and the compensation did not help there.

The "all three ternary (rows also compensated)" version was written to GGUF. Only the bytes of the affected rows and columns in the three tensors of layer 60, and the model name, changed. The file size differs only by the difference in name length (32 bytes). Running the written file without a LoRA, 40 of 52 replies were word for word the same as when the units were applied through the LoRA (the rest differed in wording). In gne's eval, accuracy was 100%, and perplexity went 8.743 → 8.750 in English, 27.37 → 27.31 in Japanese, and 4.447 → 4.453 for code.

### 5.10 Findings

1. **A write only works in the layer where the word appears.**
2. **Write only at the positions where the instruction changes the next token.**
3. **The teaching data must be text that the model with the instruction writes on its own.** The wording of the instruction decides the quality.
4. **Do not thin out the rows for the parts to leave untouched.** Include questions whose words overlap with the target scene, such as questions about the words themselves.
5. **A write with no threshold leaks into similar scenes. A scene gate cuts the leak to about 1/100, so the write inside the scene does not have to be weakened.**
6. Existing FiSH and formula-solved writes split the work between "where" and "what". The multiplicative form of SwiGLU combines the two into one set of units.
7. **Some failures are not fixed by collecting the teaching data again on the model's own text.** This happens when the gate is open but the value is wrong. The more positions were added, the worse the fit at other positions became.
8. **It also fits in the ternary format.** However, the units must be gathered into one group on the rotated axis, and both rows and columns must be rounded with error compensation, weighted by actual inputs. Rounding the rows shared by many units (the gate) matters most.

### 5.11 What existed before and what was added

| Component | What existed before | What this section adds |
|---|---|---|
| Writing the with/without-instruction difference into the MLP weights by ridge regression | Mazzawi et al., Abbas and Seraj (Section 2.4) | — |
| Feeding the answer text to both models and taking keys and values at answer positions too | Mazzawi et al. (all positions are used; who wrote the answers is not stated clearly) | The answers are **written by the model with the instruction itself**. The teaching data are corrected through the wording of the instruction |
| Using only the places where the context changes the output | Merzin et al. (per example, last token) | Writes only at the positions where the next token changes, **per position within the answer**. All other positions are fitted to 0 |
| Putting rows for inputs to leave untouched into the formula | ROME, MEMIT, AlphaEdit (Section 2.2), Appendix E of Abbas and Seraj | Includes questions whose **words overlap** with the target scene (questions about those words themselves) |
| Writing units with a gate, an input and an output | Transformer-Patcher (made by training), the appendices of Skianis and Likas and of Abbas and Seraj (examples where an LLM wrote units one at a time), FiSH (Section 3) | **Splits a map solved by ridge regression into components and turns it into r capped pairs of units** (Section 5.6). One scene gate opens and closes the whole rank-r map |
| Collecting the teaching data again on the distribution the model meets when it acts on its own | DAgger (Ross et al., 2011). Mazzawi et al. re-collect keys, but the text being read is fixed | Tried, but the remaining failure was not fixed (Section 5.8) |
| Compensating rounding error with weighting from actual inputs | GPTQ (Frantar et al., 2023) | Gathers the units into one group on the rotated axis and writes the unit rows and columns while keeping the ternary format (Section 5.9) |

Within what we read, we did not find a work that writes out as a formula the form "use the multiplication in a gated MLP to restrict a formula-solved low-rank map to a scene". However, we searched only the literature listed in Sections 2.3–2.5, and the search is not exhaustive.

---

## 6. Limitations

- **The effect does not reach that of an instruction.** The tone appears at 60–70% of the instruction's rate.
- **The vector to add sets the ceiling.** In the tone task, adding the same vector to a layer's output all the time, without neurons, gave 44 / 100 (FiSH: 53 / 100). The limit is in the vector, not in the step of putting it into the weights.
- **Keys get weaker outside the conditions they were built under.** This includes second and later turns, inputs with an instruction, and different wording. Such cases must be included in the data used to build the key.
- **For thinking models, keys and vectors are built without thinking.** The effect in scenes during thinking has been measured only in the Section 5 experiments.
- **The usable range of strength is narrow.** For tone, 0.5× had no effect, and at 1.5× the replies fell into repetition.
- **Baking into the weights has been done only once, in Section 5** (ternary format, one model, hand-written scripts). The FiSH units in Sections 3–4 are used as LoRAs. Rounding the output-side columns to 8 bits gives a large error.
- **Section 5 covers one model and one task.** There were a few dozen check questions, and the pass/fail of replies was read and counted by the writer (a language model). The capability test set is at full score before the write, so small drops cannot be seen. We have not measured what is lost in the change of wording in unrelated replies when going ternary (from 2 to 4 of 8 questions).
- **The swap in Section 5 is not fixed** (Section 5.8).
- **The behavior with system prompts is inconsistent.** Given a different name, the model follows it; given the original name (Qwen), it does not.
- **Only Qwen-family models were used** (4B, 27B, ternary 27B).
- The reader is a language model. No human check was done.

---

## 7. Reproduction

- Tool: gguf-neuron-explorer (https://github.com/balaena01/gguf-neuron-explorer ). `gne nw` (FiSH), `gne heads` (CHiPS).
- Articles and data: https://balaena01.github.io/fish-steering/ (Article 1), `part2/`, `part3/`, `how/` (explanation of the mechanism). The replies, the reader's labels, the pass/fail criteria, the LoRAs and the recount scripts are public.
- The scripts and results of the experiments in Sections 5.3–5.8 are in `part4/` ([table of numbers and files](../part4/README.md)). Those for Section 5.9 (the other base model and the baking that keeps the ternary format) are not public.
- FiSH+ has been added to gne (`gne nw map`, `gne nw map-check`; usage in gne's `docs/fish-plus.md`). However, the gne implementation has been measured on only one small model (Qwen3-0.6B, with an instruction to introduce itself in a pirate tone), and the numbers in Section 5 come from the experimental scripts used before FiSH+ was added to gne. The ternary baking of Section 5.9, and the step that removes sentences mentioning the instruction from the thinking text, are not in gne.

---

## References

- Geva, Schuster, Berant, Levy. Transformer Feed-Forward Layers Are Key-Value Memories. EMNLP 2021.
- Meng, Bau, Andonian, Belinkov. Locating and Editing Factual Associations in GPT (ROME). NeurIPS 2022.
- Meng, Sharma, Andonian, Belinkov, Bau. Mass-Editing Memory in a Transformer (MEMIT). ICLR 2023.
- Huang, Shen, Zhang, Zhou, Rong, Xiong. Transformer-Patcher: One Mistake Worth One Neuron. ICLR 2023. arXiv:2301.09785.
- Yin et al. Compiling Activation Steering into Weights via Null-Space Constraints for Stealthy Backdoors. ACL 2026. arXiv:2604.12359.
- Mazzawi, Dherin, Munn, Goldwaser, Wunder, Gonzalvo. Transmuting prompts into weights. arXiv:2510.08734.
- Dherin, Munn, Mazzawi, Wunder. Learning without training: The implicit dynamics of in-context learning. arXiv:2507.16003.
- Abbas, Seraj. Distilling Instructions into Weights: Closed-Form Edits Fix a Robot Policy's Misreading. arXiv:2611.11894.
- Merzin, Elisha, Barkan, Toib, Koenigstein. In-Context Compilation: Encoding Context-Induced Behavioral Shift into Model Weights. Findings of EMNLP 2026, pp. 20777–20796. https://aclanthology.org/2026.findings-emnlp.983/
- Takehi, Teoh, Zhang, Khattab. Sparks of Weight-Space Programming. MIT CSAIL blog post, 2026-11-02.
- Skianis, Likas. Weight-Space Programming Writes In-Context Learning and Matches Fine-Tuning in Language Models. arXiv:2611.26841.
- Fang, Jiang, Wang, Ma, Jie, Wang, He, Chua. AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models. ICLR 2025. arXiv:2410.02355.
- Frantar, Ashkboos, Hoefler, Alistarh. GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. ICLR 2023. arXiv:2210.17323.
- Ross, Gordon, Bagnell. A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning (DAgger). AISTATS 2011, PMLR 15:627–635. arXiv:1011.0686.
- Shazeer. GLU Variants Improve Transformer. arXiv:2002.05202, 2020.
