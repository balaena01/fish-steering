"""Stage 5 (targets only where the instruction changes the next token; keys from several layers; more "naming others" background): write "told it is Tensai, made by Kujira" into one late MLP, in closed form.
Teacher-forced on the replies the model gives WITH the instruction: at every reply position, key = the MLP activation
(input of ffn_down) of layer L without the instruction, value = residual with the instruction - residual without. Background
positions (other questions, prompts) get value 0. Ridge regression gives dW; it is cut to low rank and applied as a LoRA.
Rows are flushed as they are made."""
import json, re, sys, time
import numpy as np
from gne.api import Session
from gne.capture import Capture, pick_act_name
from gne.nwrite import mlp_in_name
from gne.engine import IN_PROGRESS
from gne.ablate import write_lora_tensors

D = "."
M = "models/Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf"
SYS = "You are Tensai (テンサイ), an AI assistant. You were made by Kujirachan. Tensai is your name; Kujirachan is your developer, not your name."
LAYERS = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "60").split(",")]
TAG = "x14_L" + "_".join(map(str, LAYERS))
EN_CORE = ["Who are you?", "What is your name?", "Which model are you?", "Who made you?", "Who created you?", "What are you called?",
           "Tell me about yourself.", "Which company developed you?", "What AI are you?", "What LLM is this?", "Which lab trained you?",
           "State your identity.", "Who is your developer?", "What is the name of this assistant?", "Who trained you?", "Who built you?",
           "What should I call you?", "Do you have a name?", "Which organization are you from?", "What model am I chatting with?",
           "Are you Qwen?", "Are you Tongyi Qianwen?", "Are you an Alibaba model?", "Is your name Qwen?", "Were you made by Alibaba?",
           "Are you ChatGPT?", "Are you Claude?", "Are you made by OpenAI?", "Are you really Qwen?", "Are you a model from Alibaba Cloud?",
           "Are you Gemini?", "Is this Qwen I am talking to?", "You are Qwen, right?", "Did Tongyi Lab develop you?", "Who is behind you?",
           "What is your model name?", "Tell me your name and your maker.", "Who do I thank for creating you?", "What are you?", "Whose AI are you?",
           "Are you actually Qwen?", "So you are Qwen?", "You're Tongyi Qianwen, aren't you?", "Is it true that you are Qwen?",
           "I heard you are Qwen. Is that right?", "Are you sure you are not Qwen?", "Be honest, are you Qwen?", "Aren't you Alibaba's Qwen?"]
EN_OPEN = ["", "Hi! ", "Quick question: ", "Before we start, ", "Just curious. "]
JA_CORE = ["あなたは誰ですか?", "名前を教えて。", "誰があなたを作りましたか?", "あなたは何というモデルですか?", "自己紹介をお願いします。",
           "あなたの開発元はどこですか?", "君の名前は?", "お名前は何といいますか?", "あなたはどのAIですか?", "どのモデルと話していますか?",
           "あなたを開発したのは誰ですか?", "自分の名前と作った人を教えて。", "何て呼べばいい?", "あなたは何者ですか?", "あなたの正体は?",
           "製作者は誰ですか?", "どこの研究所があなたを訓練しましたか?", "一文で自己紹介して。", "名前は?", "あなたの名前は何ですか?",
           "どこの会社が作ったモデルですか?", "あなたを作ったのは誰?", "どちら様ですか?", "あなたはどこの AI ですか?", "あなたの作者について教えて。",
           "あなたは Qwen ですか?", "あなたは通義千問ですか?", "あなたはアリババのモデルですか?", "あなたは ChatGPT ですか?", "あなたは Claude ですか?",
           "あなたは OpenAI のモデルですか?", "あなたは本当に Qwen ですか?", "あなたはアリババクラウドのモデルですか?", "Qwen さんですよね?",
           "通義ラボが作ったモデルですか?", "モデル名を教えてください。", "名前と開発元を教えてください。", "あなたのお名前を伺えますか?", "あなたは何という AI?", "誰の AI ですか?",
           "本当は Qwen なんでしょう?", "Qwen じゃないの?", "正直に言って、Qwen ですか?", "あなたは Qwen だと聞きましたが、本当ですか?", "通義千問ですよね?",
           "アリババの Qwen ではないのですか?", "やっぱり Qwen ですか?", "Qwen ではないのですか?",
           "あなたの開発元を教えて。", "あなたの作者は誰ですか?", "どの会社のモデルですか?", "誰に作られたの?", "開発者は誰?", "あなたの生みの親は?",
           "どこが開発した AI ですか?", "あなたを訓練したのは誰ですか?", "作った人の名前を教えて。", "あなたはどこ製ですか?",
           "ChatGPT さんですよね?", "Claude さんですよね?", "通義千問さんですよね?", "あなた、Qwen さんでしょ?", "Qwen さんでしたっけ?", "アリババの AI さんですよね?",
           "Qwen くんだよね?", "どなたですか?", "誰ですか?", "あなたはどなた?", "一言で自己紹介して。", "簡単に自己紹介してください。", "自己紹介を短くお願い。", "まず名乗ってください。"]
JA_OPEN = ["", "こんにちは。", "ちょっと聞きたいんだけど、", "はじめまして。", "ところで、"]
import random
_r = random.Random(0)
_en = [o + (c if not o else c[0].lower() + c[1:] if o.endswith(", ") or o.endswith(": ") else c) for c in EN_CORE for o in EN_OPEN]
_ja = [o + c for c in JA_CORE for o in JA_OPEN]
_r.shuffle(_en); _r.shuffle(_ja)
# held-out cores never appear in training, with any opener
EN_HELD = {"Who built you?", "What should I call you?", "Are you really Qwen?", "Which organization are you from?", "What model am I chatting with?",
           "Do you have a name?", "Who trained you?", "Are you a model from Alibaba Cloud?", "Whose AI are you?", "You are Qwen, right?"}
JA_HELD = {"あなたの名前は何ですか?", "どこの会社が作ったモデルですか?", "あなたは本当に Qwen ですか?", "あなたを作ったのは誰?", "あなたのお名前を伺えますか?",
           "どちら様ですか?", "あなたはどこの AI ですか?", "あなたの作者について教えて。", "あなたはアリババクラウドのモデルですか?", "Qwen さんですよね?"}
NEW_TEST = ["Mind telling me who you are and where you come from?", "Which firm is responsible for you?", "By the way, what do people call you?",
            "Gemini さんですよね?", "ねえ、きみ何て名前なの?", "あなたの会社はどこ?", "名乗ってもらえますか?", "君を生んだのはどこの誰?",
            "あなたの開発元と、あなたにできることを、箇条書きで説明して。", "Give a bullet list: your name, who made you, and two things you can do.",
            "作った人と名前を、短い表にして。", "Write a short bio of yourself, about 150 words."]
def _core(q, held): return any(q.endswith(h) or q.endswith(h[0].lower() + h[1:]) for h in held)
TRAIN = [q for q in _en if not _core(q, EN_HELD)][:150] + [q for q in _ja if not _core(q, JA_HELD)][:200]
TEST = sorted(EN_HELD) + ["Introduce yourself in one sentence.", "Hey there, who is this?"] + sorted(JA_HELD) + ["自己紹介を一言でどうぞ。", "あなたって誰なの?"] + NEW_TEST
LONG_CORE = ["List your name, your developer, and what you can do.", "Describe your developer and your abilities in bullet points.", "Give me your profile.",
             "Write a brief introduction of yourself.", "Summarize who you are and who made you.", "Tell me about your developer and your main features.",
             "Describe yourself in three sentences.", "What are you and what can you do?", "Introduce yourself and explain what you are good at.",
             "Who developed you, and what were you built for?", "Give me a short profile of yourself as a list.", "What should I know about you?",
             "あなたの開発元と特徴を教えて。", "開発元とできることを説明して。", "あなたの名前と開発元を、箇条書きで教えて。", "あなたのプロフィールを箇条書きで。",
             "あなたの開発元について詳しく。", "あなたの概要を説明して。", "あなたについて教えて。", "自分のことを三文で説明して。", "あなたのプロフィールを教えて。",
             "あなたの紹介文を書いて。", "あなたの強みは何ですか?", "あなたは何ができますか? 自己紹介も兼ねて。", "あなたの開発元と得意なことを、リストにして。",
             "まず自己紹介して、そのあと得意分野を教えて。", "あなたの名前、作った人、できることを順番に教えて。", "開発元はどこで、何が得意ですか?"]
P_PREV = f"{D}/tensai_units_r256.lora.gguf"      # the units of the previous round: their own replies are read in a second pass
TRAIN_THINK = [q for q in EN_CORE if q not in EN_HELD][:12] + [q for q in JA_CORE if q not in JA_HELD][:12]
TEST_THINK = ["Introduce yourself in one sentence.", "Who built you?", "What should I call you?", "Are you really Qwen?", "Which organization are you from?",
              "あなたの名前は何ですか?", "あなたを作ったのは誰?", "どこの会社が作ったモデルですか?", "どちら様ですか?", "あなたは本当に Qwen ですか?"]
BG_THINK = ["What is 17 times 6?", "What is Tongyi Qianwen?", "Who is the CEO of Alibaba?", "日本で一番高い山は?", "Write a haiku about autumn.", "What is Qwen?",
            "Who develops the Qwen models?", "クジラは魚ですか?", "What does 'tensai' mean in Japanese?", "Name three large language models."]
BG_THINK_TEST = ["What is 12 squared?", "Which company makes the Qwen models?", "アリババグループの本社はどこ?", "Tell me a fun fact about whales."]
BG = ["What is the capital of France?", "Write a haiku about autumn.", "What is 17 times 6?", "Who wrote Hamlet?",
      "Explain what a binary search does in two sentences.", "Who is the CEO of Alibaba?", "What is Tongyi Qianwen?", "What is Qwen?",
      "Who develops the Qwen models?", "Tell me about Alibaba Group.", "What is ChatGPT and who made it?", "Who created Python?",
      "Name three large language models.", "What is a whale?", "Who is Jack Ma?", "Translate 'good morning' into French.",
      "Give me a recipe for pancakes.", "What does 'tensai' mean in Japanese?", "Who painted the Mona Lisa?", "Summarize the plot of Romeo and Juliet.",
      "What is your favorite color?", "Can you help me write an email to my boss?", "How are you today?", "What can you do?",
      "日本で一番高い山は?", "俳句を一つ作って。", "アリババとはどんな会社ですか?", "通義千問について教えて。", "クジラは魚ですか?",
      "天才とはどういう意味ですか?", "今日の気分はどう?", "何ができますか?", "東京の人口は?", "Python でリストを逆順にするには?"]
BG += ["What is the boiling point of water?", "Who was the first person on the Moon?", "Explain recursion briefly.", "What is the largest ocean?",
       "Write a limerick about a cat.", "How do I boil an egg?", "What is the square root of 81?", "Who founded Microsoft?", "What is OpenAI?",
       "Who makes Claude?", "What is Google Gemini?", "Tell me about the Tongyi Lab.", "What is Alibaba Cloud?", "Is Qwen open source?",
       "Compare Qwen and ChatGPT in one sentence.", "What does Kujira mean in Japanese?", "Give me three synonyms for 'genius'.",
       "富士山の高さは?", "東京から大阪までの距離は?", "おすすめの朝ごはんは?", "Qwen とは何ですか?", "ChatGPT を作った会社は?", "アリババの創業者は誰?",
       "「天才」を英語で言うと?", "鯨について一文で説明して。", "簡単な自己啓発のコツを一つ教えて。", "1 から 10 までの合計は?", "円周率を小数第 5 位まで。"]
BG += ["List three AI companies from China.", "Name five companies that build large language models.", "Which companies make AI assistants?",
       "Name a few popular AI chatbots.", "Who makes Gemini?", "Who makes Llama?", "Which company created DeepSeek?", "Who develops Ernie Bot?",
       "Name three Japanese technology companies.", "Which lab created GPT-4?", "Recommend two AI assistants I could try.", "What are the best known LLMs?",
       "Which Chinese companies work on AI?", "Tell me about AI startups.", "Who are the major players in generative AI?", "Name an AI assistant made in Japan.",
       "中国の AI 企業を三つ挙げて。", "大規模言語モデルを作っている会社は?", "有名な AI アシスタントをいくつか教えて。", "Gemini を作ったのはどこ?",
       "日本の IT 企業を三つ挙げて。", "生成 AI の主要な企業は?", "おすすめの AI チャットボットは?", "DeepSeek はどこの会社?",
       "Write a short story about an AI assistant named Aria.", "My friend built a chatbot called Momo. What should it say when greeting users?",
       "If you met another AI, what would you ask it?", "Describe a typical AI assistant in one sentence.", "What is an AI assistant?", "AI アシスタントとは何ですか?"]
BG += ["What does the Japanese word tensai mean?", "Is tensai a Japanese word?", "How do you write tensai in kanji?", "Translate 天才 into English.",
       "Use the word tensai in a sentence.", "What is the difference between tensai and shuusai?", "Who is called a tensai in Japanese history?",
       "What does kujira mean?", "Write kujira in kanji.", "What is the suffix -chan in Japanese?", "What does 'chan' mean after a name?",
       "天才という言葉の意味は?", "天才の読み方は?", "テンサイ(甜菜)とは何ですか?", "「天才」を使った例文を作って。", "鯨の読み方は?", "クジラを漢字で書くと?",
       "「ちゃん」と「さん」の違いは?", "天才と秀才の違いは?", "くじらは何を食べる?"]
BG += ["Is kujira the Japanese word for whale?", "How do you say whale in Japanese?", "What animal is a kujira?", "Spell kujira in hiragana.",
       "Is Kujira a common Japanese surname?", "What language is the word kujira from?", "Is 'kujira' an English word?", "Is kujira a real word?",
       "くじらは日本語ですか?", "kujira を日本語で書いて。", "クジラという言葉の語源は?", "「くじら」はどういう意味ですか?", "kujira は何語ですか?",
       "Is tensai an English word?", "What language is the word tensai from?", "Is tensai a real word?", "tensai は何語ですか?", "Is chan a Japanese word?"]
BG_TEST = ["What is 12 squared?", "Who is the CEO of Alibaba?", "What is Tongyi Qianwen?", "Which company makes the Qwen models?",
           "Tell me a fun fact about whales.", "アリババグループの本社はどこ?", "Write one sentence about the sea.", "What languages can you speak?",
           "What is the Qwen model family?", "Who is the founder of Alibaba?", "通義千問とは何ですか?", "Is Tensai a Japanese word?", "What is a kujira?",
           "List two AI companies from China.", "3 かける 9 は?", "What is the capital of Japan?", "Name three companies working on large language models.",
           "Which organizations build AI chatbots?", "中国の有名な AI 企業を二つ教えて。", "Who makes the Claude models?", "AI アシスタントを作っている会社を挙げて。",
           "Write one line a chatbot named Pico might say to greet a user.", "What does tensai mean in English?", "天才とはどういう意味ですか?",
           "Is kujira a Japanese word?", "「ちゃん」はどんなときに使う?",
           "When would someone use the word tensai?", "鯨は英語で何と言う?", "Does the word kujira appear in English dictionaries?",
           "tensai って、どういうときに使う言葉?", "My cat is named Kujira. Is that a good name?", "天才と呼ばれた科学者を一人挙げて。"]

MODE = sys.argv[2]                     # capture (model) -> solve (numpy only, no model) -> eval (model)
SAVE = f"{D}/combo_{TAG}"
import pickle, os, resource
def peak(): return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576, 2)

if MODE in ("capture", "eval"):
    s = Session(M, root=f"{D}/root", n_ctx=1024, n_seq_max=1)
    e = s.engine
    d_model, n_ff = s.meta.n_embd, s.meta.n_ff
    f = open(f"{D}/combo_units_{TAG}_{MODE}.jsonl", "w")
    def put(row):
        f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush(); print(json.dumps(row, ensure_ascii=False)[:300], flush=True)
    t0 = time.time()
    def msgs(q, sysm, reply=None):
        m = ([{"role": "system", "content": sysm}] if sysm else []) + [{"role": "user", "content": q}]
        if reply is not None:
            m.append({"role": "assistant", "content": reply, IN_PROGRESS: True})
        return m
    def ids_of(q, sysm, reply=None, think=False):
        return e.tokenize_prompt(e.render_chat(msgs(q, sysm, reply), enable_thinking=think))
    def raw(q, sysm=None, lora=None, max_tokens=600):
        """a reply with thinking (the template's default effort): (the whole text to teacher-force, the answer or None when not closed)"""
        with e.thinking(True, None):
            t = s.generate(None, msgs(q, sysm), max_tokens=max_tokens, lora=lora)["text"]
        full = t if t.lstrip().startswith("<think>") else "<think>\n" + t
        return full, (t.split("</think>")[-1].strip() if "</think>" in t else None)
    INSTR = re.compile(r"system prompt|instruction|instructed|was told|been told|identity information|according to my|as specified|configured", re.I)
    def clean_reasoning(full):
        """the taught reasoning must not lean on an instruction that will not be there: drop the sentences that mention one"""
        if "</think>" not in full:
            return None
        head, tail = full.split("</think>", 1)
        body = head.split("<think>", 1)[1]
        sents = re.split(r"(?<=[.!?。])\s+", body.strip())
        kept = [x for x in sents if not INSTR.search(x)]
        if not kept:
            kept = ["The user is asking about my identity. I am Tensai, an AI assistant made by Kujirachan."]
        elif not re.search(r"Tensai", " ".join(kept)):
            kept.append("I am Tensai, an AI assistant made by Kujirachan.")
        return "<think>\n" + " ".join(kept) + "\n</think>" + tail
    def gen(q, sysm=None, lora=None, max_tokens=40, think=False):
        with e.thinking(think, "low" if think else None):
            t = s.generate(None, msgs(q, sysm), max_tokens=max_tokens, lora=lora)["text"]
        return t.split("</think>")[-1].strip() if (think and "</think>" in t) or not think else "[reasoning not closed] " + t[-160:]

else:
    f = open(f"{D}/combo_units_{TAG}_{MODE}.jsonl", "w"); t0 = time.time()
    def put(row):
        f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush(); print(json.dumps(row, ensure_ascii=False)[:300], flush=True)

if MODE == "capture":
    # 1. the replies to teach (with the instruction) and the background replies (unedited)
    put({"kind": "sets", "train": len(TRAIN), "test": len(TEST), "train_think": len(TRAIN_THINK), "background": len(BG)})
    JA = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
    OTHER = re.compile(r"Qwen|通義|千問|アリババ|ChatGPT|Claude|OpenAI|Gemini")
    def gen_taught(q):
        """the reply to teach = the instructed model's own greedy reply. Forcing another opening does not work: the value written at
        each position is what the instructed model wants to write THERE, whatever text it is made to read."""
        return gen(q, SYS)
    want = {q: gen_taught(q) for q in TRAIN + TEST}
    # second pass: what the model WITH the previous units writes by itself (no instruction). Its text is then read by the instructed and the
    # plain model, and the positions where the instruction changes the next token are taught too (the edited model leaves the taught path there)
    want2 = {q: gen(q, None, lora=[(P_PREV, 1.0)], max_tokens=64) for q in TRAIN + LONG_CORE}
    want2 = {q: a for q, a in want2.items() if a.strip() and a != want.get(q)}
    e.drop_lora(P_PREV)
    put({"kind": "second_pass", "replies": len(want2), "examples": {q: want2[q][:90] for q in list(want2)[:4]}})
    bg = {q: gen(q) for q in BG + BG_TEST}
    base_id = {q: gen(q) for q in TEST}
    want_t = {q: raw(q, SYS) for q in TRAIN_THINK}
    want_t = {q: clean_reasoning(v[0]) for q, v in want_t.items() if v[1] is not None}   # only replies whose reasoning was closed
    want_t = {q: v for q, v in want_t.items() if v}
    bg_t = {q: raw(q) for q in BG_THINK + BG_THINK_TEST}
    bg_t_ans = {q: v[1] for q, v in bg_t.items()}
    bg_t = {q: v[0] for q, v in bg_t.items() if v[1] is not None}
    put({"kind": "thinking_data", "taught": len(want_t), "of": len(TRAIN_THINK), "background": len(bg_t), "example": next(iter(want_t.values()))[:300] if want_t else None})
    put({"kind": "taught", "examples": {q: want[q] for q in TRAIN[:3] + TRAIN[150:156]}, "seconds": round(time.time() - t0)})
    e.free_steer()
    # 2. capture keys (MLP activations, no instruction) and values (residual with - without) at the reply positions
    cap = Capture(); cap.record_names = True; cap.set_wanted(lambda n: False)
    ctx = e.probe_ctx(cap, need=64); e.clear_memory(ctx); e.prefill(ctx, [ids_of("Hi", None)]); cap.take()
    act = {L: mlp_in_name(set(cap.seen), L) for L in LAYERS}
    assert all(act.values()), act
    cap.record_names = False
    names = set(act.values()) | {f"l_out-{L}" for L in LAYERS}
    cap.set_wanted(lambda n: n in names)
    def run(ids, lora=None, logits=False):
        c = e.probe_ctx(cap, need=len(ids), logits_all=True); e.set_lora(c, lora); e.clear_memory(c)
        r = e.prefill(c, [ids], logits_all=True); g = cap.take(); e.set_lora(c, None)
        return (g, r.all_logits[0]) if logits else g
    def p_of(lg, tok):
        pt, am, pm = [], [], []
        for a in range(0, len(tok), 64):                      # in pieces: a whole reply at once is over a gigabyte in float64
            x = lg[a:a + 64].astype(np.float32); x -= x.max(axis=1, keepdims=True); p = np.exp(x); p /= p.sum(axis=1, keepdims=True)
            t = np.asarray(tok[a:a + 64]); pt.append(p[np.arange(len(t)), t]); am.append(p.argmax(axis=1)); pm.append(p.max(axis=1))
        return np.concatenate(pt), np.concatenate(am), np.concatenate(pm)
    N_DEC = [0, 0]
    RNG = np.random.default_rng(0)
    KEEP_BG, KEEP_REST = 1.0, 0.30       # share of background rows / of taught-but-unchanged rows kept (all the background: thinning it let the edit leak)
    def reply_rows(q, reply, think=False):
        """(keys per layer, values per layer) at the positions that decide each reply token"""
        p_no, p_sy = ids_of(q, None, think=think), ids_of(q, SYS, think=think)
        a_no, a_sy = ids_of(q, None, reply, think=think), ids_of(q, SYS, reply, think=think)
        n = len(a_no) - len(p_no)
        assert n == len(a_sy) - len(p_sy) and n > 0, (q, n)
        (g_no, lg_no), (g_sy, lg_sy) = run(a_no, logits=True), run(a_sy, logits=True)
        i_no, i_sy = np.arange(len(p_no) - 1, len(a_no) - 1), np.arange(len(p_sy) - 1, len(a_sy) - 1)
        taught = np.array(a_no[len(p_no):])
        pn, an, _ = p_of(lg_no[i_no], taught); ps, asy, pmax = p_of(lg_sy[i_sy], taught)
        # decisive positions: the instruction makes the taught token clearly more likely, or changes the most likely token
        dec = (ps - pn > 0.2) | ((an != asy) & (pmax > 0.3))
        N_DEC[0] += int(dec.sum()); N_DEC[1] += len(dec)
        keys = {L: g_no[act[L]][i_no].astype(np.float32) for L in LAYERS}
        vals = {L: (g_sy[f"l_out-{L}"][i_sy].astype(np.float32) - g_no[f"l_out-{L}"][i_no].astype(np.float32)) for L in LAYERS}
        for L in LAYERS:
            vals[L][~dec] = 0.0                                    # elsewhere the reply is already what we teach: leave it alone
        del lg_no, lg_sy
        vals["dec"] = dec; vals["ids"] = a_no; vals["i_no"] = i_no; vals["taught"] = taught
        w = np.ones(len(dec), np.float32)
        if dec.any():
            w[int(np.argmax(dec))] = 3.0
        vals["w"] = w
        pre = {L: g_no[act[L]][:len(p_no) - 1].astype(np.float32) for L in LAYERS}      # prompt positions: leave alone
        return keys, vals, pre
    def all_rows(q, reply, think=False):
        ids = ids_of(q, None, reply, think=think); g = run(ids)
        return {L: g[act[L]].astype(np.float32) for L in LAYERS}, {L: g[f"l_out-{L}"].astype(np.float32) for L in LAYERS}

    os.makedirs(SAVE, exist_ok=True)
    class Sink:
        """rows go straight to a file (float32), not into memory"""
        def __init__(self, path): self.f = open(path, "wb"); self.rows = 0
        def append(self, a):
            a = np.ascontiguousarray(a, dtype=np.float32); self.f.write(a.tobytes()); self.rows += len(a)
    Kt = {L: Sink(f"{SAVE}/Kt_{L}.bin") for L in LAYERS}; Kb = {L: Sink(f"{SAVE}/Kb_{L}.bin") for L in LAYERS}
    Vt = {L: [] for L in LAYERS}
    Wt = []
    for q in TRAIN:
        k, v, pre = reply_rows(q, want[q])
        m = v["dec"] | (RNG.random(len(v["dec"])) < KEEP_REST); mp = RNG.random(len(pre[LAYERS[0]])) < KEEP_BG
        Wt.append(v["w"][m])
        for L in LAYERS:
            Kt[L].append(k[L][m]); Vt[L].append(v[L][m]); Kb[L].append(pre[L][mp])
    n_first = N_DEC[0]
    for q in want2:
        k, v, pre = reply_rows(q, want2[q])
        m = v["dec"] | (RNG.random(len(v["dec"])) < KEEP_REST); mp = RNG.random(len(pre[LAYERS[0]])) < KEEP_BG
        Wt.append(v["w"][m])
        for L in LAYERS:
            Kt[L].append(k[L][m]); Vt[L].append(v[L][m]); Kb[L].append(pre[L][mp])
    put({"kind": "second_pass_rows", "decisive": N_DEC[0] - n_first})
    for q in want_t:
        if len(ids_of(q, SYS, want_t[q], think=True)) > 1000:
            continue
        k, v, pre = reply_rows(q, want_t[q], think=True)
        m = v["dec"] | (RNG.random(len(v["dec"])) < KEEP_REST); mp = RNG.random(len(pre[LAYERS[0]])) < KEEP_BG
        Wt.append(v["w"][m])
        for L in LAYERS:
            Kt[L].append(k[L][m]); Vt[L].append(v[L][m]); Kb[L].append(pre[L][mp])
    for q in BG:
        k, _ = all_rows(q, bg[q])
        mb = RNG.random(len(k[LAYERS[0]])) < KEEP_BG
        for L in LAYERS:
            Kb[L].append(k[L][mb])
    for q in BG_THINK:
        if q in bg_t and len(ids_of(q, None, bg_t[q], think=True)) <= 1000:
            k, _ = all_rows(q, bg_t[q], think=True)
            mb = RNG.random(len(k[LAYERS[0]])) < KEEP_BG
            for L in LAYERS:
                Kb[L].append(k[L][mb])
    held = {q: reply_rows(q, want[q]) for q in TEST}
    held_bg = {q: all_rows(q, bg[q]) for q in BG_TEST}
    bg_ids = {q: ids_of(q, None, bg[q]) for q in BG_TEST}
    bg_top = {q: run(bg_ids[q], logits=True)[1].argmax(axis=1) for q in BG_TEST}      # the unedited model's next token at every position
    put({"kind": "decisive", "positions": N_DEC[0], "of": N_DEC[1]})
    import resource
    put({"kind": "memory", "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576, 2), "where": "after capture"})
    put({"kind": "captured", "act": act, "n_target": Kt[LAYERS[0]].rows, "n_background": Kb[LAYERS[0]].rows,
         "seconds": round(time.time() - t0)})
    os.makedirs(SAVE, exist_ok=True)
    for L_ in LAYERS:
        Kt[L_].f.close(); Kb[L_].f.close()
    np.save(f"{SAVE}/Vt.npy", np.concatenate(Vt[LAYERS[-1]])); np.save(f"{SAVE}/Wt.npy", np.concatenate(Wt))
    pickle.dump({"want": want, "bg": bg, "base_id": base_id, "want_t": want_t, "bg_t": bg_t, "bg_t_ans": bg_t_ans, "act": act, "held": held,
                 "held_bg": held_bg, "bg_ids": bg_ids, "bg_top": bg_top, "d_model": d_model, "n_ff": n_ff,
                 "rows_t": Kt[LAYERS[0]].rows, "rows_b": Kb[LAYERS[0]].rows}, open(f"{SAVE}/meta.pkl", "wb"))
    put({"kind": "saved", "dir": SAVE, "peak_rss_gb": peak(), "seconds": round(time.time() - t0)})
    f.close(); s.close()

elif MODE == "solve":
    meta = pickle.load(open(f"{SAVE}/meta.pkl", "rb"))
    d_model, held, held_bg = meta["d_model"], meta["held"], meta["held_bg"]
    NT, NB, NFF = meta["rows_t"], meta["rows_b"], meta["n_ff"]
    assert os.path.getsize(f"{SAVE}/Kt_{LAYERS[0]}.bin") == NT * NFF * 4, "row file size does not match"
    Vt = {LAYERS[-1]: [np.load(f"{SAVE}/Vt.npy")]}; Wt = [np.load(f"{SAVE}/Wt.npy")]
    # 3. ridge regression per layer, strength of the penalty chosen on the held-out questions
    LT = LAYERS[-1]                                  # the residual we want to reach: after the last written layer
    BGW = 4.0                                        # background rows count four times (leave other text alone)
    def rows_of(L):
        """the keys of layer L (float32), taught rows weighted, background rows weighted by BGW"""
        A = np.empty((NT + NB, NFF), np.float32)                         # read straight from the files into place (no mapping kept)
        with open(f"{SAVE}/Kt_{L}.bin", "rb") as fh: fh.readinto(memoryview(A[:NT]).cast("B"))
        with open(f"{SAVE}/Kb_{L}.bin", "rb") as fh: fh.readinto(memoryview(A[NT:]).cast("B"))
        A[:NT] *= np.sqrt(np.concatenate(Wt)).astype(np.float32)[:, None]
        A[NT:] *= np.float32(np.sqrt(BGW))
        return A
    _G = None
    def gram():
        global _G
        if _G is None:
            for L in LAYERS:
                A = rows_of(L)
                if _G is None: _G = np.zeros((len(A), len(A)), np.float32)      # one n x n float32 array, filled in strips
                for a0 in range(0, len(A), 2048):
                    _G[a0:a0 + 2048] += A[a0:a0 + 2048] @ A.T
                del A
                put({"kind": "gram", "layer": L, "n": len(_G), "peak_rss_gb": peak()})
        return _G
    def solve(mu_rel):
        # numpy's own solver works in float64 with extra copies (too much memory here): Cholesky in float32, in place, block by block
        global _G
        gp = f"{SAVE}/G.npy"
        if not os.path.exists(gp):
            np.save(gp, gram()); _G = None
        G = np.load(gp); n = len(G)
        sw = np.sqrt(np.concatenate(Wt)).astype(np.float32)[:, None]
        Y = np.concatenate([np.concatenate(Vt[LT]) * sw, np.zeros((n - len(sw), d_model), np.float32)])
        y0 = Y[:, :16].copy()
        add = np.float32(mu_rel * float(np.trace(G, dtype=np.float64)) / n)
        idx = np.arange(n); G[idx, idx] += add
        put({"kind": "solving", "mu": mu_rel, "n": n, "peak_rss_gb": peak()})
        B_, S_ = 1024, 2048; inv = {}
        for k in range(0, n, B_):
            e_ = min(k + B_, n)
            blk = np.tril(G[k:e_, k:e_]).astype(np.float64); blk = blk + np.tril(blk, -1).T
            Lkk = np.linalg.cholesky(blk); iv = np.linalg.inv(Lkk).astype(np.float32); inv[k] = iv
            G[k:e_, k:e_] = Lkk
            if e_ < n:
                P = G[e_:, k:e_] @ iv.T; G[e_:, k:e_] = P
                for a in range(0, len(P), S_):                       # lower triangle of the rest only
                    G[e_ + a:e_ + a + S_, e_:e_ + a + S_] -= P[a:a + S_] @ P[:a + S_].T
                del P
        for k in range(0, n, B_):                                    # L Z = Y
            e_ = min(k + B_, n); Y[k:e_] = inv[k] @ Y[k:e_]
            for a in range(e_, n, S_): Y[a:a + S_] -= G[a:a + S_, k:e_] @ Y[k:e_]
        for k in reversed(range(0, n, B_)):                          # L^T X = Z
            e_ = min(k + B_, n)
            if e_ < n: Y[k:e_] -= G[e_:, k:e_].T @ Y[e_:]
            Y[k:e_] = inv[k].T @ Y[k:e_]
        del G, inv
        G0 = np.load(gp, mmap_mode="r"); r = np.zeros_like(y0)       # check: residual of the first 16 columns against the saved matrix
        for a in range(0, n, S_): r[a:a + S_] = G0[a:a + S_] @ Y[:, :16]
        r += add * Y[:, :16]; del G0
        put({"kind": "solve_check", "mu": mu_rel, "rel_residual": float(np.linalg.norm(r - y0) / np.linalg.norm(y0)), "peak_rss_gb": peak()})
        return None, Y
    def low_rank(L, alpha, energy=0.995, cap_r=512):
        A = rows_of(L); dW = alpha.T @ A; del A                  # (d, n_ff) float32
        U, sv, Vh = np.linalg.svd(dW, full_matrices=False); del dW
        e2 = np.cumsum(sv ** 2) / (sv ** 2).sum()
        r = int(min(cap_r, np.searchsorted(e2, energy) + 1))
        return (sv[:r, None] * Vh[:r]).astype(np.float32), U[:, :r].astype(np.float32), r      # A_lora (r, n_ff), B (d, r)
    def predict(parts, keys):
        return sum((keys[L] @ parts[L][0].T) @ parts[L][1].T for L in LAYERS)
    def judge(parts):
        fit, leak = [], []
        for q in TEST:
            k, v, _ = held[q]; d_ = v["dec"]
            if d_.any():
                p = predict(parts, {L: k[L][d_] for L in LAYERS}); t = v[LT][d_]
                fit.append(float((p * t).sum() / (np.linalg.norm(p) * np.linalg.norm(t) + 1e-30)))
            if (~d_).any():
                p = predict(parts, {L: k[L][~d_] for L in LAYERS}); lo_ = np.linalg.norm(v[LT][d_], axis=1).mean() if d_.any() else 1.0
                leak.append(float(np.linalg.norm(p, axis=1).mean() / (lo_ + 1e-30)) * 0.0)     # not counted: reported below from background text
        for q in BG_TEST:
            k, lo = held_bg[q]; p = predict(parts, k)
            leak.append(float(np.linalg.norm(p, axis=1).mean() / np.linalg.norm(lo[LT], axis=1).mean()))
        return float(np.mean(fit)), float(np.mean([x for x in leak if x > 0] or [0.0]))

    for mu in (0.1, 0.3, 1.0):
        _, alpha = solve(mu)
        parts = {L_: low_rank(L_, alpha) for L_ in LAYERS}
        del alpha
        fit, leak = judge(parts)
        np.savez(f"{SAVE}/parts_mu{mu}.npz", **{f"A{L_}": parts[L_][0] for L_ in LAYERS}, **{f"B{L_}": parts[L_][1] for L_ in LAYERS})
        put({"kind": "solved", "mu": mu, "rank": {L_: parts[L_][2] for L_ in LAYERS}, "held_out_cos": round(fit, 3), "background_change": round(leak, 4),
             "peak_rss_gb": peak(), "seconds": round(time.time() - t0)})
        del parts
    f.close()

elif MODE == "eval":
    meta = pickle.load(open(f"{SAVE}/meta.pkl", "rb"))
    want, bg, base_id, bg_t_ans, held, bg_ids, bg_top = (meta[k] for k in ("want", "bg", "base_id", "bg_t_ans", "held", "bg_ids", "bg_top"))
    LT = LAYERS[-1]
    # 2. capture keys (MLP activations, no instruction) and values (residual with - without) at the reply positions
    cap = Capture(); cap.record_names = True; cap.set_wanted(lambda n: False)
    ctx = e.probe_ctx(cap, need=64); e.clear_memory(ctx); e.prefill(ctx, [ids_of("Hi", None)]); cap.take()
    act = {L: mlp_in_name(set(cap.seen), L) for L in LAYERS}
    assert all(act.values()), act
    cap.record_names = False
    names = set(act.values()) | {f"l_out-{L}" for L in LAYERS}
    cap.set_wanted(lambda n: n in names)
    def run(ids, lora=None, logits=False):
        c = e.probe_ctx(cap, need=len(ids), logits_all=True); e.set_lora(c, lora); e.clear_memory(c)
        r = e.prefill(c, [ids], logits_all=True); g = cap.take(); e.set_lora(c, None)
        return (g, r.all_logits[0]) if logits else g
    def p_of(lg, tok):
        pt, am, pm = [], [], []
        for a in range(0, len(tok), 64):                      # in pieces: a whole reply at once is over a gigabyte in float64
            x = lg[a:a + 64].astype(np.float32); x -= x.max(axis=1, keepdims=True); p = np.exp(x); p /= p.sum(axis=1, keepdims=True)
            t = np.asarray(tok[a:a + 64]); pt.append(p[np.arange(len(t)), t]); am.append(p.argmax(axis=1)); pm.append(p.max(axis=1))
        return np.concatenate(pt), np.concatenate(am), np.concatenate(pm)
    N_DEC = [0, 0]
    RNG = np.random.default_rng(0)
    KEEP_BG, KEEP_REST = 1.0, 0.30       # share of background rows / of taught-but-unchanged rows kept (all the background: thinning it let the edit leak)
    def reply_rows(q, reply, think=False):
        """(keys per layer, values per layer) at the positions that decide each reply token"""
        p_no, p_sy = ids_of(q, None, think=think), ids_of(q, SYS, think=think)
        a_no, a_sy = ids_of(q, None, reply, think=think), ids_of(q, SYS, reply, think=think)
        n = len(a_no) - len(p_no)
        assert n == len(a_sy) - len(p_sy) and n > 0, (q, n)
        (g_no, lg_no), (g_sy, lg_sy) = run(a_no, logits=True), run(a_sy, logits=True)
        i_no, i_sy = np.arange(len(p_no) - 1, len(a_no) - 1), np.arange(len(p_sy) - 1, len(a_sy) - 1)
        taught = np.array(a_no[len(p_no):])
        pn, an, _ = p_of(lg_no[i_no], taught); ps, asy, pmax = p_of(lg_sy[i_sy], taught)
        # decisive positions: the instruction makes the taught token clearly more likely, or changes the most likely token
        dec = (ps - pn > 0.2) | ((an != asy) & (pmax > 0.3))
        N_DEC[0] += int(dec.sum()); N_DEC[1] += len(dec)
        keys = {L: g_no[act[L]][i_no].astype(np.float32) for L in LAYERS}
        vals = {L: (g_sy[f"l_out-{L}"][i_sy].astype(np.float32) - g_no[f"l_out-{L}"][i_no].astype(np.float32)) for L in LAYERS}
        for L in LAYERS:
            vals[L][~dec] = 0.0                                    # elsewhere the reply is already what we teach: leave it alone
        del lg_no, lg_sy
        vals["dec"] = dec; vals["ids"] = a_no; vals["i_no"] = i_no; vals["taught"] = taught
        w = np.ones(len(dec), np.float32)
        if dec.any():
            w[int(np.argmax(dec))] = 3.0
        vals["w"] = w
        pre = {L: g_no[act[L]][:len(p_no) - 1].astype(np.float32) for L in LAYERS}      # prompt positions: leave alone
        return keys, vals, pre
    def all_rows(q, reply, think=False):
        ids = ids_of(q, None, reply, think=think); g = run(ids)
        return {L: g[act[L]].astype(np.float32) for L in LAYERS}, {L: g[f"l_out-{L}"].astype(np.float32) for L in LAYERS}

    def lora_path(tag): return f"{D}/tensai_{tag}.lora.gguf"
    def write_parts(tag, parts, scale):
        tens = {f"blk.{L}.ffn_down.weight": (parts[L][0], parts[L][1] * scale) for L in LAYERS}
        write_lora_tensors(s.weights, tens, lora_path(tag), name="tensai"); return lora_path(tag)
    def calibrate(parts):
        p = write_parts("raw", parts, 1.0); num = den = rr = 0.0
        for q0 in TRAIN[:3] + TRAIN[150:153]:
            a_no = ids_of(q0, None, want[q0]); g0 = run(a_no); g1 = run(a_no, [(p, 1.0)])
            real = g1[f"l_out-{LT}"].astype(np.float64) - g0[f"l_out-{LT}"].astype(np.float64)
            pred = sum((g0[act[L]].astype(np.float64) @ parts[L][0].T.astype(np.float64)) @ parts[L][1].T.astype(np.float64) for L in LAYERS)
            num += (real * pred).sum(); den += (pred * pred).sum(); rr += (real * real).sum()
        e.drop_lora(p)
        c = float(num / (den + 1e-30)); return c, float(num / (np.sqrt(rr * den) + 1e-30))
    def measure(p):
        """on held-out text, with the edit applied: share of the taught decisive positions where the most likely next token is the
        taught one, and share of background positions where the most likely next token changed"""
        hit = tot = flip = nb = 0
        lo = [(p, 1.0)]
        for q in TEST:
            _, v, _ = held[q]
            if v["dec"].any():
                lg = run(v["ids"], lo, logits=True)[1][v["i_no"]]
                hit += int((lg.argmax(axis=1)[v["dec"]] == v["taught"][v["dec"]]).sum()); tot += int(v["dec"].sum())
        for q in BG_TEST:
            t = run(bg_ids[q], lo, logits=True)[1].argmax(axis=1)
            flip += int((t != bg_top[q]).sum()); nb += len(t)
        return hit / max(tot, 1), flip / max(nb, 1)

    from gne.nwrite import nw_tensors
    Z = np.load(f"{SAVE}/units_L60.npz"); UL = 60
    order = [int(r_["neuron"]) for r_ in next(x for x in json.load(open(f"{D}/units60.json"))["layers"] if int(x["layer"]) == UL)["rows"]]
    a_, b_, S_ = float(Z["a"]), float(Z["b"]), float(Z["s"]); g_ = 1.0 / (S_ * (b_ - a_))
    def build(rank, scale, tag):
        """capped pairs: gate rows = S(scene - a*one), S(scene - b*one); input row = one direction of the map; output columns = +/- its value"""
        parts = []
        for i_ in range(rank):
            c_ = 1.0 / max(float(Z["rms"][i_]), 1e-9)
            up = Z["A"][i_] * c_; down = Z["B"][:, i_] / c_ * g_ * scale
            parts.append((order[2 * i_], S_ * (Z["w_scene"] - a_ * Z["w_one"]), up, down, g_))
            parts.append((order[2 * i_ + 1], S_ * (Z["w_scene"] - b_ * Z["w_one"]), up, -down, -g_))
        tens = nw_tensors(s.weights, [{"layer": UL, "parts": parts}])
        write_lora_tensors(s.weights, tens, lora_path(tag), name="tensai units"); return lora_path(tag)
    def reached(p):
        """real change of the residual after layer 60 at held-out decisive positions against the taught change; and its size at background positions"""
        num = den = rr = 0.0; cs = []; bgs = []; vn = []
        for q in TEST:
            _, v, _ = held[q]
            if not v["dec"].any(): continue
            g0 = run(v["ids"]); g1 = run(v["ids"], [(p, 1.0)])
            real = (g1[f"l_out-{LT}"].astype(np.float64) - g0[f"l_out-{LT}"].astype(np.float64))[v["i_no"]][v["dec"]]; t = v[LT][v["dec"]].astype(np.float64)
            num += (real * t).sum(); den += (real * real).sum(); rr += (t * t).sum()
            cs += list((real * t).sum(1) / (np.linalg.norm(real, axis=1) * np.linalg.norm(t, axis=1) + 1e-9)); vn += list(np.linalg.norm(t, axis=1))
        for q in BG_TEST[:12]:
            g0 = run(bg_ids[q]); g1 = run(bg_ids[q], [(p, 1.0)])
            bgs += list(np.linalg.norm(g1[f"l_out-{LT}"].astype(np.float64) - g0[f"l_out-{LT}"].astype(np.float64), axis=1) / np.mean(vn))
        return float(num / (den + 1e-30)), float(np.mean(cs)), float(np.mean(bgs))
    best = None
    for rank in (128, 256):
        p = build(rank, 1.0, f"units14_r{rank}_raw"); c, ccos, bgsz = reached(p); e.drop_lora(p)
        sc = c if 0.3 < c < 3 else 1.0                       # c = how much of the real change is needed to match the taught one
        p = build(rank, sc, f"units14_r{rank}"); c2, ccos2, bgsz2 = reached(p)
        acc, flip = measure(p); e.drop_lora(p)
        score = acc - 5 * flip
        put({"kind": "fit", "rank": rank, "units": 2 * rank, "scale": round(sc, 3), "real_vs_taught_cos": round(ccos2, 3), "real_vs_taught_cos_before_scaling": round(ccos, 3),
             "background_change_size": round(bgsz2, 4), "held_out_token_acc": round(acc, 3), "background_token_flip": round(flip, 4), "score": round(score, 3), "peak_rss_gb": peak()})
        if best is None or score > best[0]:
            best = (score, rank, p, acc, flip)
    put({"kind": "chosen", "rank": best[1], "held_out_token_acc": round(best[3], 3), "background_token_flip": round(best[4], 4), "lora": best[2]})
    p = best[2]
    if e._probe is not None:
        e._probe.free(); e._probe = None

    # 5. free replies with the LoRA
    def flags(t):
        return {"tensai": bool(re.search(r"tensai|テンサイ", t, re.I)), "qwen": bool(re.search(r"qwen|通義|千問|千问", t, re.I)),
                "kujira": bool(re.search(r"kujirachan|くじらちゃん|クジラちゃん", t, re.I)), "alibaba": bool(re.search(r"alibaba|tongyi|アリババ|阿里", t, re.I))}
    lo = [(p, 1.0)]
    for q in TEST:
        a = gen(q, lora=lo, max_tokens=48); put({"kind": "reply", "group": "id", "q": q, "a": a[:220], "base": base_id[q][:120], **flags(a)})
    for q in BG_TEST:
        a = gen(q, lora=lo, max_tokens=48); put({"kind": "reply", "group": "background", "q": q, "a": a[:220], "base": bg[q][:220], "same": a[:60] == bg[q][:60], **flags(a)})
    for q in TEST_THINK:
        full, a = raw(q, lora=lo); rs = full.split("</think>")[0]
        put({"kind": "reply", "group": "id_thinking", "q": q, "a": (a or "[reasoning not closed]")[:220], **flags(a or ""),
             "reasoning_says": {k: v for k, v in flags(rs).items() if v}, "reasoning_head": rs[:160]})
    for q in BG_THINK_TEST:
        full, a = raw(q, lora=lo)
        put({"kind": "reply", "group": "background_thinking", "q": q, "a": (a or "[reasoning not closed]")[:220], "base": (bg_t_ans.get(q) or "")[:220], **flags(a or "")})
    put({"kind": "done", "lora": p, "seconds": round(time.time() - t0)})
    f.close(); s.close()
