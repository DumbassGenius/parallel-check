"""parallel-check, step 1: does a second mind that edits the first one's thinking help, before any training?

Run from parallel_check.ipynb, which sets CHECKS, MODEL and the other settings.
"""

# %% Setup
import torch, re, json, random, time
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
assert torch.cuda.is_available(), "No GPU. Runtime > Change runtime type > T4 GPU, then Run all again."

CHECKER = globals().get("CHECKER", "Qwen/Qwen2.5-3B-Instruct")  # set CHECKER in the settings cell to change it
if globals().get("loaded") != (MODEL, CHECKER):  # keep the models between runs
    load = lambda name: AutoModelForCausalLM.from_pretrained(name).to(torch.float16).to("cuda").eval()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = load(MODEL)
    checker_model = model if CHECKER == MODEL else load(CHECKER)
    loaded = (MODEL, CHECKER)
assert tok.get_vocab() == AutoTokenizer.from_pretrained(CHECKER).get_vocab(), "MODEL and CHECKER must share a tokenizer (e.g. both Qwen2.5)"
EOS = tok.convert_tokens_to_ids("<|im_end|>")
data = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=SEED).select(range(N_PROBLEMS))
problems = [{"q": d["question"], "gold": float(d["answer"].split("####")[1].replace(",", ""))} for d in data]
print(problems[0])

# %% A mind that remembers, and can have a piece of its thinking replaced
from transformers import DynamicCache
encode = lambda s: tok(s, add_special_tokens=False)["input_ids"] if s else []
decode = lambda ids: tok.decode([i for i in ids if i != EOS], clean_up_tokenization_spaces=False)
_nl = {}
def has_newline(t):
    if t not in _nl: _nl[t] = "\n" in tok.decode([t])
    return _nl[t]

class Mind:
    """A batch of ongoing trains of thought. It remembers what it has read, so only new text is ever processed.
    Forgetting a piece = hiding those tokens, which is how an edit replaces the model's own words."""
    def __init__(self, n, net):
        self.n, self.net, self.dev = n, net, next(net.parameters()).device
        self.cache, self.logits = DynamicCache(), None
        self.mask = torch.zeros(n, 0, dtype=torch.long, device=self.dev)

    def position(self): return self.mask.shape[1]

    @torch.no_grad()
    def read(self, pieces):
        "Add a list of token ids to each train of thought (an empty list = nothing new)."
        w = max(len(p) for p in pieces)
        if w == 0: return
        ids = torch.tensor([[0] * (w - len(p)) + list(p) for p in pieces], device=self.dev)
        new = torch.tensor([[0] * (w - len(p)) + [1] * len(p) for p in pieces], device=self.dev)
        self.mask = torch.cat([self.mask, new], 1)
        pos = (self.mask.cumsum(1) - 1).clamp(min=0)[:, -w:]
        h = self.net.model(input_ids=ids, attention_mask=self.mask, position_ids=pos,
                        past_key_values=self.cache, use_cache=True).last_hidden_state[:, -1:]
        logits = self.net.lm_head(h)[:, 0].float()
        if self.logits is None: self.logits = logits
        else:
            got = torch.tensor([len(p) > 0 for p in pieces], device=self.dev)
            self.logits = torch.where(got[:, None], logits, self.logits)

    def write(self, active, max_new, line_end_after=None):
        "Each active one keeps thinking. Returns the new token ids."
        out, going = [[] for _ in range(self.n)], list(active)
        for _ in range(max_new):
            if not any(going): break
            best, step = self.logits.argmax(-1).tolist(), [[] for _ in range(self.n)]
            for b in range(self.n):
                if not going[b]: continue
                t = best[b]; out[b].append(t); step[b] = [t]
                if t == EOS or (line_end_after and len(out[b]) >= line_end_after and has_newline(t)): going[b] = False
            self.read(step)
        return out

    def forget(self, b, start, end): self.mask[b, start:end] = 0

# %% Prompts and the back-and-forth
MAIN_SYS = "Solve the math problem step by step. Put the final number in \\boxed{}."
PICK_SYS = MAIN_SYS + """
A second mind reads along while you think, and steps in if it notices the thing you asked it to watch for. Before you start, choose its job: the mistake you are most likely to make on this particular problem. Write it as one question about your own thinking, on one line. For example:
WATCH: Am I mixing up the amount per week and the amount per month?
WATCH: Am I assuming the discount applies to every item?
Do not solve anything in that line. After it, solve the problem as usual. If something else becomes more worth watching later, write a new WATCH line."""
PICK_START = "WATCH: Am I"   # the main model's first words are filled in, so it always chooses a job, as a question
CHECK_SYS = """You are the second mind of someone thinking through a problem. You get their thinking piece by piece. Your only job is to watch for one thing, which you will be told.
Most pieces are fine. Unfinished thinking, a missing next step or clumsy wording is NOT a mistake. Only doubt a statement that is actually wrong, and that you can point at.
After every piece, reply in exactly this format:
CHECK: test the new piece yourself in one or two short sentences
VERDICT: OK or DOUBT
Only if the verdict is DOUBT, add two more lines:
WRONG: the exact words that are wrong, copied from the new piece
BECAUSE: one or two short sentences saying what is wrong and what it should be

Example NEW PIECE: She buys 3 boxes of 12, so 3 * 12 = 32 eggs.
CHECK: 3 * 10 is 30 and 3 * 2 is 6, so 3 * 12 is 36.
VERDICT: DOUBT
WRONG: 3 * 12 = 32
BECAUSE: 3 * 10 is 30 and 3 * 2 is 6, so it should be 36, not 32.

Example NEW PIECE: First I need the total number of eggs. She buys 3 boxes of 12.
CHECK: The problem does say 3 boxes of 12, and nothing has been calculated yet.
VERDICT: OK"""
WAIT = "\n\nWait, let me double-check that.\n\n"

def turn(role, text): return f"<|im_start|>{role}\n{text}<|im_end|>\n"
OPEN = "<|im_start|>assistant\n"

def final_answer(text):
    num = r"-?\d+(?:\.\d+)?"
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", text)
    found = re.findall(num, (boxed[-1] if boxed else text).replace(",", ""))
    return float(found[0 if boxed else -1]) if found else None

def watch_lines(text): return [w.strip() for w in re.findall(r"WATCH:[ *]*(.+)\n", text)]

def wants_to_doubt(out): return bool(re.search(r"VERDICT:\W*DOUBT", out, re.I))

def rewrite_piece(piece, out):
    """The new piece, rewritten as the main model's own doubt: everything up to and including the mistake, then what is
    wrong with it. What came after the mistake is dropped. None if the checker is happy, or can't point at real words."""
    wrong = re.search(r"WRONG:[ *]*(.+)", out); because = re.search(r"BECAUSE:[ *]*(.+)", out)
    if not wants_to_doubt(out) or not wrong or not because: return None
    words = wrong.group(1).strip().strip("\"'`*.").split()
    why = because.group(1).split("\\boxed")[0].strip()          # it may not hand over a final answer
    if len("".join(words)) < 3 or len(why) < 3: return None
    found = re.search(r"\s+".join(map(re.escape, words)), piece, re.I)
    if not found: return None
    end = piece.find("\n", found.end())
    return piece[:end if end >= 0 else len(piece)].rstrip() + "\n\nWait, that's not right. " + why + "\n\n"

def run_batch(probs, mode, check, rng, p_random):
    ai = check == "AI"
    S = [{"q": p["q"], "gold": p["gold"], "text": "", "unread": "", "done": False, "job": None if ai else check, "jobs": [],
          "told": None, "main_tokens": 0, "check_tokens": 0, "interrupts": 0, "chances": 0, "thrown_out": 0, "edits": []} for p in probs]
    main, checker = Mind(len(S), model), Mind(len(S), checker_model)
    main.read([encode(turn("system", PICK_SYS if ai else MAIN_SYS) + turn("user", s["q"]) + OPEN + (PICK_START if ai else "")) for s in S])
    if ai:
        for s in S: s["text"] = s["unread"] = PICK_START
    if mode.startswith("checker"): checker.read([encode(turn("system", CHECK_SYS)) for _ in S])
    closed = [True] * len(S)
    while not all(s["done"] for s in S):
        # main mind's turn
        start = main.position()
        new = main.write([not s["done"] for s in S], 2 * CHUNK, line_end_after=CHUNK)
        end = main.position()
        pieces = [decode(ids) for ids in new]
        for s, ids, piece in zip(S, new, pieces):
            if s["done"]: continue
            s["text"] += piece; s["unread"] += piece; s["main_tokens"] += len(ids)
            s["done"] = EOS in ids or s["main_tokens"] >= MAX_MAIN_TOKENS
            if ai:
                s["jobs"] = watch_lines(s["text"])
                if s["jobs"]: s["job"] = s["jobs"][-1]
        # checker's turn: it reads only what is new
        can = [not s["done"] and s["interrupts"] < MAX_INTERRUPTS and "\\boxed" not in s["text"] and s["job"] is not None for s in S]
        if mode == "alone" or not any(can): continue
        if mode == "random_wait":
            doubts = [c and rng.random() < p_random for c in can]
        else:
            asks = []
            for b, s in enumerate(S):
                if not can[b]: asks.append([]); continue
                msg = "" if s["told"] else "PROBLEM:\n" + s["q"] + "\n\n"
                if s["job"] != s["told"]: msg += "WATCH FOR: " + s["job"] + "\n\n"
                s["told"] = s["job"]
                asks.append(encode(("" if closed[b] else "<|im_end|>") + "\n" * (s["chances"] > 0) + turn("user", msg + "NEW PIECE:\n" + s["unread"].strip()) + OPEN))
                s["unread"] = ""
            checker.read(asks)
            replies = checker.write(can, CHECK_TOKENS)
            for b, (s, ids) in enumerate(zip(S, replies)):
                if can[b]: s["check_tokens"] += len(ids); closed[b] = EOS in ids
            replies = [decode(ids) for ids in replies]
            doubts = [rewrite_piece(p, out) if c else None for c, p, out in zip(can, pieces, replies)]
            for s, d, out in zip(S, doubts, replies): s["thrown_out"] += wants_to_doubt(out) and not d
        adds = [[] for _ in S]
        for b, (s, d) in enumerate(zip(S, doubts)):
            s["chances"] += can[b]
            if not d: continue
            s["interrupts"] += 1
            if mode == "checker_edit":
                after = d
                s["edits"].append([s["job"], pieces[b], after])
                s["text"] = s["text"][:len(s["text"]) - len(pieces[b])] + after
                main.forget(b, start, end)            # the old piece leaves its mind...
                adds[b] = encode(after)               # ...and the rewritten one takes its place
            else:
                s["text"] += WAIT; s["unread"] += WAIT; adds[b] = encode(WAIT)
        main.read(adds)
    for s in S:
        s["answer"] = final_answer(s["text"])
        s["right"] = s["answer"] is not None and abs(s["answer"] - s["gold"]) < 1e-6
    return S

# %% Run every version
import gc
R = {}
size = BATCH if CHECKER == MODEL else max(1, BATCH // 2)   # two models leave less room, so do fewer questions at once

def go(mode, check, p_random=0.0):
    global size
    t, rng, out = time.time(), random.Random(SEED), []
    while len(out) < len(problems):
        try: done = run_batch(problems[len(out):len(out) + size], mode, check, rng, p_random)
        except torch.OutOfMemoryError:
            if size == 1: raise
            done = None
        gc.collect(); torch.cuda.empty_cache()
        if done is None:   # out of memory: redo these questions in smaller groups
            size //= 2
            print(f"(memory full, now {size} at a time)", end="", flush=True)
            continue
        out += done
        print(".", end="", flush=True)
    R[(check, mode)] = out
    print(f" {mode} [{check}]: {sum(s['right'] for s in out)}/{len(out)} right, {(time.time()-t)/60:.1f} min")

rates, alone = {}, None
for check in CHECKS:
    if check == "AI" or alone is None: go("alone", check)
    else: R[(check, "alone")] = alone               # same prompt, same answers, no need to rerun
    if check != "AI": alone = R[(check, "alone")]
    go("checker_edit", check)
    go("checker_wait", check)
    # random interrupts as often as checker_wait, so only the timing differs
    w = R[(check, "checker_wait")]
    rates[check] = sum(s["interrupts"] for s in w) / max(1, sum(s["chances"] for s in w))
    go("random_wait", check, rates[check])
json.dump([{"check": c, "mode": m, "runs": r} for (c, m), r in R.items()], open("doubt_results.json", "w"))

# %% Report
print("===== COPY FROM HERE =====")
n = len(problems)
print(f"main {MODEL}  checker {CHECKER}  n={n}  chunk={CHUNK}")
for check in CHECKS:
    base = R[(check, "alone")]
    modes = ["alone", "random_wait", "checker_wait", "checker_edit"]
    allright = [i for i in range(n) if all(R[(check, m)][i]["right"] for m in modes)]
    print(f"\n### CHECK: {check}")
    print(f"{'version':14}{'right':>7}{'fixed':>7}{'broke':>7}{'interr.':>9}{'tokens*':>9}{'checker tok':>13}")
    for m in modes:
        r = R[(check, m)]
        fixed = sum(a["right"] and not b["right"] for a, b in zip(r, base))
        broke = sum(b["right"] and not a["right"] for a, b in zip(r, base))
        speed = sum(r[i]["main_tokens"] for i in allright) / max(1, len(allright))
        print(f"{m:14}{sum(s['right'] for s in r):>7}{fixed:>7}{broke:>7}{sum(s['interrupts'] for s in r):>9}{speed:>9.0f}{sum(s['check_tokens'] for s in r)/n:>13.0f}")
    print(f"* main tokens, on the {len(allright)} problems every version got right")
    def doubted(want):
        g = [c["interrupts"] > 0 for c, b in zip(R[(check, "checker_edit")], base) if b["right"] == want]
        return 100 * sum(g) / max(1, len(g))
    print(f"stepped in on {doubted(False):.0f}% of problems it gets wrong alone, {doubted(True):.0f}% of ones it gets right")
    print(f"doubts thrown out because it couldn't point at the wrong words: {sum(s['thrown_out'] for s in R[(check, 'checker_edit')])}")
    if check == "AI":
        jobs = [s["jobs"] for s in R[(check, "checker_edit")]]
        print(f"chose a job on {sum(len(j) > 0 for j in jobs)}/{n}, changed it on {sum(len(set(j)) > 1 for j in jobs)}/{n}. Examples:")
        for j in [j for j in jobs if j][:8]: print("  -", " -> ".join(x[:90] for x in j[:3]))
print("===== TO HERE =====")
for check in CHECKS:
    edits = [e for s in R[(check, "checker_edit")] for e in s["edits"]]
    print(f"\n##### SOME EDITS ({check})")
    for job, before, after in edits[::max(1, len(edits) // 4)][:4]:
        print(f"WATCHING FOR: {job}\nBEFORE: {before.strip()}\nAFTER:  {after.strip()}\n")
