"""parallel-check: what did the checker's interruptions actually do, and what should change in its prompt?

Reads doubt_results.json, which experiment.py saves. Doesn't need the model or a GPU.

The trick: every version gives the same answer to the same prompt every time, so a run is identical to `alone`
until its first interruption. `alone` therefore shows what would have happened if the checker had stayed quiet.
"""
import json, re
from math import comb
from datasets import load_dataset

saved = {(r["check"], r["mode"]): r["runs"] for r in json.load(open("doubt_results.json"))}
gold = {d["question"]: d["answer"] for d in load_dataset("openai/gsm8k", "main", split="test")}
checks = list(dict.fromkeys(c for c, _ in saved))
steps = lambda q: max(1, gold.get(q, "").count("<<"))   # calculations in the official solution


def wrong_sums(text):
    "Every 'a + b = c' in the text that a calculator disagrees with. Skips anything it can't read safely."
    t = re.sub(r"\\times|\\cdot|×", "*", text); t = re.sub(r"\\div|÷", "/", t).replace("−", "-")
    t = re.sub(r"\\[()\[\]]|\\?\$|(?<=\d),(?=\d{3})", "", t)
    num, bad = r"\d+(?:\.\d+)?", []
    for m in re.finditer(rf"(?<![\d.])({num}(?:\s*[-+*/]\s*{num})+)\s*=\s*(-?{num})(?!\d|\.\d)", t):
        before, after = t[:m.start()].rstrip()[-1:], t[m.end():].lstrip()[:1]
        if before in tuple("+-*/(^)}%") or (after and after in "+-*/(^%\\"): continue
        try: true = eval(m.group(1))
        except ZeroDivisionError: continue
        if abs(true - float(m.group(2))) > max(0.011, 0.005 * abs(true)): bad.append(re.sub(r"\s+", " ", m.group(0)))
    return bad


def luck(a, b):
    "Chance of a split at least this lopsided if fixing and breaking were equally likely."
    n = a + b
    return min(1.0, 2 * sum(comb(n, k) for k in range(max(a, b), n + 1)) / 2 ** n) if n else 1.0


def weighted(runs): return 100 * sum(steps(s["q"]) for s in runs if s["right"]) / sum(steps(s["q"]) for s in runs)
def short(t, k=700): t = t.strip(); return t if len(t) <= k else t[:k] + " [...]"


print("===== ANALYSIS: COPY FROM HERE =====")
base = saved[(checks[0], "alone")]
print("HOW HARD ARE THE QUESTIONS? (steps = calculations in the official solution)")
for lo, hi in [(1, 2), (3, 4), (5, 99)]:
    g = [s for s in base if lo <= steps(s["q"]) <= hi]
    if g: print(f"  {f'{lo}-{hi}' if hi < 99 else f'{lo}+'} steps: {len(g)} questions, alone gets {sum(s['right'] for s in g)} right")
hardest = max(base, key=lambda s: steps(s["q"]))
print(f"  Hardest ({steps(hardest['q'])} steps, alone got it {'right' if hardest['right'] else 'wrong'}): {hardest['q']}")

for check in checks:
    base = saved[(check, "alone")]
    print(f"\n################ CHECK: {check}")
    print(f"{'version':14}{'right':>7}{'score*':>8}{'fixed':>7}{'broke':>7}{'avg steps fixed':>17}{'broke':>7}{'luck**':>8}")
    for mode in ["alone", "random_wait", "checker_wait", "checker_edit"]:
        runs = saved.get((check, mode))
        if not runs: continue
        fixed = [steps(a["q"]) for a, b in zip(runs, base) if a["right"] and not b["right"]]
        broke = [steps(a["q"]) for a, b in zip(runs, base) if b["right"] and not a["right"]]
        avg = lambda x: f"{sum(x) / len(x):.1f}" if x else "-"
        print(f"{mode:14}{sum(s['right'] for s in runs):>7}{weighted(runs):>7.0f}%{len(fixed):>7}{len(broke):>7}{avg(fixed):>17}{avg(broke):>7}"
              f"{'' if mode == 'alone' else f'{100 * luck(len(fixed), len(broke)):.0f}%':>8}")
    print("*  harder questions count for more (one point per step)\n** chance of a fixed/broke split this uneven by pure luck. Under 5% is worth getting excited about")

    runs = saved.get((check, "checker_edit"))
    if not runs: continue
    pairs = list(zip(runs, base))
    hit = [(a, b) for a, b in pairs if a["interrupts"]]
    need, spare = [(a, b) for a, b in hit if not b["right"]], [(a, b) for a, b in hit if b["right"]]
    n_wrong = sum(not b["right"] for b in base)
    print("\nDID IT INTERRUPT WHEN IT SHOULD?")
    print(f"  Needed (alone gets it wrong): stepped in on {len(need)} of {n_wrong}, which fixed {sum(a['right'] for a, _ in need)}")
    print(f"  Not needed (alone gets it right): stepped in on {len(spare)} of {len(base) - n_wrong}, which broke {sum(not a['right'] for a, _ in spare)}")
    print(f"  Doubted {sum(a['interrupts'] for a in runs)} of the {sum(a['chances'] for a in runs)} pieces it read")

    edits = [e for a in runs for e in a["edits"]]
    if edits:
        caught = sum(bool(wrong_sums(before)) for _, before, _ in edits)
        added = sum(bool(set(wrong_sums(after)) - set(wrong_sums(before))) for _, before, after in edits)
        voiced = sum(bool(re.search(r"\bwait\b|not right|wrong|mistake|should be|actually|incorrect", after, re.I)) for *_, after in edits)
        print(f"\nWERE THE {len(edits)} REWRITES ANY GOOD? (calculator check, only sees plain sums)")
        print(f"  piece really had a wrong sum: {caught}\n  rewrite added a NEW wrong sum: {added}\n  rewrite says something is wrong: {voiced} (the rest changed the text without a doubt)")

    for title, group in [("BROKE", [(a, b) for a, b in spare if not a["right"]]), ("FIXED", [(a, b) for a, b in need if a["right"]])]:
        for a, b in group[:3]:
            job, before, after = a["edits"][0]
            print(f"\n--- {title} ({steps(a['q'])} steps) {a['q']}\n[watching for] {job}\n[first piece it rewrote] {short(before)}\n[rewrite] {short(after)}\n[answers] correct {a['gold']:g}, alone {b['answer']}, with checker {a['answer']}")
print("\n===== TO HERE =====")
