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

    print("\nHOW FAST? (main model tokens, only on questions both got right)")
    for mode in ["random_wait", "checker_wait", "checker_edit"]:
        both = [(a["main_tokens"], b["main_tokens"]) for a, b in zip(saved.get((check, mode), []), base) if a["right"] and b["right"]]
        if both:
            x, y = (sum(v) / len(both) for v in zip(*both))
            print(f"  {mode}: {x:.0f} tokens, alone {y:.0f} ({100 * (x - y) / y:+.0f}%), over {len(both)} questions")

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


def chart(check):
    "One panel per version. The same question sits in the same place in every panel, easiest on the left."
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    RIGHT, WRONG, INK, SOFT = "#257de0", "#f47230", "#191919", "#666666"
    names = {"alone": "alone", "random_wait": 'random "Wait"', "checker_wait": 'checker "Wait"', "checker_edit": "checker rewrites"}
    modes = [m for m in names if (check, m) in saved]
    base = saved[(check, "alone")]
    order = sorted(range(len(base)), key=lambda i: (steps(base[i]["q"]), base[i]["main_tokens"]))
    diff = [steps(base[i]["q"]) for i in order]
    top = max(s["main_tokens"] for m in modes for s in saved[(check, m)]) * 1.18
    fig, axes = plt.subplots(len(modes), 1, figsize=(11, 2.1 * len(modes) + 1.1), sharex=True, sharey=True, squeeze=False)
    for ax, m in zip(axes[:, 0], modes):
        runs = [saved[(check, m)][i] for i in order]
        toks = [s["main_tokens"] for s in runs]
        ax.bar(range(len(runs)), toks, width=0.78, color=[RIGHT if s["right"] else WRONG for s in runs], zorder=2)
        for x, s in enumerate(runs):
            if not s["right"]: ax.text(x, s["main_tokens"] + top * 0.015, "✕", ha="center", va="bottom", fontsize=8 if len(runs) <= 80 else 4, color=INK)
            if s["interrupts"]: ax.plot(x, -top * 0.045, "o", ms=4 if len(runs) <= 80 else 1.8, color=INK, clip_on=False, zorder=3)
        for x in range(1, len(diff)):
            if diff[x] != diff[x - 1]: ax.axvline(x - 0.5, color="#dddddd", lw=1, zorder=1)
        good = sorted(s["main_tokens"] for s in runs if s["right"])
        ax.set_title(f"{names[m]}: {len(good)}/{len(runs)} right" + (f", typically {good[len(good) // 2]} tokens when right" if good else ""), loc="left", fontsize=10.5, color=INK)
        ax.set_ylim(0, top); ax.set_xlim(-0.7, len(runs) - 0.3); ax.set_xticks([])
        ax.tick_params(colors=SOFT, length=0, labelsize=8.5); ax.grid(axis="y", color="#eeeeee", zorder=0)
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.axhline(0, color="#bbbbbb", lw=1, zorder=2)
    for d in sorted(set(diff)):
        xs = [x for x, v in enumerate(diff) if v == d]
        axes[-1, 0].text(sum(xs) / len(xs), -top * 0.11, str(d), ha="center", va="top", fontsize=9, color=SOFT)
    axes[-1, 0].set_xlabel("steps in the official solution (each bar is one question, same position in every panel)", labelpad=28, color=SOFT, fontsize=9)
    fig.supylabel("tokens the main model wrote", fontsize=9, color=SOFT)
    fig.suptitle(f"How long each answer took. Check: {check}", x=0.065, ha="left", fontsize=12.5, color=INK)
    dot = Line2D([], [], marker="o", ls="", ms=5, color=INK)
    fig.legend([Patch(color=RIGHT), Patch(color=WRONG), dot], ["right", "wrong (✕)", "was interrupted"], loc="upper right", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.99, 0.995))
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(f"tokens_{checks.index(check) + 1}.png", dpi=130, facecolor="white")
    plt.show()


for check in checks: chart(check)
