# parallel-check

**Can an AI learn better by having a second mind that watches its thinking, doubts it in its own voice, and is then absorbed?**

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DumbassGenius/parallel-check/blob/main/parallel_check.ipynb)

## The idea

People seem to run small background checks while they think: *is that right? am I assuming something?* Most stay quiet, and one only becomes a conscious thought when something is off. This project tries the same thing with language models:

1. The main model thinks for a bit.
2. A second model, the checker, reads the new piece. It remembers everything it has read so far.
3. If it has a doubt, it **rewrites that piece in the main model's own voice**, keeping the mistake and saying what is wrong with it. The main model carries on as if it had the doubt itself.
4. The **main model chooses what the checker looks for**: a kind of slip, an assumption, a bias. It can change its mind at any time.
5. With training, the main model should start doing that check by itself. The checker is then free for something new, and the loop repeats.

Example of a rewrite:

> **Before:** She buys 3 boxes of 12, so 3 * 12 = 32 eggs.
>
> **After:** She buys 3 boxes of 12, so 3 * 12 = 32 eggs. Wait, that's not right. 3 * 10 is 30 and 3 * 2 is 6, so it should be 36 eggs, not 32.

## Where it's at

- [ ] **Step 1: does the checker help at all, before training?** Not yet, see the results below.
- [ ] **Step 2: does the habit stick?** Train with the checker, take it away, and test on new problems. Compare with a copy trained on ordinary right answers.
- [ ] **Step 3: the loop.** Once one check is absorbed, does the main model move on to a useful new one?

Step 1 compares four versions on grade-school math problems (GSM8K):

| Version | What happens |
|---|---|
| `alone` | The main model works by itself |
| `random_wait` | "Wait, let me double-check that." at random moments |
| `checker_wait` | The same sentence, when the checker has a doubt |
| `checker_edit` | The checker rewrites the piece (the real idea) |

If `checker_wait` doesn't beat `random_wait`, the timing of the doubts isn't helping. If `checker_edit` doesn't beat `checker_wait`, the rewriting isn't.

### Results so far

**Round 1** (40 questions, one 1.5B model playing both minds): the checker made things worse. Alone got 32 right, and with the checker rewriting it got 29: 0 fixed, 3 broken. With so few questions that gap could be luck, but the rewrites themselves showed two clear problems:

- The checker rewrote pieces that were fine, and never kept the mistake or said what was wrong. **Changed:** it must now quote the exact wrong words and say why. If the quote isn't really in the text, the doubt is thrown out.
- When asked to choose its own check, the main model did so on only 8 of 40 questions, and mostly wrote facts instead of something to watch for. **Changed:** its first words are now "WATCH: Am I", so it always starts with a question about its own thinking.

The checker is also a bigger model now (3B). First we want to know if good doubts help at all, then how small the checker can be.

## Run it

Press the Colab badge, choose a T4 GPU, and press **Run all**. You can write your own check in `CHECKS`, or put `"AI"` to let the main model pick.

`experiment.py` runs the four versions. `analyze.py` then looks at what the interruptions did: whether they were needed, what they fixed or broke, how hard those questions were, and how likely the difference is to be luck.

## Decisions, and why

- **The rewrite keeps the mistake.** The piece stays as it was up to the mistake, then the doubt follows, and the rest is dropped. If the mistake were simply erased, the main model would never see itself being wrong, and there would be nothing to learn from.
- **The checker can rewrite only the newest piece.** It reads after every piece, so that is where a new mistake would be.
- **The checker can't write the final answer.** Otherwise it could quietly become the solver.
- **Nothing is read twice.** Both models keep their memory and only process what is new.
- **In training, reward right answers reached quickly,** instead of judging each doubt. Useful doubts should survive and useless ones cost time. One risk is that the quickest answers often have no doubts in them, so training should focus on problems the model usually gets wrong alone.

## Open questions

- Math says when an answer is wrong. What would say that a check for bias or hidden assumptions worked?
- Would doubt learned on math carry over to made-up facts?
- If both models think alike, do they share the same blind spots?

## Related work

From a quick search, not a full review. Many of the pieces exist. We haven't found the whole loop, but it may be out there. If you know of it, please open an issue.

- [Self-Correction Bench](https://arxiv.org/abs/2507.02778): models miss their own mistakes but fix the same ones from others, and adding "Wait" helps a lot
- [PAG](https://arxiv.org/abs/2506.10406) and [Tango](https://arxiv.org/abs/2505.15034): training solving and checking together
- [RLCER](https://arxiv.org/abs/2602.10885): the model proposes its own criteria for judging its reasoning
- [SELFCEST](https://arxiv.org/abs/2602.13262): a model learns to hand work to parallel copies of itself

## Joining in

Ideas, doubts and "this already exists" are all welcome. Open an issue, no experience needed.
