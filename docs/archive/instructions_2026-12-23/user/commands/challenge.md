---
description: Red-team a settled decision with a cold reader. Pass the decision ID from DECISIONS.md, or the decision in words.
argument-hint: <decision id or description>
---

Challenge this decision: $ARGUMENTS

Steps:

1. Read `CHARTER.md` in full.
2. If the argument is a decision ID (such as D3), read that entry in `DECISIONS.md` and use
   its text. Otherwise take the argument as the decision.
3. Launch the `challenger` agent with exactly two things in its prompt: the full text of
   `CHARTER.md`, and the decision. Give it nothing else — no history, no reasoning, no
   mention of who made the decision or how long it has stood.
4. Relay its four sections to me unchanged. Do not soften the verdict, do not add
   reassurance, and do not append your own rebuttal.
5. Append the verdict and date to that decision's row in `DECISIONS.md`.

If the verdict is "should be reversed", stop there and wait. Do not begin acting on it.
