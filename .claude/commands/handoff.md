---
description: Update HANDOFF.md at the end of a session so the next session (on any machine) can continue
allowed-tools: Read, Edit, Bash(git status:*), Bash(git log:*), Bash(git diff:*)
---

## Context

Recent commits:
!`git log --oneline -10`

Uncommitted changes:
!`git status --short`

## Your task

Update `HANDOFF.md` and `docs/log.md`. `HANDOFF.md` must stay under 6,000 bytes (`wc -c`): the
session-start hook prints the whole file.

1. Rewrite the "Current state" section of `HANDOFF.md`: what was done in this session, the
   "Next, in order" list (tick done items, add new ones; concrete enough to start without asking),
   and what is blocking. Move the previous session's details to `docs/log.md`.
2. Open questions: keep the full text in `docs/log.md`, "Open questions", and the one-line list in
   `HANDOFF.md` in step with it. Remove answered items, add new ones. An answer only counts if it
   comes from a Tier 1 source or from Ruben.
3. Update the "Unverified assumptions in code" table in `docs/log.md`: add any new `# UNVERIFIED:`
   markers (search the code for them), remove ones that were verified.
4. Add a session log entry at the top of "Session log" in `docs/log.md`: three to six lines,
   decisions first. Decisions go in `docs/decisions.md` (date, reason, what it replaced), results whose
   output was read in `docs/results.md`, and a changed claim in `docs/claims.md`.
5. Private details (student number, workstation access, meeting briefs) go to `private/`, never
   into a tracked file: the repository is public.
6. Methods record: a method rule fixed or changed in this session (definition, bins, averaging, correction, model
   decision) goes into the matching `docs/methods_*.md`, dated, with the old rule if it changed and a small
   numeric example.
7. Plain literal language, no metaphors.

Then list uncommitted changes and propose a commit message. Do not commit or push unless Ruben
says so. $ARGUMENTS
