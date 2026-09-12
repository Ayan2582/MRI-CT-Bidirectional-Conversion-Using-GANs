# Working on this repo with Claude

Practical advice for this project specifically: a three-stage imaging pipeline, a GAN
experiment ladder, and a lot of evidence-first documentation.

---

## 1. What is already set up, and what each piece is for

| file | loaded | holds |
|---|---|---|
| `CLAUDE.md` (root) | every session in this repo | layout, commands, invariants that break silently |
| `preprocessing/CLAUDE.md`, `model/CLAUDE.md`, `qc_app/CLAUDE.md` | when Claude works in that folder | the rules specific to that package |
| your memory (`~/.claude/projects/.../memory/`) | every session, only for you | facts about *you*: how you like explanations, decisions in progress |

**What goes where.** A fact about the *code* ("`lambda_nce: 0` removes the code path")
belongs in a CLAUDE.md, because it is committed and true for anyone. A fact about *you*
("explain the failure before offering the fix") belongs in memory. If Claude gets
something wrong twice, that is the signal to add a line to the right file. Keep them
short, because every line costs context in every session.

**Keep them true.** A stale CLAUDE.md is worse than none, because Claude trusts it. When
a rule stops being true, delete the line in the same commit that changed the code.

---

## 2. Match the mode to the task

| task | how |
|---|---|
| "why did exp7 peak at epoch 0?" | Ask directly. Name the run folder, the metric columns, the config. No plan needed. |
| a new loss term, a new architecture, touching `pix2pix_nce.py` | **Plan mode first** (Shift+Tab). Read the plan and correct it before any code exists. |
| anything that changes the training set (`preprocessing/`, `qc_app/outputs.py`) | Plan mode, and ask the plan to state **which series and slices change**. |
| a sweeping change across many files | Plan mode, and let it ask scoping questions. This refactor went well because those questions got answered up front. |
| a quick fix you can describe in one sentence | Just ask. |

Plan mode earns its cost when being wrong is expensive, and here that means a wasted
Kaggle GPU session or a silently different training set.

---

## 3. Recipes for this repo

### Changing a loss, a network or the trainer

1. Plan mode. Say which experiment it is for and what must **not** change, for example
   "exp1–exp4 must produce identical checkpoints".
2. After the edit, ask Claude to run `pytest` and `python model/scripts/smoke_test.py`.
   The smoke test asserts checkpoint *structure*, which catches a term that is only
   multiplied by zero instead of removed.
3. Run `/code-review` on the diff before pushing.
4. Push, then run cell 2 on Kaggle. It pulls the repo, so unpushed changes are not what trains.

### Adding an experiment

Ask for: a new `model/configs/expN_*.yaml` holding only deltas from `base.yaml`, a row in
the ladder table in `model/README.md`, and the one question the run answers.
`tests/test_config.py` fails if the config is not tracked by git.

### Reviewing a finished run

Copy the run into `results/`, then ask for a review "in the shape of
`docs/experiments/`": the idea, what happened, the mechanism, what to change. Tell Claude
to quote numbers only from `metrics.csv` and `train_log.jsonl` and to cite which file each
came from. `python tools/ladder_audit.py` puts the new run on the scoreboard.

### Changing preprocessing

Ask Claude to run the change on one patient first:
`python -m preprocessing.preprocess_2d --patient PA0_Ranjeet --output_dir <scratch>`.
Then compare against the current output before you touch the full dataset. Remember that
`model/data/manifest.csv` and `splits.json` are committed, so regenerating them breaks
comparability with every earlier run.

### Learning a concept

Point at the doc rather than asking cold: *"Using `docs/model/learn/07_patchnce.md` and
`model/losses/patch_nce.py`, explain why PatchNCE is blind to absolute intensity."* The
answer is then anchored to this repo's code, not a generic textbook version.

---

## 4. Prompts that work well here

- **Name files and runs.** "`exp3b_nce_20_5`, `val/dice_bone` after epoch 5" beats "the
  NCE run where bone disappeared".
- **Say what must not change.** "Don't modify `results/` or the committed split."
- **Ask for evidence with the claim.** "Cite the file and line for each number." The docs
  already follow this convention; keep Claude to it.
- **Separate explain from change.** "Explain first, don't edit anything" gets you the
  reasoning before code appears.
- **Ask for the verification you want**, for example "done means `pytest` passes and the
  smoke test prints ALL CHECKS PASSED". Otherwise Claude has to guess what done means.

---

## 5. Useful commands and features

| | |
|---|---|
| `/code-review` | review the current diff for bugs before a push |
| `/simplify` | clean up a change you already have working |
| `/security-review` | before exposing `qc_app` beyond localhost |
| `/fewer-permission-prompts` | turn commands you keep approving (`pytest`, the smoke test) into allow rules |
| `! <command>` | run a command yourself and put its output into the conversation, for example `! nvidia-smi` |
| `/clear` | start fresh between unrelated tasks, so a preprocessing session doesn't carry GAN context |

**Permissions.** `.claude/settings.local.json` is personal and gitignored. It currently
allows `Bash(python *)`, which lets any Python command run without asking. That is
convenient, but it covers `make_split.py` too, which overwrites the committed split. If
that worries you, replace it with specific allows for `pytest` and `smoke_test.py`.

---

## 6. Things to avoid

- **Trusting a clean loss curve**, from Claude or anywhere else. `docs/experiments/README.md`
  shows exp7's `G_corr` falling 22× while validation error rose throughout. Ask for
  validation metrics, never training loss alone.
- **Letting Claude "fix" a historical doc** so it matches current code. Those docs are
  records, and each is marked.
- **Accepting a number Claude cannot source.** If `results/` isn't present, the right
  answer is "can't check", not an estimate.
- **Very long mixed sessions.** Do one investigation per session and write its conclusion
  into `docs/`, so the next session starts from the written result rather than a summary
  of a summary.
