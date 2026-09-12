# model/

Conditional GAN training for MRI → CT. Read `model/README.md` for the experiment ladder
and the three dataset facts that shaped the design.

## Architecture: two dispatch points and nothing else

- `networks/builder.py` maps `model.generator.type` / `model.discriminator.type` to a
  network. A new architecture is one import and one branch here.
- `training/builder.py` maps `model.name` to a training model. A new model is one import
  and one branch here.
- The epoch loop (`training/trainer.py`) never names a network. Keep it that way.

## Rules

- **`lambda_X: 0` removes that term's code path. It does not multiply the term by zero.**
  `lambda_gan: 0` builds no discriminator; `lambda_nce: 0` builds no projection heads and no
  third optimizer. `smoke_test.py` asserts this on **checkpoint structure**. When you add a
  loss term, keep that behaviour and extend the assertion.
- **`training/pix2pix_nce.py` is the chokepoint.** `trainer.py`, `reggan.py` and
  `training/builder.py` all import it, so a change there reaches almost every experiment.
- `RegGANModel` extends `Pix2PixNCEModel` through `extra_G_terms` and `g_step_optimizers`
  and does **not** override `backward_G`. That method interleaves scaler, autocast and path
  length in a delicate order. Use the extension points. `CycleGANModel` replaces the step
  entirely and implements the same trainer-facing surface.
- StyleGAN2 conv weights must never go through `networks/init.py:init_weights`. They are
  runtime-scaled, and N(0, 0.02) makes them ~50× too small. The network then trains while
  learning nothing.
- Configs are `_base_: base.yaml` plus deltas. `base.yaml` is the schema: `--set` rejects
  any dotted key it does not already contain. New configs must be committed, and
  `tests/test_config.py` fails if git is not tracking one.
- The config hash is stored in checkpoints. On resume, a mismatch only logs
  `CONFIG MISMATCH` and **carries on**, so `metrics.csv` silently mixes two sets of
  hyper-parameters. Changing a `base.yaml` default changes every experiment's hash.
- `mae_norm` is the selection metric. HU metrics are per region, and bone Dice skips brain
  slices because the brain window clips everything above 80 HU.

## Before a Kaggle run

1. `pytest` and `python model/scripts/smoke_test.py` pass locally (CPU, about 4 minutes).
2. Push. The notebook's cell 2 pulls the repo, so unpushed changes are not what trains.
3. The notebook puts the repo on `sys.path` rather than running `pip install -e .`,
   because installing would apply `numpy<2` over Kaggle's numpy. Training never imports
   `preprocessing/`, so nothing more is needed. Keep it that way.

## Paths

The paths in `configs/base.yaml` (`model/runs`, `qc_workspace/output`, `model/data/...`)
are relative to the current directory, not to the file. Run from the repo root; the
notebook does this with `os.chdir`.
