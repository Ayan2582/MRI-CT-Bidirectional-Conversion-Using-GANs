# CLAUDE.md

MRI → CT synthesis. Raw DICOM goes through `preprocessing/`, then a human reviews every
pair in `qc_app/`, which writes the training set to `qc_workspace/output/`. `model/`
trains conditional GANs on that set, usually on Kaggle.

Each package has its own CLAUDE.md with the rules for working inside it.

## Commands (run everything from the repo root)

```bash
pip install -e ".[qc,train,dev]"
pytest                                        # ~35 s: imports, entry points, configs, HU windows
python model/scripts/smoke_test.py            # ~4 min CPU: the real proof a model change is wired right
python -m preprocessing.preprocess_2d --help
python -m qc_app
python model/scripts/train.py --config exp1_pix2pix.yaml --set loss.lambda_nce=0
```

## Structure and dependency direction

- `model/` and `qc_app/` both import `preprocessing/`. `preprocessing/` imports neither,
  and `model/` and `qc_app/` never import each other. Keep it that way.
- The only cross-package imports are `qc_app/bootstrap.py` and `model/regions.py`. Route
  any new cross-package need through those two files.
- `preprocessing/` uses relative imports, so its scripts run as `python -m preprocessing.X`.
  `python preprocessing/X.py` fails with "attempted relative import".
- Docs live in `docs/`, indexed by `docs/README.md`. Audit scripts live in `tools/`.

## Invariants that are easy to break silently

- **`model/data/manifest.csv` and `splits.json` are committed on purpose.** Every
  experiment must train and validate on the same subjects. Never regenerate them casually.
- **Pairs cannot be matched by path string.** 120 of 2161 MRI files sit in a folder with
  an orientation suffix the CT folder lacks. Use the manifest's `ct_path`/`mri_path` columns.
- **There is no valid pooled "MAE in HU".** The same normalised error is 80 HU on a brain
  slice and 500 HU on a spine slice. Report HU error per region; `mae_norm` is the
  cross-region scalar.
- **HU windows have one source of truth**, `preprocessing/pipeline_config.REGION_PROFILES`.
  Read them through `model.regions`. Never re-type them.
- **Docs cite code by line number** (`pipeline_config.py:208-229`, and many citations into
  `pix2pix_nce.py`, `pipeline_core.py`, `preprocess_2d.py`, `metrics.py`, `dataset.py`).
  After adding or removing lines in a file, run `git grep "<file>.py:[0-9]"` and update
  what moved.

## Not in a fresh clone

`Raw_data_mri_ct/`, `qc_workspace/`, `results/` and `model/runs/` are gitignored. A doc
that quotes a number from `results/` cannot be re-checked without those files. Say so
rather than guessing.

## Docs conventions

- The four registration docs marked **Status: historical** describe a removed method. Do
  not "fix" them to match the current code. They are records.
- `docs/experiments/` holds failure reviews written evidence-first: the idea, what
  happened, the mechanism, then what to change. Follow that shape for new runs.

## Environment

Windows, and git is case-insensitive here: renaming a folder's case needs two `git mv`
steps. The working copy uses CRLF and git normalises line endings on commit.
