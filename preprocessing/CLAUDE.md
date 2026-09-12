# preprocessing/

The DICOM-to-slices pipeline. `qc_app` and `model` both depend on it, so a behaviour
change here changes the training set, not just this package.

## Layout

| module | role |
|---|---|
| `preprocess_2d.py` | batch CLI entry point |
| `pipeline_core.py` | per-series orchestration, in execution order |
| `pipeline_config.py` | every tunable, as module constants |
| `image_processing.py` | SimpleITK: N4, resampling, volume translation estimate |
| `registration_idea.py` | **the registration method in production** |
| `io_utils.py`, `normalization.py`, `export_utils.py` | leaves, no local imports |
| `registration_demo.py`, `sweep_idea.py` | experiments, **not** production |

## Rules

- **A new knob is two edits.** Add the constant to `pipeline_config.py` and mirror it as an
  argparse flag in `preprocess_2d.py:parse_args` (`default=cfg.X`). `qc_app/config.py` also
  reads some constants directly, so check it too.
- `pipeline_config.py` must stay importable **without SimpleITK**. `model/regions.py` reads
  it on machines that never run the pipeline, and `tests/test_imports.py` checks this.
- Keep `__init__.py` free of imports and side effects for the same reason.
- **N4 is fitted to the whole 3D volume, not per slice.** **Registration applies one shift
  per volume, not per slice.** In both cases a per-slice fit manufactures slice-to-slice
  steps that were not in the data. The reasoning and the measured evidence are in the
  comments in `pipeline_config.py`. Read them before changing either.
- The through-plane N4 control point count is deliberately the cubic minimum (4). Raising it
  is the change most likely to bring back slice stepping.
- Only CT has an unreliable z axis. See `docs/preprocessing/data_known_issues_docs.md`.

## Docs

Per-module docs are in `docs/preprocessing/<module>_docs.md`. When you change a module's
behaviour, update the matching doc. For registration, `registration_method_explained.md`
is current. Four other registration docs are historical.
