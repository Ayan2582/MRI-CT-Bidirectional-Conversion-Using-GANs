# qc_app/

Local browser tool to review each CT/MRI pair, accept, reject or nudge it, and write the
accepted slices to `qc_workspace/output/`. That output **is** the training set.

## Rules

- **It implements no image processing.** Every numerical step is a call into
  `preprocessing/`, reached only through `bootstrap.preprocessing_modules()`. If the QC view
  and the batch pipeline disagree, fix `preprocessing/`. Do not add a second
  implementation here.
- `registration_service.py` follows the call order of
  `pipeline_core.process_orientation_pair`. If that order changes in `preprocessing/`,
  mirror it here.
- **The input DICOM tree is read-only.** Nothing may write under `--data_root`.
- State lives in SQLite at `qc_workspace/qc.db`, with a slice cache in
  `qc_workspace/cache/`. Both are gitignored and regenerable, and the cache is large.
- The UI is three static files in `static/`, with no build step and no external JS or CSS.
  Keep it that way.
- Changing what `outputs.py` writes changes the training manifest. Re-run
  `model/scripts/make_split.py`, and note that the committed split changes with it.

Run with `python -m qc_app` (http://127.0.0.1:8000). Add `--scan_only` to validate the
dataset without starting the server.
