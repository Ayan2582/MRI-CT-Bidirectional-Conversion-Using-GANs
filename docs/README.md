# Documentation

Everything written about this project, in one place. The code lives in
`preprocessing/`, `qc_app/` and `model/`, and each has its own README for how to
run it. The three audit scripts that reproduce numbers quoted here are in
[`../tools/`](../tools/).

## Where to start

| you want to | read |
|---|---|
| understand the dataset | [data/dataset_context.txt](data/dataset_context.txt) |
| see how a DICOM series becomes training slices | [preprocessing/ct_pipeline_docs.md](preprocessing/ct_pipeline_docs.md), [preprocessing/mri_pipeline_docs.md](preprocessing/mri_pipeline_docs.md) |
| know how registration works **now** | [preprocessing/registration_method_explained.md](preprocessing/registration_method_explained.md) |
| learn how the GANs are built | [model/learn/README.md](model/learn/README.md) |
| judge whether a training run is improving | [model/guides/gan_evaluation_guide.md](model/guides/gan_evaluation_guide.md) |
| see what went wrong in the finished runs | [experiments/README.md](experiments/README.md) |
| work on this repo with Claude | [working_with_claude.md](working_with_claude.md) |

---

## data/

| file | |
|---|---|
| `dataset_context.txt` | the 45 patients, their region groups, and why the anatomical spread matters for any model |
| `tag_reliability_report.md` | which DICOM tags can be trusted, measured across all 45 patients |
| `tag_inventory.csv` | the table behind that report |

Both audit files are written by `python tools/audit_metadata.py`.

## preprocessing/

**Current**

| group | files |
|---|---|
| one modality through every module | `ct_pipeline_docs.md`, `mri_pipeline_docs.md` |
| one module at a time | `pipeline_config_docs.md`, `pipeline_core_docs.md`, `preprocess_2d_docs.md`, `image_processing_docs.md`, `io_utils_docs.md`, `normalization_docs.md`, `export_utils_docs.md` |
| what lands on disk | `output_structure_docs.md` |
| background | `dicom_geometry_docs.md`, `data_known_issues_docs.md` |
| registration, as it runs now | `registration_method_explained.md`, `registration_idea_docs.md` |

**Historical.** These describe the earlier ITK-based registration method and scripts
that have since been removed. Each opens with a status note saying what it covers and
what replaced it. They are kept for their reasoning, not as a description of the code.

`registration_docs.md`, `registration_explorer_docs.md`, `registration_gates_docs.md`,
`registration_recommendations.md`

**`evidence/`** holds the registration sweep summary CSVs these documents quote. The
PNG panels from those sweeps were never committed. `python -m preprocessing.sweep_idea`
regenerates the current method's panels under `preprocessing/registration_demo_output/`.

## model/

- **`guides/`** covers running, judging and operating a training run: evaluation, the
  Kaggle notebook cell by cell, every logged number, the loss terms, the stabilisers, and
  the Kaggle workflow.
- **`learn/`** is thirteen documents that build every model in `model/` from the ground up.

The experiment ladder and the dataset facts that shaped the design are in
[`../model/README.md`](../model/README.md).

## experiments/

Failure reviews of the seven finished runs, one folder per run, plus a cross-run
comparison in `_comparison/`. The tables are reproduced by:

```bash
python tools/ladder_audit.py      # needs results/, which is gitignored
python tools/split_audit.py       # needs only the committed manifest and split
```
