# MRI to CT synthesis

Synthesise CT from MRI with conditional GANs, trained on a 45-patient paired dataset that
spans brain, abdomen, musculoskeletal and spine. The repository covers the whole path:
raw DICOM, preprocessing and registration, human quality control, and training.

```
Raw_data_mri_ct/  --->  preprocessing/  --->  qc_app/  --->  qc_workspace/output/  --->  model/
 DICOM series            resample, N4,         review each      2161 accepted            manifest, split,
                         register, normalise   pair in a        [0,1] slice pairs        train, evaluate
                         (the library)         browser
```

`qc_app` does no image processing of its own. Every numerical step is a call into
`preprocessing`. Its output is the training set. `preprocessing.preprocess_2d` runs the
same pipeline in batch, with no review step.

## Layout

| path | what |
|---|---|
| `preprocessing/` | the pipeline, as a package |
| `qc_app/` | local browser tool to review pairs and write the training set ([README](qc_app/README.md)) |
| `model/` | GAN training: configs, networks, losses, trainer, evaluation ([README](model/README.md)) |
| `docs/` | all documentation, indexed in [docs/README.md](docs/README.md) |
| `tools/` | read-only audit scripts that reproduce numbers quoted in the docs |
| `tests/` | import, entry-point and config checks |

Not in git: `Raw_data_mri_ct/`, `qc_workspace/`, `results/`, `model/runs/`. They are
large and regenerable, so a fresh clone has none of them.

## Install

```bash
pip install -e ".[qc,train,dev]"     # or pick: preprocessing | qc | train
```

## Run

Everything runs from the repository root.

```bash
python -m preprocessing.preprocess_2d --help        # batch pipeline
python -m qc_app                                     # review tool, http://127.0.0.1:8000

python model/scripts/make_split.py                   # manifest + subject-level split (once)
python model/scripts/smoke_test.py                   # CPU wiring check, a few minutes
python model/scripts/train.py --config exp1_pix2pix.yaml

pytest                                               # tests/
```

Training normally runs on Kaggle. See
[docs/model/guides/kaggle_workflow.md](docs/model/guides/kaggle_workflow.md).
