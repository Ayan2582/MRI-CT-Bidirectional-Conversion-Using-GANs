"""
preprocessing
─────────────
The 2D MRI-CT preprocessing pipeline: DICOM series in, paired [0,1] float32
slices out.

Deliberately has no import-time side effects. `pipeline_config` in particular
must stay importable on its own, without pulling in SimpleITK, because
model/regions.py reads the HU windows from it on machines (Kaggle) that never
run the pipeline itself.

Entry points, all run from the repository root:

    python -m preprocessing.preprocess_2d        the pipeline
    python -m preprocessing.registration_idea    register one CT/MRI slice pair
    python -m preprocessing.sweep_idea           experiment: sweep the method
    python -m preprocessing.registration_demo    experiment: not production
"""
