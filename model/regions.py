"""
regions.py
──────────
Body region → CT Hounsfield window, read from the preprocessing package.

The model needs exactly one thing from preprocessing/: the per-region CT HU
windows in pipeline_config.REGION_PROFILES. Those windows are what produced the
[0,1] floats in qc_workspace/output, so any code that converts a prediction back
to Hounsfield units has to use the same numbers. Re-typing them here would create
a second source of truth that silently rots the first time a window is retuned.

(This file was model/bootstrap.py, which also had to put Preprocessing/ on
sys.path. preprocessing/ is now a package, so only the lookup remains.)
"""

# ── Region → HU window ────────────────────────────────────────────────────────
# Imported lazily-but-once at module load so that a missing/renamed
# REGION_PROFILES fails loudly here rather than as a KeyError deep in a metric.

from preprocessing import pipeline_config as _cfg

REGION_PROFILES = _cfg.REGION_PROFILES
PREFIX_TO_REGION = _cfg.PREFIX_TO_REGION


def hu_window(body_region):
    """
    Return (win_min, win_max) in Hounsfield units for a body region.

    Unknown regions fall back to the 'default' profile rather than raising,
    matching how registration_service.region_for_patient resolves them, so a
    new patient prefix cannot crash a training run mid-epoch.
    """
    profile = REGION_PROFILES.get(body_region) or REGION_PROFILES["default"]
    return float(profile["ct_win_min"]), float(profile["ct_win_max"])


# A run that reads the packaged Kaggle dataset should not depend on the import
# above. package_for_kaggle.py writes these same values into the manifest
# as per-row hu_min/hu_max columns; this dict is the fallback used to build them
# and to sanity-check a manifest that arrives from elsewhere.
def region_windows():
    """Return {region: (win_min, win_max)} for every profile, 'default' included."""
    return {name: (float(p["ct_win_min"]), float(p["ct_win_max"]))
            for name, p in REGION_PROFILES.items()}
