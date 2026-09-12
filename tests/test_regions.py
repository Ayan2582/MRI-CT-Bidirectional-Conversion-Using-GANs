"""
model/regions.py reports the windows preprocessing/ actually used.

The CT arrays were normalised with preprocessing.pipeline_config.REGION_PROFILES.
Converting a prediction back to Hounsfield units with any other numbers is silently
wrong, so the model side must read those values rather than copy them.
"""

import pytest

from model import regions
from preprocessing import pipeline_config


@pytest.mark.parametrize("region", sorted(pipeline_config.REGION_PROFILES))
def test_hu_window_matches_pipeline(region):
    profile = pipeline_config.REGION_PROFILES[region]
    assert regions.hu_window(region) == (profile["ct_win_min"], profile["ct_win_max"])


def test_brain_window():
    assert regions.hu_window("brain") == (0.0, 80.0)


def test_unknown_region_falls_back_to_default():
    assert regions.hu_window("not_a_region") == regions.hu_window("default")


def test_region_windows_covers_every_profile():
    assert set(regions.region_windows()) == set(pipeline_config.REGION_PROFILES)


def test_every_patient_prefix_has_a_profile():
    assert set(pipeline_config.PREFIX_TO_REGION.values()) <= set(pipeline_config.REGION_PROFILES)
