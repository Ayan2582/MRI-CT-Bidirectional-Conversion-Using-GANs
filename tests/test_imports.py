"""
Every module in the three packages imports.

A leftover bare sibling import (`import pipeline_config` rather than
`from . import pipeline_config`) only fails when that module is imported, which
for most of preprocessing/ means halfway through a pipeline run. This finds it
in a second.
"""

import importlib
import pkgutil

import pytest

PACKAGES = ("preprocessing", "model", "qc_app")


def _modules():
    for pkg in PACKAGES:
        root = importlib.import_module(pkg)
        yield pkg
        for info in pkgutil.walk_packages(root.__path__, pkg + "."):
            if info.name.endswith("__main__"):
                continue  # importing it would start the server
            yield info.name


@pytest.mark.parametrize("name", list(_modules()))
def test_module_imports(name):
    importlib.import_module(name)


def test_pipeline_config_needs_no_simpleitk():
    """model/regions.py reads pipeline_config on machines that never run the pipeline."""
    import subprocess
    import sys

    code = (
        "import sys; sys.modules['SimpleITK'] = None\n"
        "import preprocessing.pipeline_config as c\n"
        "assert c.REGION_PROFILES\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
