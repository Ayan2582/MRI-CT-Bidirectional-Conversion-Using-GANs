"""
bootstrap.py
────────────
The single place qc_app reaches into the preprocessing package.

This used to put Preprocessing/ on sys.path, because those modules imported
each other by bare name and were not a package. They are now (`preprocessing/`,
installed with `pip install -e .`), so this is a plain re-export. It is kept,
rather than inlined into its four consumers, so there is still exactly one
place to look when an import from the pipeline fails.
"""

import os
import types

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def preprocessing_modules():
    """
    Import and return the production modules, as a single namespace object.

    An import failure is re-raised naming the module, so it reports which one
    was missing rather than surfacing as a bare ImportError halfway through a
    request.
    """
    import importlib

    ns = types.SimpleNamespace()
    for attr, name in (
        ("cfg",      "pipeline_config"),
        ("io_utils", "io_utils"),
        ("img_proc", "image_processing"),
        ("norm",     "normalization"),
        ("export",   "export_utils"),
        ("reg_idea", "registration_idea"),
    ):
        try:
            setattr(ns, attr, importlib.import_module(f"preprocessing.{name}"))
        except ImportError as e:
            raise RuntimeError(
                f"Failed to import 'preprocessing.{name}': {e}. "
                f"Is the project installed? Run `pip install -e .` from {REPO_ROOT}."
            ) from e
    return ns
