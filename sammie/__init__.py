import os
import shutil
import sys

_APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODELS_DIR = os.path.join(_APP_DIR, "models")

# The model packages live in <app>/models but are imported by their
# top-level names (sam2, matanyone, ...), so that folder must be on sys.path.
if _MODELS_DIR not in sys.path:
    sys.path.insert(0, _MODELS_DIR)


def _only_cache(folder):
    """True if the folder holds nothing but Python bytecode caches."""
    for root, dirs, files in os.walk(folder):
        if any(os.path.islink(os.path.join(root, d)) for d in dirs):
            return False
        in_cache = os.path.basename(root) == "__pycache__"
        if any(not (in_cache and f.endswith((".pyc", ".pyo"))) for f in files):
            return False
    return True


def _remove_old_model_folders():
    """Deletes what is left at the old locations after the move to models/."""
    for name in ("matanyone", "minimax_remover", "propainterx", "sam2", "videomama"):
        old = os.path.join(_APP_DIR, name)
        if (os.path.isdir(old) and not os.path.islink(old)
                and os.path.isdir(os.path.join(_MODELS_DIR, name))
                and _only_cache(old)):
            shutil.rmtree(old, ignore_errors=True)


_remove_old_model_folders()