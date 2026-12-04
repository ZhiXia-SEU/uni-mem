"""Project-root conftest: puts the repository root on ``sys.path``.

Auto-loaded by pytest, so ``import uni_mem`` works without installing the
package and without a pyproject.toml.
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
