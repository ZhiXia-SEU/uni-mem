"""Importing this package self-registers every harness version.

v4_3 is the only shipped version. To add one, copy ``v4_3`` to ``v5_myfork``,
edit ``name``/``forked_from`` in its ``__init__.py``, and add an import line here.
"""
from __future__ import annotations

from . import v4_3 as _v4_3  # noqa: F401
