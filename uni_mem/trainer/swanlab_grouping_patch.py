"""Restore prefix grouping for swanlab-local dashboard charts (monkeypatch).

New-generation swanlab (>=0.8) demoted local-dashboard support into
``swanlab/deprecated/local.py``'s ``LocalCallbacker`` ("过渡方案 by vibe
coding"). That rewrite hardcodes every chart's namespace to ``"default"``
(``_ColumnInfo.__init__``: ``self.section_name = "default"``), so `swanlab
watch` renders one flat, ungrouped wall of metrics — old swanlab derived the
namespace from the key's first ``/`` segment (``batch/avg_f1`` → group
``batch``). This patch restores exactly that: after the stock ``__init__``
runs, ``section_name`` is overwritten with the first path segment when the key
contains ``/`` (slash-less keys keep ``"default"``).

Verified end-to-end against swanlab 0.9.0 + swanboard 0.1.10b2 (2026-07-20,
throwaway venv): stock puts all charts in ``default``; armed, the namespace
table carries ``actor`` / ``batch`` / ``critic`` rows with correct Display
links, and metric values are untouched (the patch runs at chart *creation*
only, never on the log path).

Arming point: ``backend_ext.get_backend_class()`` — called inside the Ray
TaskRunner actor right before ``UnifiedTrainer`` is constructed, i.e. before
``_setup_logging`` → ``Tracking`` → ``swanlab.init`` registers the
LocalCallbacker in that same process. Old swanlab (native local dashboard, no
``swanlab.deprecated.local`` module) → ImportError → no-op, so the arm is
version-agnostic and safe to call unconditionally.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_ARMED_FLAG = "_rl4mem_prefix_grouping_armed"


def arm_swanlab_local_grouping() -> bool:
    """Patch ``_ColumnInfo`` so chart namespaces come from the key prefix.

    Idempotent; returns True when the patch is (already) armed, False when the
    running swanlab has no deprecated local module to patch (old swanlab with
    native grouping, or swanlab absent) — both fine, hence never raises.
    """
    try:
        from swanlab.deprecated import local as _sl_local
    except ImportError:
        logger.debug("swanlab.deprecated.local not importable — prefix-grouping patch not needed")
        return False

    cls = getattr(_sl_local, "_ColumnInfo", None)
    if cls is None:  # upstream renamed the class — degrade to ungrouped, don't break training
        logger.warning("swanlab.deprecated.local._ColumnInfo missing — dashboard stays ungrouped")
        return False
    if getattr(cls, _ARMED_FLAG, False):
        return True

    stock_init = cls.__init__

    def _grouped_init(self, key, kid, chart_type):
        stock_init(self, key, kid, chart_type)
        # Defensive: a weird key must never break chart creation (swanlab's
        # callback dispatcher would swallow the error and drop the chart).
        try:
            if isinstance(key, str) and "/" in key:
                first = key.split("/", 1)[0]
                if first:
                    self.section_name = first
        except Exception:
            logger.exception("prefix-grouping patch failed for key %r — chart falls back to 'default'", key)

    cls.__init__ = _grouped_init
    setattr(cls, _ARMED_FLAG, True)
    logger.info("swanlab local-dashboard prefix grouping armed (namespace = key prefix before '/')")
    return True
