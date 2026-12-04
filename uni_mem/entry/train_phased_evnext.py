"""Phased GRPO entry — ingest scoring via EVIDENCE-INDEX recall (evindex variant).

Sibling of ``train_phased.py``. It REUSES that entry's ``run_training_phased``
verbatim by import, and only swaps the workflow env class to
``PhasedEvIndexEnv`` — the phased env whose ingest (stage-A) fixed-query scoring
recalls memories by the QA's EVIDENCE ids (via ``chunk_lineage`` inverted index)
instead of by question-text semantic search. Stage-B query scoring is unchanged.

Isolation: the stock phased code (``train_phased.py`` / ``phased_memory_env.py`` /
``phased_workflow.py``) is byte-unmodified. ``run_training_phased`` gained a
defaulted ``env_class`` kwarg (None → stock); this entry passes the evindex env.
The driver selecting this is ``grpo_phased_evnext.sh``; running the original
``grpo_phased_next.sh`` selects the stock path, unchanged.

Box-only (needs rllm/verl): the body is imported, so local import is side-effect-free.
"""
from __future__ import annotations

from .train_phased import run_training_phased
from ..environments.phased_evindex_env import PhasedEvIndexEnv


def main() -> None:  # pragma: no cover — box-only
    import hydra

    # Same frozen unified config as the stock phased entry (see train_phased.main
    # for why there is no separate phased yaml). Only the env class differs.
    @hydra.main(config_path="../configs", config_name="memory_grpo_unified", version_base=None)
    def _entry(config) -> None:
        run_training_phased(config, env_class=PhasedEvIndexEnv)

    _entry()


if __name__ == "__main__":  # pragma: no cover
    main()
