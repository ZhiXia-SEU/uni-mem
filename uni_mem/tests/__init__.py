"""In-package test suite.

* repository-level ``tests/`` — cross-cutting mechanism tests (env, tools,
  harness, data, rewards, eval scoring);
* THIS directory — tests for the training-side layers (workflow, trainer,
  entry guards, SFT pipeline) and their helpers.

Both directories run with a plain ``PYTHONPATH=. pytest -q`` and need no GPU.
"""
