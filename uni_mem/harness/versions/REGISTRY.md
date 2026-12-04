# Harness versions

`v4_3` is the only version shipped in this repository. It is the version used
for every reported experiment (SFT data, GRPO training, evaluation).

## Version table

| version | forked_from | purpose | spec_hash (short) | status |
|---|---|---|---|---|
| `v4_3` | — (root) | Update-expanded policy without the create-over-update ranking: explicit correction/supersession of the same event / preference / relationship is a legal `update_memory` trigger, and neither the system prompt's create-preference sentence nor the uppercase `ONLY` in the tool description constrains it. | `3198fc1a` | `frozen` |

Verify:

```bash
PYTHONPATH=. python -c "from uni_mem.harness import build_harness; print(build_harness('v4_3', mode='rl').manifest()['spec_hash'][:8])"
# expected: 3198fc1a
```

`spec_hash` covers exactly the fields that invalidate previously generated SFT
parquet / checkpoints: the system prompt text, the four event prompt templates,
the policy tool schemas (names, descriptions, `limit` defaults), and the
provenance-sensitive env knobs (`memory_id_alias`, `ingestion_chunk_size`,
search limits, `recent_dialogue_*`, `search_render`, `search_limit_mode`,
`conv_truncate_tokens`). Reward weights and runtime guards live in
`bake_params` and do not move the hash.

## When you must reload SFT data

Changing any hashed field means the old parquet no longer matches the RL
config; the training entry refuses to start on a found-but-mismatched
`harness.json`. Regenerate the SFT data instead of editing the number.

To check a change before committing to it:

```bash
python -m uni_mem.harness show v4_3
python -m uni_mem.harness diff <vA> <vB>     # ⚠ RELOAD REQUIRED vs ✓ REUSABLE
```

## Forking a new version

```bash
cp -r uni_mem/harness/versions/v4_3 uni_mem/harness/versions/v5_myfork
# edit v5_myfork/{prompts,tools,params}.py and name/forked_from in __init__.py
# add an import line in uni_mem/harness/versions/__init__.py (self-registration)
# add a row to this table
```

`spec.validate()` runs at registration and rejects malformed forks (search-limit
ordering, missing template placeholders, tool-set mismatches).
