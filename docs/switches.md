# Training switches: event-wise credit and update-robust attribution

Two independent mechanisms sit on top of the GRPO update. Both are off by
default in the code and enabled explicitly by the launch script; the table
below is the authoritative mapping from concept → flag → code path.

| concept (paper) | launch flag | config key | default in `grpo_phased_evnext.sh` | what it does |
|---|---|---|---|---|
| Per-event commit (prerequisite) | — (pinned) | `rllm.credit.commit_mode=per_event_judge` | pinned | One named trajectory per env event; the per-event judge verdict is the only commit signal. Phased training raises without it. |
| Judge as reward anchor | `USE_JUDGE_OUTCOME=1` | `rllm.reward.use_judge_outcome` | `true` | Reward anchor becomes the graded judge verdict (`avg_A_strict`) instead of F1. |
| Event-wise credit — query side | `QUERY_REANSWER_GATE=1` | `rllm.credit.query_reanswer_gate` | `true` (phasel script) | A wrong answer is re-answered over the memories whose `chunk_lineage` intersects the query's gold evidence. Re-answer 1 → query reward 0 (memory existed, retrieval missed, the query policy learns). Re-answer 0/None → query event masked (memory absent; not the query policy's fault). |
| Event-wise credit — single-stage | `REANSWER_LOCALIZE=1` | `rllm.credit.reanswer_localize` | `false` (and pinned false in the phased script) | Single-stage alternative: a right evidence-indexed re-answer credits the owning ingest event +1.0 instead of 0.0. Mutually exclusive with the gate above. |
| Update-robust attribution | `REANSWER_INCLUDE_SUPERSEDED=1` | `rllm.credit.reanswer_include_superseded` | `false` → **set to 1 for the paper recipe** | `update_memory` keeps the text versions it overwrites on the record's payload metadata; both the stage-A evidence-indexed recall and the stage-B re-answer feed current + superseded text to the answerer. Prevents "written correctly, later overwritten, scored as a write miss". |
| How many versions to keep | `SUPERSEDED_KEEP_N=2` | `rllm.credit.superseded_keep_n` | `2` | Bounds Qdrant payload growth and answerer context. Only read when the flag above is on. |
| Drop zero-signal groups | `rllm.credit.drop_no_signal_groups=true` | same | `false` | Drops constant-reward / singleton groups before the DataProto is built. Changes the effective gradient scale (denominator shrinks) — do not reuse an lr across an on/off pair. |
| Alternation schedule | `ALT_INGEST_STEPS` / `ALT_QUERY_STEPS` | `rllm.phased.alt_*_steps` | `1` / `1` | `κ_con` consecutive construction updates, then `κ_ret` retrieval updates. |

## Recommended combinations

**Paper recipe (two-stage, both mechanisms on):**

```bash
USE_JUDGE_OUTCOME=1 QUERY_REANSWER_GATE=1 \
REANSWER_INCLUDE_SUPERSEDED=1 SUPERSEDED_KEEP_N=2 \
bash uni_mem/scripts/grpo_phased_evnext.sh
```

**Ablations:**

```bash
# no update-robust attribution
REANSWER_INCLUDE_SUPERSEDED=0 ...
# no event-wise gate (query events go back to the plain per-QA verdict)
QUERY_REANSWER_GATE=0 ...
# unbalanced alternation
ALT_INGEST_STEPS=8 ALT_QUERY_STEPS=1 ...
```

## Constraints enforced at startup

- `commit_mode` must be `per_event_judge` for phased training
  (`guard_phased_config` raises otherwise).
- `use_judge_outcome` must be true for the same reason.
- `reanswer_include_superseded=1` is rejected under `search_render=full`
  (`_check_superseded_render`); `v4_3` ships `compact`, so the default is fine.
- Both alternation legs must be ≥ 1.

## Where the code lives

| piece | file |
|---|---|
| event scoring / masking for stage A and B | `uni_mem/environments/phased_evindex_env.py` |
| lineage index + superseded recall | `uni_mem/environments/agentic_memory_env.py` |
| keeping overwritten versions in the payload | `uni_mem/tools/patched_mem0_memory.py` (`_merge_superseded`, `_merge_chunk_lineage`) |
| per-event commit + reward threading | `uni_mem/workflow/phased_workflow.py`, `uni_mem/trainer/phased_backend_ext.py` |
| flag reading / guards | `uni_mem/entry/train_phased.py`, `uni_mem/entry/train_memory_agent.py` |
| launch defaults | `uni_mem/scripts/grpo_phased_evnext.sh` |
