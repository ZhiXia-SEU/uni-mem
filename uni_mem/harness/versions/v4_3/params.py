"""v4_3 env and reward defaults, value-identical to v4_1."""
from __future__ import annotations

ENV_PARAMS = {
    "memory_id_alias": True,
    "recent_dialogue_mode": "window",
    "recent_dialogue_k": 10,
    "ingestion_chunk_size": 2,
    "agentic_search_limit": 10,
    "agentic_query_search_limit": 20,
    "agentic_search_max_limit": 200,
    "search_limit_mode": "cap_only",
    "max_searches_per_event": 5,
    "strict_agentic_protocol": True,
    "max_event_steps": 24,
    "max_consecutive_invalid_actions": 3,
    "max_consecutive_duplicate_search": 3,
    "max_event_output_tokens": 0,
    "search_render": "compact",
    "conv_truncate_tokens": None,
}

REWARD_DEFAULTS = {
    "bonus_weight": 0.05,
    "max_pred_len": 200,
    "exclude_categories": (5,),
    "write_bonus_weight": 0.0,
    "skip_penalty_weight": 0.0,
}
