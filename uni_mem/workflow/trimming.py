"""Event-window context trimming — pure functions, no rllm/agent deps.

Physical copy of ``MemoryAgent._trim_messages_to_recent_rounds``
(``rl4memory/agents/memory_agent.py:183-204``), de-methodized. We copy rather
than import because ``rl4memory.agents.memory_agent`` arms four legacy
monkeypatches at import time (``memory_agent.py:214-285``) that target
``rllm.trainer.verl.agent_ppo_trainer`` — a module that does not exist on rllm
main. Importing it would be a hygiene problem (harmless try/except, but wrong
stack). The new workflow owns its trimming outright.

Why trimming matters for the new transform: the unified verl transform merges
consecutive steps into one training row *only* when the next step's prompt token
ids are a byte-exact prefix-extension of the running sequence
(``rllm/trainer/verl/transform.py:375-398``). Trimming the message window at each
event boundary makes the next event's prompt NOT a prefix of the previous → the
transform breaks the row → one training row per event, which is the packing
semantics RL4Memory wants (see migration doc §2.2, R-6).
"""
from __future__ import annotations

CURRENT_EVENT_ROUNDS = 1
"""Keep only the current event round. Matches ``memory_agent._CURRENT_EVENT_ROUNDS``."""


def trim_messages_to_recent_rounds(messages: list[dict], k: int) -> list[dict]:
    """Return ``messages[0]`` (system) + the last ``k`` rounds.

    A "round" starts at a ``role == "user"`` message and extends through all
    subsequent assistant/tool messages until the next user message. We drop whole
    rounds only — never split a round — so tool_call / tool_response pairing inside
    the assistant message is preserved (Qwen/OpenAI chat templates require that).

    Pure function: returns a new list, does not mutate ``messages``. (The original
    method reassigned ``self.messages``; callers here rebind their local instead.)
    """
    if len(messages) <= 1:
        return list(messages)
    system_msg = messages[0]
    if k <= 0:
        return [system_msg]
    rest = messages[1:]
    # Indices of user messages = round boundaries.
    user_starts = [i for i, m in enumerate(rest) if m.get("role") == "user"]
    if len(user_starts) <= k:
        return list(messages)  # nothing to trim
    cutoff = user_starts[-k]  # first index of the oldest round we KEEP
    return [system_msg] + rest[cutoff:]
