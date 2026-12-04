"""New-stack (rllm-main + verl 0.8.0) evaluation entries for RL4Memory.

The agentic checkpoint eval (``run_eval``) drives ``MemoryAgentWorkflow`` via the
unified inference path (``UnifiedWorkflowEngine`` + ``OpenAIEngine``) instead of the
gone ``AgentExecutionEngine`` + ``MemoryAgent``. Everything downstream of the
rollout — record building, LLM judge, report writing, the mem0-aligned pass — is
imported unchanged from the legacy ``uni_mem.eval`` package (its modules are
rllm-free at import time). The mem0/full-context baselines are thin wrappers over
the legacy ones (rllm-main keeps the same ``DatasetRegistry`` API).

See ``docs/archive/framework_migration_study/migration_to_rllm_main.md`` for the design.
"""
