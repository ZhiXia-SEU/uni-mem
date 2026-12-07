"""The eval env_class hook must survive the workflow's from_dict factory."""
from uni_mem.environments.agentic_memory_env import AgenticMemoryEnv


def test_factory_preserves_subclass_and_configuration():
    class ObservedEnv(AgenticMemoryEnv):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.observer_initialized = True

    task = {"conversation_id": "factory-check", "max_event_steps": 7}
    env = ObservedEnv.from_dict(task)
    assert type(env) is ObservedEnv
    assert env.observer_initialized
    assert env.max_event_steps == 7
    assert env.task["conversation_id"] == "factory-check"
    assert task["max_event_steps"] == 7  # caller-owned input remains intact


def test_base_factory_still_constructs_base_environment():
    assert type(AgenticMemoryEnv.from_dict({})) is AgenticMemoryEnv
