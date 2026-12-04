"""Shared pytest fixtures for the RL4Memory test suite.

The project-root conftest.py already injects the repo into sys.path; this file
adds fixtures specific to tests:
- mock_mem0: forces Mem0Factory into mock mode and resets state per test
- sample_locomo_record / sample_longmemeval_record: minimal valid raw inputs
"""
from __future__ import annotations

import pytest


@pytest.fixture
def sample_locomo_record() -> dict:
    """A minimal but structurally complete LoCoMo record.

    ``dia_id`` follows the real-data ``D{session}:{turn}`` format so the
    evidence resolver can be tested end-to-end. Categories use the real
    LoCoMo integer scheme (1=multi-hop, 2=temporal, 3=open-domain,
    4=single-hop, 5=adversarial).
    """
    return {
        "sample_id": "sample_001",
        "conversation": {
            "speaker_a": "Nate",
            "speaker_b": "Joanna",
            "session_1": [
                {"speaker": "Nate", "dia_id": "D1:1", "text": "Hi Joanna!"},
                {"speaker": "Joanna", "dia_id": "D1:2", "text": "Hey Nate, how are you?"},
            ],
            "session_1_date_time": "August 15, 2023",
            "session_2": [
                {"speaker": "Nate", "dia_id": "D2:1", "text": "We had pizza last week."},
            ],
            "session_2_date_time": "August 22, 2023",
        },
        "qa": [
            {
                "question": "Where did Nate eat?",
                "answer": "pizza",
                "category": 4,  # single-hop
                "evidence": ["D2:1"],
            },
            {
                "question": "When was the last session?",
                "answer": ["August 22, 2023", "August 22"],
                "category": 2,  # temporal
                "evidence": ["D2:1"],
            },
        ],
    }


@pytest.fixture
def sample_locomo_record_with_photo() -> dict:
    """Variant with a turn that carries blip_caption + query (photo tag path)."""
    return {
        "sample_id": "sample_photo",
        "conversation": {
            "speaker_a": "Caroline",
            "speaker_b": "Mel",
            "session_1": [
                {
                    "speaker": "Caroline",
                    "dia_id": "D1:1",
                    "text": "Look at this",
                    "img_url": ["https://x/y.jpg"],
                    "blip_caption": "a dog walking past a wall",
                    "query": "dog wall",
                },
                {
                    "speaker": "Mel",
                    "dia_id": "D1:2",
                    "text": "",
                    "blip_caption": "a sunset over the ocean",
                },
            ],
            "session_1_date_time": "May 8, 2023",
        },
        "qa": [
            {
                "question": "What did Caroline share?",
                "answer": "a dog photo",
                "category": 4,
                "evidence": ["D1:1"],
            },
        ],
    }


@pytest.fixture
def sample_longmemeval_record() -> dict:
    """A minimal LongMemEval record (single QA + small haystack)."""
    return {
        "question_id": "q_042",
        "question_type": "multi-session",
        "question": "What language is the user learning?",
        "answer": "Rust",
        "question_date": "2024-03-15",
        "haystack_session_ids": [1, 5],
        "haystack_dates": ["2024-01-03", "2024-02-10"],
        "haystack_sessions": [
            [
                {"role": "user", "content": "I just signed up for a Rust course."},
                {"role": "assistant", "content": "Nice, Rust is great."},
            ],
            [
                {"role": "user", "content": "Still grinding through Rust ownership.", "has_answer": True},
                {"role": "assistant", "content": "Stick with it."},
            ],
        ],
        "answer_session_ids": [1, 5],
    }
