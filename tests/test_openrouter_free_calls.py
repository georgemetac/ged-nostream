from __future__ import annotations

import logging

import pytest

from metaculus_bot import credit_telemetry
from metaculus_bot.constants import OPENROUTER_FREE_REQUEST_WINDOW_S, OPENROUTER_FREE_REQUESTS_PER_MINUTE


@pytest.mark.asyncio
async def test_free_call_limiter_caps_sliding_window_and_tracks_question(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [0.0]

    async def advance_time(seconds: float) -> None:
        now[0] += seconds

    monkeypatch.setattr(credit_telemetry.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(credit_telemetry.asyncio, "sleep", advance_time)
    limiter = credit_telemetry._OpenRouterFreeCallLimiter(limit=2, window_s=60.0)

    await limiter.acquire("openrouter/vendor/first:free", "question-1")
    await limiter.acquire("openrouter/vendor/second:free", "question-2")
    await limiter.acquire("openrouter/vendor/third:free", "question-1")
    await limiter.acquire("openrouter/vendor/paid", None)

    assert now[0] >= 60.0
    assert limiter.counts() == (3, {"question-1": 2, "question-2": 1})


@pytest.mark.asyncio
async def test_call_count_logs_are_question_scoped(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    limiter = credit_telemetry._OpenRouterFreeCallLimiter(limit=19, window_s=60.0)
    monkeypatch.setattr(credit_telemetry, "_OPENROUTER_FREE_CALL_LIMITER", limiter)
    token = credit_telemetry.set_llm_question_ref(650)
    try:
        await credit_telemetry.acquire_openrouter_free_call_slot("openrouter/vendor/model:free")
    finally:
        credit_telemetry.reset_llm_question_ref(token)

    with caplog.at_level(logging.INFO, logger="metaculus_bot.credit_telemetry"):
        credit_telemetry.log_openrouter_free_call_counts()

    assert "OPENROUTER_FREE_CALLS: question=650 calls=1" in caplog.text
    assert "OPENROUTER_FREE_CALLS_TOTAL: calls=1 questions=1" in caplog.text


def test_free_call_limit_stays_below_twenty_per_minute() -> None:
    assert OPENROUTER_FREE_REQUESTS_PER_MINUTE < 20
    assert OPENROUTER_FREE_REQUEST_WINDOW_S == 60.0
