"""Tests for the [SKILL:name] marker on the marker fallback path."""

import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from omnimancer.cli import agent_loop
from omnimancer.cli.agent_loop import AgentLoopMixin
from omnimancer.cli.system_prompts import OPERATION_MARKERS_SECTION
from omnimancer.core.skill_loader import SkillLoadResult


class MarkerHarness(AgentLoopMixin):
    """Minimal marker parser host."""

    def __init__(self) -> None:
        self.agent_engine = object()
        self.engine = SimpleNamespace(agent_engine=self.agent_engine)
        self.errors: list[str] = []

    def _show_error(self, message: str) -> None:
        self.errors.append(message)


async def test_skill_marker_loads_and_replaces() -> None:
    host = MarkerHarness()
    load = AsyncMock(return_value=SkillLoadResult(success=True, content="BODY"))
    with patch("omnimancer.cli.agent_loop.load_skill", load):
        out = await host._parse_and_execute_operations("go [SKILL:demo] now")
    assert "📘 Skill 'demo' loaded" in out
    assert "BODY" in out
    assert "[SKILL:demo]" not in out
    load.assert_awaited_once_with("demo", "", host.agent_engine, "marker")


async def test_skill_marker_with_args() -> None:
    host = MarkerHarness()
    load = AsyncMock(return_value=SkillLoadResult(success=True, content="B"))
    with patch("omnimancer.cli.agent_loop.load_skill", load):
        await host._parse_and_execute_operations(
            "[SKILL:superpowers:brainstorming a new cli]"
        )
    load.assert_awaited_once_with(
        "superpowers:brainstorming", "a new cli", host.agent_engine, "marker"
    )


async def test_skill_marker_not_truncated_at_5000() -> None:
    host = MarkerHarness()
    body = "x" * 20000
    load = AsyncMock(return_value=SkillLoadResult(success=True, content=body))
    with patch("omnimancer.cli.agent_loop.load_skill", load):
        out = await host._parse_and_execute_operations("[SKILL:big]")
    assert body in out


async def test_skill_marker_failure_message() -> None:
    host = MarkerHarness()
    load = AsyncMock(return_value=SkillLoadResult(success=False, error="nope"))
    with patch("omnimancer.cli.agent_loop.load_skill", load):
        out = await host._parse_and_execute_operations("[SKILL:missing]")
    assert "❌ Failed to load skill 'missing': nope" in out


async def test_skill_marker_repeated_loads_once() -> None:
    host = MarkerHarness()
    load = AsyncMock(return_value=SkillLoadResult(success=True, content="B"))
    with patch("omnimancer.cli.agent_loop.load_skill", load):
        out = await host._parse_and_execute_operations("[SKILL:demo] and [SKILL:demo]")
    assert load.await_count == 1
    assert "[SKILL:demo]" not in out


def test_skill_marker_counts_as_operation() -> None:
    assert any(
        re.search(p, "[SKILL:demo]", re.DOTALL) for p in agent_loop._OPERATION_PATTERNS
    )


def test_marker_section_documents_skill() -> None:
    assert "[SKILL:" in OPERATION_MARKERS_SECTION
