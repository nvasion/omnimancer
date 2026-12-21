"""Production seam: real AgentEngine, ToolHandler, discovery; load_skill unpatched."""

from pathlib import Path

import pytest

from omnimancer.cli.system_prompts import build_agent_prompt
from omnimancer.cli.tool_handler import ToolHandler
from omnimancer.core.agent.tool_definitions import CODING_AGENT_TOOLS, SKILL_TOOL
from omnimancer.core.agent_engine import AgentEngine
from omnimancer.core.config_manager import ConfigManager
from omnimancer.core.models import ToolCall


def test_skill_tool_is_not_a_coding_agent_tool():
    # H2L hands CODING_AGENT_TOOLS to planners and workers; Skill must stay out.
    assert SKILL_TOOL not in CODING_AGENT_TOOLS
    assert "Skill" not in [t.name for t in CODING_AGENT_TOOLS]


@pytest.fixture
def seam(tmp_path, monkeypatch):
    for var in (
        "OMNIMANCER_SKILLS",
        "OMNIMANCER_SKILLS_CLAUDE",
        "OMNIMANCER_SKILLS_BYTES",
    ):
        monkeypatch.delenv(var, raising=False)
    home = tmp_path / "home"
    project = tmp_path / "project"
    home.mkdir()
    project.mkdir()
    (project / ".git").mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(Path, "cwd", classmethod(lambda cls: project))
    monkeypatch.setattr(
        "omnimancer.cli.system_prompts.load_project_instructions", lambda: ""
    )
    root = home / ".omnimancer" / "skills"
    for name in ("demo", "secret-notes"):
        d = root / name
        d.mkdir(parents=True)
        (d / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: does {name}\n---\nBODY-{name}\n",
            encoding="utf-8",
        )
    config_manager = ConfigManager(str(tmp_path / "config.json"))
    config_manager.get_config()
    engine = AgentEngine(config_manager, base_path=project)
    return engine, ToolHandler(engine)


async def test_skill_tool_end_to_end_through_real_engine(seam):
    engine, handler = seam
    assert "Skill" in [t.name for t in handler.get_tool_definitions()]

    ok = await handler.execute_tool_call(
        ToolCall(name="Skill", arguments={"skill": "demo"})
    )
    assert ok.error is None, ok.error
    assert "BODY-demo" in ok.content

    prompt = build_agent_prompt(supports_tools=True, agent_engine=engine)
    assert "- demo: does demo" in prompt
    assert "secret-notes" not in prompt

    hidden = await handler.execute_tool_call(
        ToolCall(name="Skill", arguments={"skill": "secret-notes"})
    )
    assert hidden.error and "Unknown skill" in hidden.error
    assert "BODY-secret-notes" not in hidden.content
