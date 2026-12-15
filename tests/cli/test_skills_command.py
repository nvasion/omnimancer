"""Tests for the /skills slash command."""

from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from rich.console import Console

from omnimancer.cli.commands import Command, SlashCommand, parse_command
from omnimancer.cli.skills_command import handle_skills_command
from omnimancer.core.skill_loader import SkillLoadResult
from omnimancer.core.skills import Skill, SkillCatalog, SkillProblem


@pytest.fixture(autouse=True)
def skills_on(monkeypatch):
    monkeypatch.delenv("OMNIMANCER_SKILLS", raising=False)


def make_cli(agent_engine=object()):
    buf = StringIO()
    errors = []
    cli = SimpleNamespace(
        console=Console(file=buf, width=200, force_terminal=False),
        engine=SimpleNamespace(agent_engine=agent_engine),
        _handle_chat_message=AsyncMock(),
        _show_error=errors.append,
        errors=errors,
        buf=buf,
    )
    return cli


def skill(name, source="project:.omnimancer", invocable=True):
    d = Path("/x") / name
    return Skill(name, "desc", source, d, d / "SKILL.md", None, invocable)


def slash(text):
    return parse_command(text)


def test_parse_skills_command():
    cmd = parse_command("/skills")
    assert cmd.parameters["command"] == SlashCommand.SKILLS


async def test_list_shows_skills_shadowed_and_problems():
    catalog = SkillCatalog(
        skills=[skill("alpha"), skill("beta", "user:.claude", False)],
        shadowed=[skill("alpha", "user:.claude")],
        problems=[SkillProblem("/p/bad/SKILL.md", "invalid frontmatter")],
    )
    cli = make_cli()
    with patch("omnimancer.cli.skills_command.discover_skills", return_value=catalog):
        await handle_skills_command(cli, slash("/skills"))
    out = cli.buf.getvalue()
    assert "alpha" in out and "beta" in out
    assert "Shadowed" in out
    assert "Problems" in out
    assert "/p/bad/SKILL.md" in out and "invalid frontmatter" in out
    assert "yes" in out and "no" in out


async def test_list_empty_names_places_searched():
    cli = make_cli()
    with patch(
        "omnimancer.cli.skills_command.discover_skills",
        return_value=SkillCatalog(),
    ):
        await handle_skills_command(cli, slash("/skills"))
    out = cli.buf.getvalue()
    assert ".omnimancer/skills" in out
    assert ".claude/skills" in out
    assert "plugins" in out


async def test_list_uses_real_discovery(tmp_path, monkeypatch):
    home = tmp_path / "home"
    proj = tmp_path / "proj"
    d = proj / ".omnimancer" / "skills" / "demo"
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text("---\nname: demo\ndescription: A demo\n---\nBody\n")
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setattr(Path, "cwd", lambda: proj)
    cli = make_cli(agent_engine=None)
    await handle_skills_command(cli, slash("/skills"))
    assert "demo" in cli.buf.getvalue()


async def test_invoke_submits_loaded_skill_as_chat_turn():
    cli = make_cli()
    big = "x" * 30000
    result = SkillLoadResult(True, big, None, skill("demo"))
    with patch(
        "omnimancer.cli.skills_command.load_skill",
        new=AsyncMock(return_value=result),
    ) as ls:
        await handle_skills_command(cli, slash("/skills demo a b"))
    ls.assert_awaited_once()
    args = ls.await_args.args
    assert args[0] == "demo" and args[1] == "a b"
    assert args[2] is cli.engine.agent_engine and args[3] == "user"
    cli._handle_chat_message.assert_awaited_once()
    sent = cli._handle_chat_message.await_args.args[0]
    assert isinstance(sent, Command)
    assert sent.content == big


async def test_invoke_failure_shows_error():
    cli = make_cli()
    result = SkillLoadResult(False, "", "Unknown skill 'nope'", None)
    with patch(
        "omnimancer.cli.skills_command.load_skill",
        new=AsyncMock(return_value=result),
    ):
        await handle_skills_command(cli, slash("/skills nope"))
    assert cli.errors == ["Unknown skill 'nope'"]
    cli._handle_chat_message.assert_not_awaited()


async def test_invoke_without_agent_engine_errors():
    cli = make_cli(agent_engine=None)
    await handle_skills_command(cli, slash("/skills demo"))
    assert cli.errors == ["Agent engine not available; cannot load skills."]


async def test_disabled_prints_one_line(monkeypatch):
    monkeypatch.setenv("OMNIMANCER_SKILLS", "0")
    cli = make_cli()
    await handle_skills_command(cli, slash("/skills"))
    assert "OMNIMANCER_SKILLS" in cli.buf.getvalue()
    await handle_skills_command(cli, slash("/skills demo"))
    assert len(cli.errors) == 1 and "OMNIMANCER_SKILLS" in cli.errors[0]
