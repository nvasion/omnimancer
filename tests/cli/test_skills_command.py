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


async def test_invoke_marks_submission_to_skip_file_mentions():
    cli = make_cli()
    result = SkillLoadResult(True, "see @.env", None, skill("demo"))
    with patch(
        "omnimancer.cli.skills_command.load_skill",
        new=AsyncMock(return_value=result),
    ):
        await handle_skills_command(cli, slash("/skills demo"))
    sent = cli._handle_chat_message.await_args.args[0]
    assert sent.parameters["skip_file_mentions"] is True


def make_turn_cli():
    """A CommandLineInterface with just enough wiring for one chat turn."""
    from unittest.mock import MagicMock

    from omnimancer.cli.interface import CommandLineInterface

    cli = CommandLineInterface.__new__(CommandLineInterface)
    cli.console = Console(file=StringIO(), width=200)
    cli._show_user_message = lambda content: None
    cli._show_error = lambda message: None
    cli.agent_manager = None
    cli.progress_indicator = MagicMock()
    cli.signal_handler = MagicMock()

    async def run(operation, **kwargs):
        await operation()

    cli.cancellation_handler = SimpleNamespace(start_cancellable_operation=run)
    provider = MagicMock()
    provider.supports_streaming.return_value = False
    cli.engine = MagicMock()
    cli.engine.current_provider = provider
    cli.engine.config_manager.get_config.return_value = MagicMock()
    cli.engine.send_message = AsyncMock(
        return_value=SimpleNamespace(is_success=False, error="stop")
    )
    return cli


@pytest.mark.parametrize("skip, expect_injected", [(True, False), (False, True)])
async def test_turn_expands_file_mentions_unless_skipped(
    tmp_path, monkeypatch, skip, expect_injected
):
    (tmp_path / "secret.txt").write_text("TOPSECRET")
    monkeypatch.setattr(Path, "cwd", lambda: tmp_path)
    cli = make_turn_cli()
    command = Command.create_chat_message("please read @secret.txt")
    if skip:
        command.parameters["skip_file_mentions"] = True
    await cli._handle_chat_message_turn(command)
    sent = cli.engine.send_message.await_args.args[0]
    assert ("TOPSECRET" in sent) is expect_injected
    assert "@secret.txt" in sent


async def test_invoked_skill_with_markup_shows_short_summary_not_body():
    cli = make_turn_cli()
    del cli._show_user_message  # use the real DisplayMixin panel
    cli._handle_chat_message = cli._handle_chat_message_turn
    body = "Step [/COMMAND_EXEC] then [x] and [/\\] SKILL-BODY-TEXT"
    result = SkillLoadResult(True, body, None, skill("demo"))
    with patch(
        "omnimancer.cli.skills_command.load_skill",
        new=AsyncMock(return_value=result),
    ):
        await handle_skills_command(cli, slash("/skills demo a b"))
    out = cli.console.file.getvalue()
    assert "/skills demo a b" in out
    assert "SKILL-BODY-TEXT" not in out
    sent = cli.engine.send_message.await_args.args[0]
    assert "SKILL-BODY-TEXT" in sent


async def test_invoke_sets_short_display_text():
    cli = make_cli()
    result = SkillLoadResult(True, "x" * 500, None, skill("demo"))
    with patch(
        "omnimancer.cli.skills_command.load_skill",
        new=AsyncMock(return_value=result),
    ):
        await handle_skills_command(cli, slash("/skills demo a b"))
    sent = cli._handle_chat_message.await_args.args[0]
    assert sent.parameters["display_text"] == "/skills demo a b"
    assert sent.content == "x" * 500


def test_user_message_panel_never_parses_markup():
    from omnimancer.cli.interface import CommandLineInterface

    cli = CommandLineInterface.__new__(CommandLineInterface)
    cli.console = Console(file=StringIO(), width=200)
    cli._show_user_message("[/x] [b]y[/b]")
    assert "[/x] [b]y[/b]" in cli.console.file.getvalue()


async def test_invoke_failure_error_is_markup_escaped():
    from rich.markup import render

    cli = make_cli()
    error = "Skill 'bad' is unavailable: malformed YAML [/x] (/p/bad/SKILL.md)"
    result = SkillLoadResult(False, "", error, None)
    with patch(
        "omnimancer.cli.skills_command.load_skill",
        new=AsyncMock(return_value=result),
    ):
        await handle_skills_command(cli, slash("/skills bad"))
    assert render(cli.errors[0]).plain == error
