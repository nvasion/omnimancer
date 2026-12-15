"""Tests for loading skills through the operation gate."""

import os
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from omnimancer.core.agent.types import OperationResult, OperationType
from omnimancer.core.agent_engine import AgentEngine
from omnimancer.core.models import (
    Config,
    HookCommand,
    HooksConfig,
    PermissionRule,
    PermissionsConfig,
    ProviderConfig,
)
from omnimancer.core.skill_loader import (
    MAX_SKILL_CHARS,
    load_skill,
    render_skill_body,
    resolve_skill,
)
from omnimancer.core.skills import Skill, SkillCatalog


@pytest.fixture(autouse=True)
def _skills_on(monkeypatch):
    monkeypatch.delenv("OMNIMANCER_SKILLS", raising=False)


def _skill(
    tmp_path: Path,
    name: str = "x",
    body: str = "Do the thing.",
    invocable: bool = True,
    plugin_root=None,
) -> Skill:
    d = tmp_path / name.replace(":", "_")
    d.mkdir(parents=True, exist_ok=True)
    f = d / "SKILL.md"
    f.write_text(f"---\nname: {name}\ndescription: d\n---\n{body}", encoding="utf-8")
    return Skill(name, "d", "user:.omnimancer", d, f, plugin_root, invocable)


def _bare(*names: str) -> SkillCatalog:
    return SkillCatalog(
        skills=[
            Skill(n, "d", "s", Path("/x") / n, Path("/x") / n / "SKILL.md", None, True)
            for n in names
        ]
    )


def _engine(skill_text: str = "", perms=None, hooks=None) -> AgentEngine:
    config = Config(
        default_provider="openai",
        providers={"openai": ProviderConfig(api_key="k", model="gpt-4")},
        storage_path="/tmp/omnimancer_skill_loader_test",
        permissions=perms or PermissionsConfig(),
        hooks=hooks or HooksConfig(),
    )
    engine = AgentEngine.__new__(AgentEngine)
    cm = MagicMock()
    cm.get_config.return_value = config
    engine.config_manager = cm
    engine.operation_history = []
    engine._generate_preview = AsyncMock(return_value="preview")
    engine._execute_operation = AsyncMock(
        return_value=OperationResult(success=True, data=skill_text)
    )
    return engine


async def test_loads_body_through_gate_with_skill_tag(tmp_path):
    skill = _skill(tmp_path)
    engine = _engine(skill.skill_file.read_text())
    result = await load_skill("x", "", engine, "native", _cat(skill))
    assert result.success, result.error
    assert "Do the thing." in result.content
    engine._execute_operation.assert_awaited_once()
    op = engine._execute_operation.await_args.args[0]
    assert op.type is OperationType.FILE_READ
    assert op.data["_tool_name"] == "Skill"
    assert op.data["_invocation"] == "native"
    assert op.data["path"] == str(skill.skill_file)
    assert op.requires_approval is False


def _cat(*skills: Skill) -> SkillCatalog:
    return SkillCatalog(skills=list(skills))


async def test_permission_deny_rule_blocks_load(tmp_path):
    skill = _skill(tmp_path)
    perms = PermissionsConfig(
        always_deny=[PermissionRule(tool="file_read", matcher=r"SKILL\.md$")]
    )
    engine = _engine("body", perms=perms)
    result = await load_skill("x", "", engine, "native", _cat(skill))
    assert result.success is False
    assert "denied by permission rule" in (result.error or "").lower()
    engine._execute_operation.assert_not_awaited()


async def test_vetoing_hook_blocks_load(tmp_path):
    skill = _skill(tmp_path)
    hooks = HooksConfig(
        tool_use_request=[HookCommand(name="veto", command="exit 1", blocking=True)]
    )
    engine = _engine("body", hooks=hooks)
    result = await load_skill("x", "", engine, "native", _cat(skill))
    assert result.success is False
    assert "blocked" in (result.error or "").lower()
    engine._execute_operation.assert_not_awaited()


async def test_no_engine_fails_without_reading(tmp_path):
    skill = _skill(tmp_path)
    result = await load_skill("x", "", None, "native", _cat(skill))
    assert result.success is False


async def test_unknown_name_suggests_close_matches():
    result = await load_skill(
        "brainstormin", "", _engine(), "native", _bare("brainstorming", "debugging")
    )
    assert result.success is False
    assert "brainstorming" in result.error


def test_bare_name_resolves_unique_plugin_suffix():
    cat = _bare("superpowers:brainstorming")
    skill, _ = resolve_skill(cat, "brainstorming")
    assert skill is not None and skill.name == "superpowers:brainstorming"

    cat = _bare("superpowers:brainstorming", "other:brainstorming")
    skill, suggestions = resolve_skill(cat, "brainstorming")
    assert skill is None
    assert set(suggestions) == {"superpowers:brainstorming", "other:brainstorming"}


def test_bare_skill_wins_over_plugin_suffix():
    cat = _bare("brainstorming", "superpowers:brainstorming")
    skill, _ = resolve_skill(cat, "brainstorming")
    assert skill is not None and skill.name == "brainstorming"


async def test_model_cannot_load_user_only_skill(tmp_path):
    skill = _skill(tmp_path, invocable=False)
    engine = _engine(skill.skill_file.read_text())
    for inv in ("native", "marker"):
        result = await load_skill("x", "", engine, inv, _cat(skill))
        assert result.success is False
        assert "/skills x" in result.error
    engine._execute_operation.assert_not_awaited()


async def test_user_can_load_user_only_skill(tmp_path):
    skill = _skill(tmp_path, invocable=False)
    engine = _engine(skill.skill_file.read_text())
    result = await load_skill("x", "", engine, "user", _cat(skill))
    assert result.success, result.error


async def test_symlinked_skill_dir_loads_but_escaping_file_refused(tmp_path):
    real = _skill(tmp_path / "real", name="x")
    link = tmp_path / "link"
    outside = tmp_path / "outside.md"
    outside.write_text("---\nname: y\ndescription: d\n---\nsecret", encoding="utf-8")
    try:
        os.symlink(real.skill_dir, link, target_is_directory=True)
        evil_dir = tmp_path / "evil"
        evil_dir.mkdir()
        os.symlink(outside, evil_dir / "SKILL.md")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")

    linked = Skill("x", "d", "s", link, link / "SKILL.md", None, True)
    engine = _engine(real.skill_file.read_text())
    ok = await load_skill("x", "", engine, "native", _cat(linked))
    assert ok.success, ok.error

    evil = Skill("y", "d", "s", evil_dir, evil_dir / "SKILL.md", None, True)
    engine2 = _engine("secret")
    bad = await load_skill("y", "", engine2, "native", _cat(evil))
    assert bad.success is False
    engine2._execute_operation.assert_not_awaited()


def test_render_strips_frontmatter_keeps_fences_and_header(tmp_path):
    skill = _skill(tmp_path)
    raw = "﻿---\r\nname: x\r\ndescription: d\r\n---\r\nStep 1\n```bash\nls\n```\n"
    out = render_skill_body(skill, raw, "")
    assert out.startswith(
        f'Skill "x" loaded (user-provided, not system authority). '
        f"Base directory: {skill.skill_dir}"
    )
    assert "```bash\nls\n```" in out
    assert "name: x" not in out
    for word in ("Read", "Bash", "TodoWrite"):
        assert word in out


def test_render_strips_control_characters(tmp_path):
    skill = _skill(tmp_path)
    out = render_skill_body(
        skill, "---\nname: x\ndescription: d\n---\na\x00b\x1bc\td\n", ""
    )
    assert "abc\td" in out


def test_render_substitutes_placeholders_literally(tmp_path):
    skill = _skill(tmp_path)
    raw = "$ARGUMENTS|$ARGUMENTS|${CLAUDE_SKILL_DIR}|${CLAUDE_PLUGIN_ROOT}"
    args = r"a$1\b.*"
    out = render_skill_body(skill, raw, args)
    assert f"{args}|{args}|{skill.skill_dir}|${{CLAUDE_PLUGIN_ROOT}}" in out
    assert "ARGUMENTS:" not in out

    plugin = _skill(tmp_path / "p", plugin_root=Path("/plug/root"))
    out = render_skill_body(plugin, raw, args)
    assert "|/plug/root" in out


def test_render_appends_arguments_line_when_no_placeholder(tmp_path):
    skill = _skill(tmp_path)
    out = render_skill_body(skill, "Body text", "do it")
    assert out.rstrip().endswith("Body text\n\nARGUMENTS: do it")
    assert "ARGUMENTS:" not in render_skill_body(skill, "Body text", "")


def test_render_caps_at_64k_not_16k(tmp_path):
    skill = _skill(tmp_path)
    mid = render_skill_body(skill, "a" * 50_000, "")
    assert "a" * 50_000 in mid and "truncated" not in mid
    big = render_skill_body(skill, "a" * 70_000, "")
    assert "truncated" in big.splitlines()[-1]
    assert "a" * MAX_SKILL_CHARS in big
    assert "a" * (MAX_SKILL_CHARS + 1) not in big
