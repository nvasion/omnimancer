"""Guard tests: skill files outside the project read through the gate."""

from pathlib import Path

from omnimancer.core.agent.types import Operation, OperationType
from omnimancer.core.agent_engine import AgentEngine
from omnimancer.core.config_manager import ConfigManager


def _engine_and_skill(tmp_path: Path, skill_dir: str):
    config_manager = ConfigManager(str(tmp_path / "config.json"))
    config_manager.get_config()
    project = tmp_path / "project"
    project.mkdir()
    engine = AgentEngine(config_manager, base_path=project)
    skill_file = tmp_path / "home" / ".claude" / "skills" / skill_dir / "SKILL.md"
    skill_file.parent.mkdir(parents=True)
    skill_file.write_text(
        "---\nname: demo\ndescription: d\n---\nBODY", encoding="utf-8"
    )
    return engine, skill_file


def _read_op(path: Path) -> Operation:
    return Operation(
        type=OperationType.FILE_READ,
        description="Skill demo",
        data={"path": str(path)},
        requires_approval=False,
    )


async def test_skill_file_outside_project_reads_through_gate(tmp_path):
    engine, skill_file = _engine_and_skill(tmp_path, "demo")
    result = await engine.execute_with_approval(_read_op(skill_file))
    assert result.success is True
    assert "BODY" in result.data


async def test_sensitive_named_skill_path_is_refused(tmp_path):
    engine, skill_file = _engine_and_skill(tmp_path, "api-key-setup")
    result = await engine.execute_with_approval(_read_op(skill_file))
    assert result.success is False
