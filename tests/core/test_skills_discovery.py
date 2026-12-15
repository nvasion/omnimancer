"""Discovery of SKILL.md skills from Omnimancer and Claude Code folders."""

from pathlib import Path

import pytest

from omnimancer.core.skills import Skill, discover_skills


def _skill(root: Path, rel: str, front: str, body: str = "BODY") -> Path:
    d = root / rel
    d.mkdir(parents=True, exist_ok=True)
    f = d / "SKILL.md"
    f.write_text("---\n" + front + "\n---\n" + body, encoding="utf-8")
    return f


def _fx(tmp_path: Path):
    home = tmp_path / "home"
    repo = tmp_path / "repo"
    cwd = repo / "sub"
    cwd.mkdir(parents=True)
    home.mkdir()
    (repo / ".git").mkdir()
    return home, repo, cwd


def _front(name: str) -> str:
    return f"name: {name}\ndescription: desc {name}"


def test_discovers_all_four_folder_sources_in_precedence_order(tmp_path):
    home, repo, cwd = _fx(tmp_path)
    _skill(repo, ".omnimancer/skills/a", _front("a"))
    _skill(home, ".omnimancer/skills/b", _front("b"))
    _skill(repo, ".claude/skills/c", _front("c"))
    _skill(home, ".claude/skills/d", _front("d"))
    cat = discover_skills(cwd=cwd, home=home)
    assert [s.name for s in cat.skills] == ["a", "b", "c", "d"]
    assert [s.source for s in cat.skills] == [
        "project:.omnimancer",
        "user:.omnimancer",
        "project:.claude",
        "user:.claude",
    ]
    assert isinstance(cat.skills[0], Skill)
    assert cat.skills[0].plugin_root is None


def test_project_walk_stops_at_git_root(tmp_path):
    home, repo, cwd = _fx(tmp_path)
    _skill(tmp_path, ".omnimancer/skills/outside", _front("outside"))
    cat = discover_skills(cwd=cwd, home=home)
    assert cat.skills == []


def test_name_collision_first_wins_and_loser_is_shadowed(tmp_path):
    home, repo, cwd = _fx(tmp_path)
    _skill(home, ".omnimancer/skills/x", _front("x"))
    _skill(home, ".claude/skills/x", _front("x"))
    cat = discover_skills(cwd=cwd, home=home)
    assert [s.name for s in cat.skills] == ["x"]
    assert cat.skills[0].source == "user:.omnimancer"
    assert [s.source for s in cat.shadowed] == ["user:.claude"]


def test_nested_synced_layout_found(tmp_path):
    home, repo, cwd = _fx(tmp_path)
    _skill(home, ".claude/skills/synced/bucket-1/xlsx", _front("xlsx"))
    cat = discover_skills(cwd=cwd, home=home)
    assert [s.name for s in cat.skills] == ["xlsx"]


def test_hidden_dirs_skipped_and_depth_limited(tmp_path):
    home, repo, cwd = _fx(tmp_path)
    _skill(home, ".claude/skills/.bucket-1/h", _front("h"))
    _skill(home, ".claude/skills/a/b/c/d", _front("deep"))
    cat = discover_skills(cwd=cwd, home=home)
    assert cat.skills == []


def test_does_not_descend_into_a_skill_dir(tmp_path):
    home, repo, cwd = _fx(tmp_path)
    _skill(home, ".claude/skills/outer", _front("outer"))
    _skill(home, ".claude/skills/outer/inner", _front("inner"))
    cat = discover_skills(cwd=cwd, home=home)
    assert [s.name for s in cat.skills] == ["outer"]


def test_name_defaults_to_directory_name(tmp_path):
    home, repo, cwd = _fx(tmp_path)
    _skill(home, ".claude/skills/my-skill", "description: no name here")
    cat = discover_skills(cwd=cwd, home=home)
    assert [s.name for s in cat.skills] == ["my-skill"]


def test_missing_description_is_a_problem(tmp_path):
    home, repo, cwd = _fx(tmp_path)
    f = _skill(home, ".claude/skills/nodesc", "name: nodesc")
    cat = discover_skills(cwd=cwd, home=home)
    assert cat.skills == []
    assert len(cat.problems) == 1
    assert str(f) in cat.problems[0].location


def test_invalid_name_is_a_problem(tmp_path):
    home, repo, cwd = _fx(tmp_path)
    f = _skill(home, ".claude/skills/bad", "name: Bad Name\ndescription: d")
    cat = discover_skills(cwd=cwd, home=home)
    assert cat.skills == []
    assert len(cat.problems) == 1
    assert str(f) in cat.problems[0].location


def test_no_frontmatter_is_a_problem(tmp_path):
    home, repo, cwd = _fx(tmp_path)
    d = home / ".claude/skills/plain"
    d.mkdir(parents=True)
    f = d / "SKILL.md"
    f.write_text("just text\n", encoding="utf-8")
    cat = discover_skills(cwd=cwd, home=home)
    assert cat.skills == []
    assert len(cat.problems) == 1
    assert str(f) in cat.problems[0].location


def test_malformed_yaml_is_a_problem(tmp_path):
    home, repo, cwd = _fx(tmp_path)
    f = _skill(home, ".claude/skills/m", "name: m\ndescription: [unclosed")
    cat = discover_skills(cwd=cwd, home=home)
    assert cat.skills == []
    assert len(cat.problems) == 1
    assert str(f) in cat.problems[0].location


def test_disable_model_invocation(tmp_path):
    home, repo, cwd = _fx(tmp_path)
    _skill(
        home,
        ".claude/skills/manual",
        "name: manual\ndescription: d\ndisable-model-invocation: true",
    )
    _skill(home, ".claude/skills/auto", _front("auto"))
    cat = discover_skills(cwd=cwd, home=home)
    by = {s.name: s for s in cat.skills}
    assert by["manual"].model_invocable is False
    assert by["auto"].model_invocable is True
    assert [s.name for s in cat.model_invocable()] == ["auto"]


def test_allowed_tools_is_ignored(tmp_path):
    home, repo, cwd = _fx(tmp_path)
    _skill(
        home,
        ".claude/skills/t",
        "name: t\ndescription: d\nallowed-tools: Bash",
    )
    cat = discover_skills(cwd=cwd, home=home)
    assert [s.name for s in cat.skills] == ["t"]
    assert not hasattr(cat.skills[0], "allowed_tools")


def test_crlf_and_bom_parse(tmp_path):
    home, repo, cwd = _fx(tmp_path)
    d = home / ".claude/skills/w"
    d.mkdir(parents=True)
    (d / "SKILL.md").write_bytes(
        b"\xef\xbb\xbf---\r\nname: w\r\ndescription: win\r\n---\r\nBODY"
    )
    cat = discover_skills(cwd=cwd, home=home)
    assert [(s.name, s.description) for s in cat.skills] == [("w", "win")]


def test_invalid_utf8_and_huge_file_do_not_crash(tmp_path):
    home, repo, cwd = _fx(tmp_path)
    bad = home / ".claude/skills/bad"
    bad.mkdir(parents=True)
    (bad / "SKILL.md").write_bytes(b"---\nname: bad\n\xff\xfe\n")
    huge = home / ".claude/skills/huge"
    huge.mkdir(parents=True)
    (huge / "SKILL.md").write_bytes(
        b"---\nname: huge\ndescription: big\n---\n" + b"x" * (5 * 1024 * 1024)
    )
    cat = discover_skills(cwd=cwd, home=home)
    assert [s.name for s in cat.skills] == ["huge"]
    assert len(cat.problems) == 1
    assert "bad" in cat.problems[0].location


def test_skills_env_toggle_disables_everything(tmp_path, monkeypatch):
    home, repo, cwd = _fx(tmp_path)
    _skill(home, ".omnimancer/skills/a", _front("a"))
    monkeypatch.setenv("OMNIMANCER_SKILLS", "0")
    cat = discover_skills(cwd=cwd, home=home)
    assert cat.skills == [] and cat.problems == [] and cat.shadowed == []


def test_claude_env_toggle_keeps_omnimancer_sources(tmp_path, monkeypatch):
    home, repo, cwd = _fx(tmp_path)
    _skill(repo, ".omnimancer/skills/a", _front("a"))
    _skill(home, ".omnimancer/skills/b", _front("b"))
    _skill(repo, ".claude/skills/c", _front("c"))
    _skill(home, ".claude/skills/d", _front("d"))
    monkeypatch.setenv("OMNIMANCER_SKILLS_CLAUDE", "0")
    cat = discover_skills(cwd=cwd, home=home)
    assert [s.source for s in cat.skills] == [
        "project:.omnimancer",
        "user:.omnimancer",
    ]


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("OMNIMANCER_SKILLS", raising=False)
    monkeypatch.delenv("OMNIMANCER_SKILLS_CLAUDE", raising=False)
