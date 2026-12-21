"""Skills from enabled Claude Code plugins."""

import json
from pathlib import Path

import pytest

from omnimancer.core.skills import discover_skills


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("OMNIMANCER_SKILLS", raising=False)
    monkeypatch.delenv("OMNIMANCER_SKILLS_CLAUDE", raising=False)


def _skill(root: Path, rel: str, name: str) -> None:
    d = root / rel
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: desc {name}\n---\nBODY",
        encoding="utf-8",
    )


def _fx(tmp_path: Path):
    home = tmp_path / "home"
    repo = tmp_path / "repo"
    cwd = repo / "sub"
    cwd.mkdir(parents=True)
    (home / ".claude" / "plugins").mkdir(parents=True)
    (repo / ".git").mkdir()
    return home, repo, cwd


def _settings(path: Path, enabled: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"enabledPlugins": enabled}), encoding="utf-8")


def _installed(home: Path, plugins: dict) -> None:
    (home / ".claude" / "plugins" / "installed_plugins.json").write_text(
        json.dumps({"version": 2, "plugins": plugins}), encoding="utf-8"
    )


def _entry(install: Path, scope="user", project=None) -> dict:
    e = {"scope": scope, "installPath": str(install), "version": "1"}
    if project is not None:
        e["projectPath"] = str(project)
    return e


def test_enabled_user_plugin_skills_listed_with_prefix(tmp_path):
    home, repo, cwd = _fx(tmp_path)
    install = tmp_path / "pcache" / "superpowers" / "7.0.2"
    _skill(install, "skills/brainstorming", "brainstorming")
    _settings(home / ".claude" / "settings.json", {"superpowers@mkt": True})
    _installed(home, {"superpowers@mkt": [_entry(install)]})
    cat = discover_skills(cwd=cwd, home=home)
    assert [s.name for s in cat.skills] == ["superpowers:brainstorming"]
    assert cat.skills[0].plugin_root == install
    assert cat.skills[0].source == "plugin:superpowers@mkt"


def test_disabled_or_uninstalled_plugins_ignored(tmp_path):
    home, repo, cwd = _fx(tmp_path)
    install = tmp_path / "pcache" / "off" / "1"
    _skill(install, "skills/x", "x")
    _settings(
        home / ".claude" / "settings.json",
        {"missing@mkt": True, "off@mkt": False},
    )
    _installed(home, {"off@mkt": [_entry(install)]})
    cat = discover_skills(cwd=cwd, home=home)
    assert cat.skills == []


def test_stale_cache_versions_never_scanned(tmp_path):
    home, repo, cwd = _fx(tmp_path)
    old = tmp_path / "pcache" / "superpowers" / "7.0.1"
    new = tmp_path / "pcache" / "superpowers" / "7.0.2"
    _skill(old, "skills/old", "old")
    _skill(new, "skills/new", "new")
    _settings(home / ".claude" / "settings.json", {"superpowers@mkt": True})
    _installed(home, {"superpowers@mkt": [_entry(new)]})
    names = [s.name for s in discover_skills(cwd=cwd, home=home).skills]
    assert names == ["superpowers:new"]


def test_project_settings_disable_user_enabled_plugin(tmp_path):
    home, repo, cwd = _fx(tmp_path)
    install = tmp_path / "pcache" / "superpowers" / "1"
    _skill(install, "skills/a", "a")
    _settings(home / ".claude" / "settings.json", {"superpowers@mkt": True})
    _settings(repo / ".claude" / "settings.json", {"superpowers@mkt": False})
    _installed(home, {"superpowers@mkt": [_entry(install)]})
    assert discover_skills(cwd=cwd, home=home).skills == []


def test_project_local_settings_enable_plugin(tmp_path):
    home, repo, cwd = _fx(tmp_path)
    install = tmp_path / "pcache" / "p" / "1"
    _skill(install, "skills/a", "a")
    _installed(home, {"p@mkt": [_entry(install)]})
    _settings(repo / ".claude" / "settings.local.json", {"p@mkt": True})
    cat = discover_skills(cwd=cwd, home=home)
    assert [s.name for s in cat.skills] == ["p:a"]


def test_local_settings_false_beats_settings_true(tmp_path):
    home, repo, cwd = _fx(tmp_path)
    install = tmp_path / "pcache" / "p" / "1"
    _skill(install, "skills/a", "a")
    _installed(home, {"p@mkt": [_entry(install)]})
    _settings(repo / ".claude" / "settings.json", {"p@mkt": True})
    _settings(repo / ".claude" / "settings.local.json", {"p@mkt": False})
    assert discover_skills(cwd=cwd, home=home).skills == []


def test_project_scope_install_preferred_for_matching_project(tmp_path):
    home, repo, cwd = _fx(tmp_path)
    a = tmp_path / "pcache" / "p" / "A"
    b = tmp_path / "pcache" / "p" / "B"
    _skill(a, "skills/from-a", "from-a")
    _skill(b, "skills/from-b", "from-b")
    _settings(home / ".claude" / "settings.json", {"p@mkt": True})
    _installed(
        home,
        {"p@mkt": [_entry(a), _entry(b, "project", repo)]},
    )
    names = [s.name for s in discover_skills(cwd=cwd, home=home).skills]
    assert names == ["p:from-b"]

    _installed(
        home,
        {"p@mkt": [_entry(a), _entry(b, "project", tmp_path / "other")]},
    )
    names = [s.name for s in discover_skills(cwd=cwd, home=home).skills]
    assert names == ["p:from-a"]


def test_malformed_plugin_json_is_a_problem(tmp_path):
    home, repo, cwd = _fx(tmp_path)
    _settings(home / ".claude" / "settings.json", {"p@mkt": True})
    (home / ".claude" / "plugins" / "installed_plugins.json").write_text("{not json")
    cat = discover_skills(cwd=cwd, home=home)
    assert cat.skills == []
    assert len(cat.problems) == 1
    assert "installed_plugins.json" in cat.problems[0].location


def test_claude_toggle_disables_plugins(tmp_path, monkeypatch):
    home, repo, cwd = _fx(tmp_path)
    install = tmp_path / "pcache" / "p" / "1"
    _skill(install, "skills/a", "a")
    _settings(home / ".claude" / "settings.json", {"p@mkt": True})
    _installed(home, {"p@mkt": [_entry(install)]})
    monkeypatch.setenv("OMNIMANCER_SKILLS_CLAUDE", "0")
    assert discover_skills(cwd=cwd, home=home).skills == []


def test_plugins_sorted_by_key_skills_by_name_and_after_folders(tmp_path):
    home, repo, cwd = _fx(tmp_path)
    zi = tmp_path / "pcache" / "z" / "1"
    ai = tmp_path / "pcache" / "a" / "1"
    _skill(zi, "skills/one", "one")
    _skill(ai, "skills/two", "two")
    _skill(ai, "skills/one", "one")
    _skill(home, ".claude/skills/folder", "folder")
    _settings(home / ".claude" / "settings.json", {"z@m": True, "a@m": True})
    _installed(home, {"z@m": [_entry(zi)], "a@m": [_entry(ai)]})
    names = [s.name for s in discover_skills(cwd=cwd, home=home).skills]
    assert names == ["folder", "a:one", "a:two", "z:one"]


def test_missing_skills_dir_and_bad_install_path_never_raise(tmp_path):
    home, repo, cwd = _fx(tmp_path)
    _settings(home / ".claude" / "settings.json", {"p@m": True, "q@m": True})
    _installed(
        home,
        {"p@m": [{"scope": "user"}], "q@m": [_entry(tmp_path / "nope")]},
    )
    cat = discover_skills(cwd=cwd, home=home)
    assert cat.skills == []
