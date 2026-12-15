"""Skill discovery: find SKILL.md folders and parse their frontmatter.

Pure filesystem plus frontmatter. Nothing here executes or loads a skill body;
loading goes through the operation gate elsewhere. ``allowed-tools`` / ``tools``
frontmatter keys are deliberately ignored: a skill never pre-approves anything.
"""

import codecs
import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Union

import yaml

logger = logging.getLogger(__name__)

SKILL_FILE = "SKILL.md"
MAX_FRONTMATTER_BYTES = 16 * 1024
MAX_SEARCH_DEPTH = 3
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    source: str
    skill_dir: Path
    skill_file: Path
    plugin_root: Optional[Path]
    model_invocable: bool


@dataclass(frozen=True)
class SkillProblem:
    location: str
    reason: str
    # The skill name, when known (a parsed skill hidden by the read gate).
    name: Optional[str] = None


@dataclass
class SkillCatalog:
    skills: List[Skill] = field(default_factory=list)
    shadowed: List[Skill] = field(default_factory=list)
    problems: List[SkillProblem] = field(default_factory=list)

    def model_invocable(self) -> List[Skill]:
        return [s for s in self.skills if s.model_invocable]


def skills_enabled() -> bool:
    return os.environ.get("OMNIMANCER_SKILLS") != "0"


def claude_sources_enabled() -> bool:
    return os.environ.get("OMNIMANCER_SKILLS_CLAUDE") != "0"


def strip_control_chars(text: str) -> str:
    """Drop C0 controls (except newline and tab), DEL, and C1 controls."""
    return "".join(
        ch for ch in text if ch in "\n\t" or not (ord(ch) < 32 or 127 <= ord(ch) <= 159)
    )


def _read_head(path: Path) -> str:
    """Read at most the first 16 KB as strict UTF-8 (BOM tolerated)."""
    with open(path, "rb") as fh:
        data = fh.read(MAX_FRONTMATTER_BYTES + 1)
    truncated = len(data) > MAX_FRONTMATTER_BYTES
    data = data[:MAX_FRONTMATTER_BYTES]
    # A cut inside a multibyte character is not a decode error when truncated.
    decoder = codecs.getincrementaldecoder("utf-8-sig")(errors="strict")
    text = decoder.decode(data, final=not truncated)
    return text.replace("\r\n", "\n")


def _parse_skill_file(
    skill_file: Path,
    source: str,
    name_prefix: str = "",
    plugin_root: Optional[Path] = None,
) -> Union[Skill, SkillProblem]:
    """Parse one SKILL.md into a Skill, or a SkillProblem. Never raises."""
    location = str(skill_file)
    try:
        text = _read_head(skill_file)
    except UnicodeDecodeError as e:
        return SkillProblem(location, f"not valid UTF-8: {e.reason}")
    except OSError as e:
        return SkillProblem(location, f"unreadable: {e}")

    lines = text.split("\n")
    if not lines or lines[0].strip() != "---":
        return SkillProblem(location, "missing YAML frontmatter")
    end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
    if end is None:
        return SkillProblem(location, "unterminated YAML frontmatter")
    try:
        front = yaml.safe_load("\n".join(lines[1:end]))
    except yaml.YAMLError as e:
        return SkillProblem(location, f"malformed YAML frontmatter: {e}")
    if not isinstance(front, dict):
        return SkillProblem(location, "frontmatter is not a mapping")

    # Type-check before touching values: str() of a YAML alias bomb (nested
    # lists of shared anchors) expands exponentially. Never stringify or
    # iterate any other frontmatter value.
    raw_name = front.get("name")
    description = front.get("description")
    if (raw_name is not None and not isinstance(raw_name, str)) or (
        description is not None and not isinstance(description, str)
    ):
        return SkillProblem(location, "name and description must be strings")

    name = skill_file.parent.name if raw_name is None else raw_name.strip()
    if not NAME_RE.match(name):
        return SkillProblem(location, f"invalid skill name {name!r}")

    description = " ".join(strip_control_chars(description or "").split())
    if not description:
        return SkillProblem(location, "missing description")

    disabled = front.get("disable-model-invocation") is True
    return Skill(
        name=f"{name_prefix}{name}",
        description=description,
        source=source,
        skill_dir=skill_file.parent,
        skill_file=skill_file,
        plugin_root=plugin_root,
        model_invocable=not disabled,
    )


def _scan_root(
    root: Path, source: str, plugin_root: Optional[Path] = None
) -> List[Union[Skill, SkillProblem]]:
    """Find SKILL.md files under root: depth <= 3, no hidden dirs, no descent
    into a directory that holds a SKILL.md."""
    results: List[Union[Skill, SkillProblem]] = []
    if not root.is_dir():
        return results
    base_depth = len(root.parts)
    try:
        for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
            depth = len(Path(dirpath).parts) - base_depth
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            if depth >= 1 and SKILL_FILE in filenames:
                dirnames[:] = []
                results.append(
                    _parse_skill_file(
                        Path(dirpath) / SKILL_FILE, source, "", plugin_root
                    )
                )
                continue
            if depth >= MAX_SEARCH_DEPTH:
                dirnames[:] = []
    except OSError as e:
        results.append(SkillProblem(str(root), f"cannot scan: {e}"))
    return results


def _project_root_dirs(cwd: Path, rel: str) -> Optional[Path]:
    """Nearest ``<dir>/<rel>`` walking up from cwd, stopping at the git root."""
    current = cwd
    while True:
        candidate = current / rel
        try:
            if candidate.is_dir():
                return candidate
            if (current / ".git").exists():
                return None
        except OSError:
            return None
        if current.parent == current:
            return None
        current = current.parent


def discover_skills(
    cwd: Optional[Path] = None,
    home: Optional[Path] = None,
    path_readable: Optional[Callable[[Path], bool]] = None,
) -> SkillCatalog:
    """Discover skills from the Omnimancer and Claude Code folders.

    When ``path_readable`` is given, a skill whose SKILL.md it refuses becomes
    a problem instead of a skill. The filter runs before the shadow step, so a
    hidden skill never shadows a readable one of the same name. Never raises.
    """
    catalog = SkillCatalog()
    if not skills_enabled():
        return catalog
    try:
        cwd = Path.cwd() if cwd is None else cwd
        home = Path.home() if home is None else home

        roots: List[tuple] = []
        proj_omn = _project_root_dirs(cwd, ".omnimancer/skills")
        if proj_omn:
            roots.append((proj_omn, "project:.omnimancer"))
        roots.append((home / ".omnimancer" / "skills", "user:.omnimancer"))
        if claude_sources_enabled():
            proj_claude = _project_root_dirs(cwd, ".claude/skills")
            if proj_claude:
                roots.append((proj_claude, "project:.claude"))
            roots.append((home / ".claude" / "skills", "user:.claude"))

        seen_roots: Set[Path] = set()
        for root, source in roots:
            try:
                key = root.resolve()
            except OSError:
                key = root
            if key in seen_roots:
                continue
            seen_roots.add(key)
            # Within one source, order by name (walk order is incidental).
            found = _scan_root(root, source)
            found.sort(key=lambda r: r.name if isinstance(r, Skill) else "")
            for item in found:
                _add(catalog, item, path_readable)
        if claude_sources_enabled():
            _discover_plugin_skills(catalog, cwd, home, path_readable)
    except Exception as e:  # discovery must never break the caller
        logger.debug("skill discovery failed: %s", e)
        catalog.problems.append(SkillProblem("<discovery>", str(e)))
    return catalog


BLOCKED_REASON = "path matches a protected name pattern; rename or move the skill"


def readable_check_for(agent_engine: Any) -> Callable[[Path], bool]:
    """Build a read-gate predicate from the engine's live PermissionController.

    Falls back to a fresh controller when the engine (or any attribute on the
    path to its controller) is missing or raises. Gains no skill exception.
    """
    controller = None
    try:
        controller = agent_engine.file_system.security.permissions
    except Exception:
        pass
    if controller is None:
        from .security.permission_controller import PermissionController

        controller = PermissionController()
    return lambda p: bool(controller.validate_path_access(str(p), "read"))


def _add(
    catalog: SkillCatalog,
    item: Union[Skill, SkillProblem],
    path_readable: Optional[Callable[[Path], bool]] = None,
) -> None:
    if isinstance(item, Skill) and path_readable is not None:
        try:
            readable = path_readable(item.skill_file)
        except Exception as e:
            logger.debug("skill read check failed for %s: %s", item.skill_file, e)
            readable = False
        if not readable:
            item = SkillProblem(str(item.skill_file), BLOCKED_REASON, item.name)
    if isinstance(item, SkillProblem):
        logger.debug("skill problem at %s: %s", item.location, item.reason)
        catalog.problems.append(item)
    elif any(s.name == item.name for s in catalog.skills):
        catalog.shadowed.append(item)
    else:
        catalog.skills.append(item)


def _project_root(cwd: Path) -> Path:
    """Git root found by walking up from cwd; cwd itself when there is none."""
    current = cwd
    while True:
        try:
            if (current / ".git").exists():
                return current
        except OSError:
            return cwd
        if current.parent == current:
            return cwd
        current = current.parent


def _read_json(path: Path, catalog: SkillCatalog) -> Optional[Dict[str, Any]]:
    """Parse a JSON object file. Absent file is None; other failures are problems."""
    try:
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as e:
        catalog.problems.append(SkillProblem(str(path), f"cannot read JSON: {e}"))
        return None
    if not isinstance(data, dict):
        catalog.problems.append(SkillProblem(str(path), "JSON is not an object"))
        return None
    return data


def _same_path(a: str, b: Path) -> bool:
    try:
        return Path(a).resolve() == b.resolve()
    except (OSError, ValueError):
        return False


def _pick_install_path(entries: Any, project_root: Path) -> Optional[Path]:
    """Prefer an install scoped to this project, else an unscoped (user) one."""
    if not isinstance(entries, list):
        return None
    fallback: Optional[Path] = None
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        install = entry.get("installPath")
        if not isinstance(install, str) or not install:
            continue
        project = entry.get("projectPath")
        if project is None:
            if fallback is None:
                fallback = Path(install)
        elif isinstance(project, str) and _same_path(project, project_root):
            return Path(install)
    return fallback


def _discover_plugin_skills(
    catalog: SkillCatalog,
    cwd: Path,
    home: Path,
    path_readable: Optional[Callable[[Path], bool]] = None,
) -> None:
    """Add skills from enabled, installed Claude Code plugins.

    Only ``<installPath>/skills/*/SKILL.md`` is scanned; the plugin cache is
    never globbed. ``enabledPlugins`` merges user settings, then project
    ``settings.json``, then project ``settings.local.json`` (later wins).
    """
    root = _project_root(cwd)
    enabled: Dict[str, Any] = {}
    for path in (
        home / ".claude" / "settings.json",
        root / ".claude" / "settings.json",
        root / ".claude" / "settings.local.json",
    ):
        settings = _read_json(path, catalog)
        plugins = settings.get("enabledPlugins") if settings else None
        if isinstance(plugins, dict):
            enabled.update(plugins)
    keys = sorted(k for k, v in enabled.items() if v is True)
    if not keys:
        return

    installed = _read_json(
        home / ".claude" / "plugins" / "installed_plugins.json", catalog
    )
    table = installed.get("plugins") if installed else None
    if not isinstance(table, dict):
        return

    for key in keys:
        install = _pick_install_path(table.get(key), root)
        if install is None:
            continue
        prefix = key.split("@", 1)[0] + ":"
        found = []
        skills_dir = install / "skills"
        try:
            children = (
                sorted(p for p in skills_dir.iterdir() if not p.name.startswith("."))
                if skills_dir.is_dir()
                else []
            )
        except OSError as e:
            catalog.problems.append(SkillProblem(str(skills_dir), f"cannot scan: {e}"))
            continue
        for child in children:
            skill_file = child / SKILL_FILE
            try:
                if not skill_file.is_file():
                    continue
            except OSError:
                continue
            found.append(
                _parse_skill_file(skill_file, f"plugin:{key}", prefix, install)
            )
        found.sort(key=lambda r: r.name if isinstance(r, Skill) else "")
        for item in found:
            _add(catalog, item, path_readable)
