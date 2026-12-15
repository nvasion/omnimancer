"""Skill discovery: find SKILL.md folders and parse their frontmatter.

Pure filesystem plus frontmatter. Nothing here executes or loads a skill body;
loading goes through the operation gate elsewhere. ``allowed-tools`` / ``tools``
frontmatter keys are deliberately ignored: a skill never pre-approves anything.
"""

import codecs
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Set, Union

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

    raw_name = front.get("name")
    name = skill_file.parent.name if raw_name is None else str(raw_name).strip()
    if not NAME_RE.match(name):
        return SkillProblem(location, f"invalid skill name {name!r}")

    description = front.get("description")
    if description is None or not str(description).strip():
        return SkillProblem(location, "missing description")
    description = " ".join(str(description).split())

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

    ``path_readable`` is accepted for the read-check filter added later and is
    not applied yet. Never raises.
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
            for item in _scan_root(root, source):
                _add(catalog, item)
    except Exception as e:  # discovery must never break the caller
        logger.debug("skill discovery failed: %s", e)
        catalog.problems.append(SkillProblem("<discovery>", str(e)))
    return catalog


def _add(catalog: SkillCatalog, item: Union[Skill, SkillProblem]) -> None:
    if isinstance(item, SkillProblem):
        logger.debug("skill problem at %s: %s", item.location, item.reason)
        catalog.problems.append(item)
    elif any(s.name == item.name for s in catalog.skills):
        catalog.shadowed.append(item)
    else:
        catalog.skills.append(item)
