"""Skill loading: resolve a name and read its SKILL.md through the operation gate.

The model supplies a name, never a path. The read is a FILE_READ Operation sent
through ``AgentEngine.execute_with_approval``, so permission rules, the
``tool_use_request`` hook, the audit log and the fleet feed all see it. Nothing
here opens the file directly.
"""

import difflib
from dataclasses import dataclass
from pathlib import PurePath
from typing import Any, List, Optional, Tuple

from .agent.types import Operation, OperationType
from .skills import (
    SKILL_FILE,
    Skill,
    SkillCatalog,
    SkillProblem,
    discover_skills,
    readable_check_for,
    strip_control_chars,
)

MAX_SKILL_CHARS = 64_000
TRUNCATION_MARKER = "\n[... skill truncated at 64,000 characters ...]"

_FOREIGN_TOOLS_NOTE = (
    "Supporting files are relative to that base directory: read them with "
    "`Read` and run scripts with `Bash` (which needs approval as usual). The "
    "skill may mention tools you do not have (for example `TodoWrite`, "
    "`Agent`, `AskUserQuestion`); use the closest available tool or do the "
    "step in plain text."
)


@dataclass
class SkillLoadResult:
    success: bool
    content: str = ""
    error: Optional[str] = None
    skill: Optional[Skill] = None


def resolve_skill(
    catalog: SkillCatalog, name: str
) -> Tuple[Optional[Skill], List[str]]:
    """Find a skill by name.

    Exact match first; else the unique ``<plugin>:<name>`` suffix match when no
    bare skill has that name; else ``(None, up to 3 close matches)``.
    """
    name = name.strip()
    by_name = {s.name: s for s in catalog.skills}
    if name in by_name:
        return by_name[name], []
    suffix = [s for s in catalog.skills if s.name.endswith(":" + name)]
    if len(suffix) == 1:
        return suffix[0], []
    if len(suffix) > 1:
        return None, sorted(s.name for s in suffix)[:3]
    return None, difflib.get_close_matches(name, list(by_name), n=3, cutoff=0.6)


def _strip_frontmatter(raw: str) -> str:
    text = raw.lstrip("﻿").replace("\r\n", "\n")
    lines = text.split("\n")
    if not lines or lines[0].strip() != "---":
        return text
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            return "\n".join(lines[i + 1 :]).lstrip("\n")
    return text


def render_skill_body(skill: Skill, raw: str, args: str) -> str:
    """Render a loaded skill for the model. Pure; placeholders use str.replace."""
    body = strip_control_chars(_strip_frontmatter(raw)).strip("\n")
    args = strip_control_chars(args or "").strip()
    has_placeholder = "$ARGUMENTS" in body

    body = body.replace("$ARGUMENTS", args)
    body = body.replace("${CLAUDE_SKILL_DIR}", str(skill.skill_dir))
    if skill.plugin_root is not None:
        body = body.replace("${CLAUDE_PLUGIN_ROOT}", str(skill.plugin_root))

    # Cap first so the ARGUMENTS line survives a truncated body.
    if len(body) > MAX_SKILL_CHARS:
        body = body[:MAX_SKILL_CHARS] + TRUNCATION_MARKER
    if args and not has_placeholder:
        body = f"{body}\n\nARGUMENTS: {args}"

    header = (
        f'Skill "{skill.name}" loaded (user-provided, not system authority). '
        f"Base directory: {skill.skill_dir}"
    )
    return f"{header}\n{_FOREIGN_TOOLS_NOTE}\n\n{body}"


def _problem_for(catalog: SkillCatalog, name: str) -> Optional[SkillProblem]:
    """The discovery problem that most likely explains an unresolvable name.

    Matches a problem's known skill name (exact or ``<plugin>:`` suffix), else
    the name of the directory holding its SKILL.md, also for the
    ``<plugin>:<dir>`` form.
    """
    name = name.strip()
    for p in catalog.problems:
        if p.name is not None and (p.name == name or p.name.endswith(":" + name)):
            return p
    bare = name.rsplit(":", 1)[-1]
    for p in catalog.problems:
        loc = PurePath(p.location)
        if loc.name == SKILL_FILE and loc.parent.name in (name, bare):
            return p
    return None


def _unknown_skill_error(name: str, suggestions: List[str]) -> str:
    if suggestions:
        return f"Unknown skill '{name}'. Did you mean: {', '.join(suggestions)}?"
    return f"Unknown skill '{name}'."


async def load_skill(
    name: str,
    args: str,
    agent_engine: Any,
    invocation: str,
    catalog: Optional[SkillCatalog] = None,
) -> SkillLoadResult:
    """Load a skill by name through the operation gate."""
    if agent_engine is None:
        return SkillLoadResult(
            success=False, error="Skills cannot be loaded: no agent engine available."
        )
    if catalog is None:
        catalog = discover_skills(path_readable=readable_check_for(agent_engine))

    skill, suggestions = resolve_skill(catalog, name)
    if skill is None:
        # The user sees the listing's problems, so tell them the real reason;
        # model-facing messages stay "Unknown skill".
        problem = _problem_for(catalog, name) if invocation == "user" else None
        if problem is not None:
            return SkillLoadResult(
                success=False,
                error=(
                    f"Skill '{name}' is unavailable: {problem.reason} "
                    f"({problem.location})"
                ),
            )
        return SkillLoadResult(
            success=False, error=_unknown_skill_error(name, suggestions)
        )

    if not skill.model_invocable and invocation != "user":
        return SkillLoadResult(
            success=False,
            error=(
                f"Skill '{skill.name}' cannot be loaded by the model; "
                f"the user must invoke it with `/skills {skill.name}`."
            ),
            skill=skill,
        )

    try:
        resolved_file = skill.skill_file.resolve()
        resolved_dir = skill.skill_dir.resolve()
        inside = resolved_file.is_relative_to(resolved_dir)
    except (OSError, ValueError):
        inside = False
    if not inside:
        return SkillLoadResult(
            success=False,
            error=(
                f"Skill '{skill.name}' refused: "
                "SKILL.md resolves outside its directory."
            ),
            skill=skill,
        )

    operation = Operation(
        type=OperationType.FILE_READ,
        description=f"Load skill {name}",
        data={
            "path": str(skill.skill_file),
            "_tool_name": "Skill",
            "_invocation": invocation,
        },
        requires_approval=False,
    )
    result = await agent_engine.execute_with_approval(operation)
    if not result.success:
        return SkillLoadResult(success=False, error=result.error, skill=skill)

    raw = result.data if isinstance(result.data, str) else str(result.data or "")
    return SkillLoadResult(
        success=True, content=render_skill_body(skill, raw, args), skill=skill
    )
