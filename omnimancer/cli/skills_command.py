"""The ``/skills`` slash command: list discovered skills or invoke one.

Kept out of ``command_dispatch.py`` on purpose; the dispatcher delegates here.
"""

from __future__ import annotations

from typing import Any

from rich.markup import escape
from rich.table import Table

from ..core.skill_loader import load_skill
from ..core.skills import discover_skills, readable_check_for, skills_enabled
from .commands import Command

DISABLED_MESSAGE = "Skills are disabled (OMNIMANCER_SKILLS=0). Unset it to enable."

SEARCHED = (
    "No skills found. Searched: .omnimancer/skills (project), "
    "~/.omnimancer/skills, .claude/skills (project), ~/.claude/skills, "
    "and enabled Claude Code plugins."
)


async def handle_skills_command(cli: Any, command: Command) -> None:
    """``/skills`` lists; ``/skills <name> [args...]`` loads and submits."""
    args = list(command.args or [])
    if not skills_enabled():
        if args:
            cli._show_error(DISABLED_MESSAGE)
        else:
            cli.console.print(DISABLED_MESSAGE)
        return

    agent_engine = getattr(cli.engine, "agent_engine", None)
    if not args:
        _list_skills(cli, agent_engine)
        return

    if agent_engine is None:
        cli._show_error("Agent engine not available; cannot load skills.")
        return
    result = await load_skill(args[0], " ".join(args[1:]), agent_engine, "user")
    if result.success:
        submission = Command.create_chat_message(result.content)
        # Skill text may come from untrusted project or plugin files: an
        # @path inside it must not inject files outside the operation gate.
        submission.parameters["skip_file_mentions"] = True
        # The panel shows this short summary; the full body goes to the model.
        submission.parameters["display_text"] = " ".join(["/skills", *args])
        await cli._handle_chat_message(submission)
    else:
        # Errors can quote skill files and paths: never parse them as markup.
        cli._show_error(escape(result.error or ""))


def _list_skills(cli: Any, agent_engine: Any) -> None:
    catalog = discover_skills(path_readable=readable_check_for(agent_engine))
    console = cli.console
    if not (catalog.skills or catalog.shadowed or catalog.problems):
        console.print(SEARCHED)
        return

    if catalog.skills:
        table = Table(title="Skills")
        table.add_column("Name")
        table.add_column("Source")
        table.add_column("Model can load")
        for s in catalog.skills:
            table.add_row(s.name, s.source, "yes" if s.model_invocable else "no")
        console.print(table)
    else:
        console.print(SEARCHED)

    if catalog.shadowed:
        console.print("\nShadowed (a higher-priority skill has the same name):")
        for s in catalog.shadowed:
            console.print(f"  {s.name}  [{s.source}]  {s.skill_file}", markup=False)

    if catalog.problems:
        console.print("\nProblems:")
        for p in catalog.problems:
            console.print(f"  {p.location}: {p.reason}", markup=False)
