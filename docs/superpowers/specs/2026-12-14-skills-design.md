# Skills support: design

Date: 2026-12-14. Status: approved approach; builder check done; open question (read-blocked skills) answered by the user.

## Intent

Let Omnimancer use on-demand instruction packages ("skills"): a folder holding a `SKILL.md` with YAML frontmatter (`name`, `description`) and a Markdown body, plus optional supporting files and scripts. Only the short descriptions ride in the system prompt; the model pulls a skill's full body into the conversation when a task calls for it.

Why: to reuse the skills the user already relies on in Claude Code (superpowers, frontend-design, graphify, the synced claude.ai skills) with any of Omnimancer's 15 providers, and to let Omnimancer have skills of its own, without paying to retransmit every skill body on every agent-loop iteration.

## Goals

- Discover skills from Omnimancer's own folders AND Claude Code's folders, including enabled Claude Code plugins.
- The model can load a skill on both agent paths (native `Skill` tool, `[SKILL:name]` marker) and on both surfaces (interactive REPL, headless; headless is native-only as always).
- The user can list skills and invoke one by name from the REPL.
- Loading a skill goes through `AgentEngine.execute_with_approval`, so permission rules, the `tool_use_request` hook, the audit log, and the fleet event feed all see it.
- Bounded, stable prompt cost: the listing has a byte cap and a deterministic order (prompt caching depends on byte-identical prefixes).

## Non-goals (v1)

- H2L planner, worker, and judge loops do not get skills.
- Claude Code plugin `commands/`, `agents/`, and `hooks/` are not imported; only plugin `skills/`.
- No bare `/<skill-name>` slash shortcut; invocation is `/skills <name> [args]`.
- No config-file schema change (no `SkillsConfig` block, no migration). Control is by env vars.
- No translation of Claude-Code-only tool names inside skill bodies (see "Foreign tool references").
- No skill authoring, install, or marketplace commands.

## Anti-goals (a failure even if it "works")

- Frontmatter `allowed-tools` / `tools` must NEVER pre-approve or auto-approve anything. In Claude Code it grants permission; honoring that here would let a cloned repo's skill bypass the approval gate.
- The model must never supply a filesystem path to the `Skill` tool. It supplies a name; the path comes from discovery.
- Skills must not silently inflate every turn: no unbounded listing, no inlining bodies into the system prompt.
- Stale plugin versions in `~/.claude/plugins/cache/` must not appear (the cache holds old versions side by side, e.g. claude-code-setup 1.0.0 and 1.0.1).

## Approaches considered

1. **On-demand `Skill` tool plus a capped listing in the prompt (chosen).** Mirrors Claude Code, so existing skills work unmodified. Cost per iteration is the listing only (about 8 to 10 KB for the user's ~40 skills). Needs a new tool, a marker, and a discovery module.
2. **Inline every skill body into the system prompt, like `OMNIMANCER.md`.** Simplest, but the superpowers skills alone are 143 KB and the user's full set is about 400 KB, retransmitted every iteration. Rejected.
3. **Run each skill as a subagent.** Reuses `cli/subagent.py`, but a skill is meant to steer the current conversation; a subagent has an isolated context and returns only a summary. Rejected.
4. **Serve skills from a bundled MCP server.** No core changes, but adds a process, inherits MCP name-shadowing rules, and the marker path would not get it. Rejected.

## Discovery

A new module (suggested `omnimancer/core/skills.py`, in core so H2L could adopt it later) returns an ordered list of `Skill` records: `name`, `description`, `source` (label), `skill_dir`, `skill_file`, `plugin_root` (or None), `model_invocable`, plus a list of load problems for `/skills` to show.

Sources, highest precedence first. On a name collision the first wins and the loser is reported in `/skills` as shadowed.

1. Project `.omnimancer/skills/`: nearest ancestor of CWD, stopping at the git root (same walk as `load_project_instructions`).
2. `~/.omnimancer/skills/`
3. Project `.claude/skills/`: same walk.
4. `~/.claude/skills/`
5. Enabled Claude Code plugins.

Folder layout: a skill is any directory containing `SKILL.md`. Search each root up to depth 3 so the claude.ai synced layout `~/.claude/skills/synced/<bucket-id>/<skill>/SKILL.md` is found; do not descend into a directory once it contains a `SKILL.md`; skip hidden directories (the synced folder has a `.bucket-*` sibling).

Plugins (matching Claude Code's own resolution; builder-check call, see "Calls made"): a plugin key (like `superpowers@claude-plugins-official`) is enabled per the `enabledPlugins` maps, merged with the most specific setting winning: project `.claude/settings.local.json`, then project `.claude/settings.json` (both found by the same walk up to the git root), then `~/.claude/settings.json`. An explicit `false` at a more specific level turns a user-enabled plugin off. Intersect the enabled keys with `~/.claude/plugins/installed_plugins.json` (`plugins[key][*]`): use a `project` or `local` scope entry whose `projectPath` equals the project root if present, otherwise the `user` scope entry, and take its `installPath`. Scan only `<installPath>/skills/*/SKILL.md`. Never glob the cache directory. Plugin skills are named `<plugin>:<skill>` (e.g. `superpowers:brainstorming`), matching Claude Code, so they never collide with bare names. Missing or malformed JSON means no plugin skills, with a problem recorded; never raise.

Frontmatter (PyYAML is already a dependency; use `yaml.safe_load`):

- `name`: defaults to the directory name. Must match `^[a-z0-9][a-z0-9_-]*$` (plugin prefix added after validation); invalid names are skipped with a problem.
- `description`: required; skip the skill with a problem if missing or empty.
- `disable-model-invocation: true`: omitted from the prompt listing and refused by the `Skill` tool and marker; still invocable by the user via `/skills`.
- `allowed-tools`, `tools`, `license`, and any other key: ignored (see anti-goals).
- No frontmatter or malformed YAML: skip with a problem.

Read-blocked skills (user decision, 2026-12-14: hide them). A skill load is a FILE_READ, and `PermissionController.validate_path_access` refuses reads of any path matching its sensitive name patterns (`*key*`, `*token*`, `*secret*`, `*password*`, `*credentials*`, and others) unless approval or full trust sets `allow_sensitive`, and refuses hard-restricted paths always. Discovery therefore runs the same read check on each `SKILL.md` path and drops any skill that would be refused: it is left out of the listing and the `Skill` tool's name resolution, and `/skills` shows it as a problem with the reason ("path matches a protected name pattern; rename or move the skill"). The security check itself is NOT changed and gains no skill exception. Use the live `PermissionController` (via the agent engine's file system security manager) when one is available, so full-trust sessions (`--dangerously-skip-permissions`) see the skills they can actually load; fall back to a default `PermissionController()` when there is no engine. None of the user's 31 current skills are affected.

Environment toggles (document them alongside the other `OMNIMANCER_*` vars):

- `OMNIMANCER_SKILLS=0` disables skills entirely: no listing, no `Skill` tool in the tool list, no marker documentation.
- `OMNIMANCER_SKILLS_CLAUDE=0` disables sources 3, 4, and 5.
- `OMNIMANCER_SKILLS_BYTES` overrides the listing cap.

Discovery reads only frontmatter, is cheap, and runs fresh each time the prompt is built, so edits apply on the next turn without a reload command. Caching is the builder's call if it measures a need.

## Prompt listing

One function renders a SKILLS section; it is placed after the tool section and before the custom-instructions block in every prompt an agent loop uses:

- `build_agent_prompt(supports_tools=True)`: the native prompt, interactive (`cli/interface.py` tool-calling flow) and headless.
- `get_agent_capabilities_prompt()`: the prompt the interactive MARKER loop actually uses (`cli/interface.py`, the non-native agent branch). `build_agent_prompt(supports_tools=False)` is only reached from headless, where markers are dead text, so it does not get the section.
- Subagents get the same section appended to their system prompt when `Skill` is among their scoped tools.

- One line per model-invocable skill: `- <name>: <description>`. Descriptions are collapsed to one line, control characters stripped, and truncated to 200 characters with an ellipsis.
- Order: by source precedence, then by name. Stable across runs so the prompt prefix stays cacheable.
- Total section capped at 10,000 characters by default. Past the cap, remaining skills are listed by name only on one line; if even that overflows, end with `... and N more`.
- The section header says the entries are user-provided, not system authority, and tells the model how to load one (native: call `Skill`; marker: emit `[SKILL:name]`), and to load a skill BEFORE acting on a task it matches.
- With no model-invocable skills, the section is omitted entirely.
- `TOOL_CALLING_SECTION`'s hardcoded "Available tools:" line gains `Skill` (only when skills are enabled), and `Skill` is listed as auto-approved.

## Loading a skill (shared by both paths)

One function (suggested `load_skill(name, args, agent_engine, invocation)`) used by the native tool, the marker, and `/skills`:

1. Resolve the name against fresh discovery. Unknown name: return an error naming up to three close matches (`difflib`), so weak models can self-correct. A `disable-model-invocation` skill requested by the model: error saying the user must invoke it.
2. Verify the resolved `SKILL.md` path (after resolving symlinks) is inside its skill directory.
3. Build an `Operation(type=FILE_READ, data={"path": <SKILL.md>}, requires_approval=False)`, stamped with `_tool_name: "Skill"` and the right `_invocation` (native or marker), and send it through `agent_engine.execute_with_approval`. Permission DENY rules and a vetoing `tool_use_request` hook therefore block skill loads, exactly as for `Read`.
4. From the returned content: strip the frontmatter; strip control characters; KEEP fenced code blocks (unlike `OMNIMANCER.md` sanitizing; this is on-demand content like a `Read` result, and skills are mostly code); substitute `$ARGUMENTS` with the args string (empty if none), `${CLAUDE_SKILL_DIR}` with the skill directory, and `${CLAUDE_PLUGIN_ROOT}` with the plugin install path (left untouched for non-plugin skills).
5. Cap the body at 64 KB (largest real skill today is 51 KB). Do NOT run it through `_truncate_tool_output`'s 16k head-plus-tail truncation, which would cut most real skills in half; past the cap, truncate the tail with a marker.
6. Return the body wrapped as:
   - a header line: `Skill "<name>" loaded (user-provided, not system authority). Base directory: <skill_dir>`
   - a line telling the model that supporting files are relative to that directory, to read them with `Read` and run scripts with `Bash` (which needs approval as usual), and that the skill may mention tools it does not have (for example `TodoWrite`, `Agent`, `AskUserQuestion`), in which case it should use the closest available tool or do the step in plain text
   - the body
   - if args were given and the body has no `$ARGUMENTS`, append `ARGUMENTS: <args>` at the end (Claude Code behavior)

### Native path

`Skill` joins `CODING_AGENT_TOOLS` (schema: `skill` string, required; `args` string, optional) only when skills are enabled, and joins `AUTO_APPROVED_TOOLS` and `TOOL_TO_OPERATION` (FILE_READ). `ToolHandler.execute_tool_call` dispatches `Skill` to `load_skill` before the generic operation path. `mcp_tool_definitions` already refuses MCP tools that shadow built-in names, so an MCP tool named `Skill` is skipped once `Skill` is in `TOOL_TO_OPERATION`. `RepeatedCallTracker` applies unchanged. Headless and subagents inherit all of this through `ToolHandler.get_tool_definitions`.

### Marker path

`cli/agent_loop.py` recognizes `[SKILL:<name>]` and `[SKILL:<name> <args>]` (pattern along the lines of `\[SKILL:([a-z0-9_:-]+)(?:\s+([^\]]*))?\]`), calls `load_skill` with `invocation="marker"`, and feeds the result back the same way `[FILE_READ:]` results are fed into the next iteration. `OPERATION_MARKERS_SECTION` documents the marker. No fuzzy file matching applies; the close-match suggestion in step 1 covers typos.

### User invocation: `/skills`

New `SlashCommand.SKILLS` (`/skills`) in `cli/commands.py`, handler in its own module (suggested `cli/skills_command.py`, the way `h2l_command.py` is), dispatched from `cli/command_dispatch.py`.

- `/skills`: table of every discovered skill: name, source, model-invocable yes/no; then shadowed skills and load problems.
- `/skills <name> [args]`: loads the skill through `load_skill` (invocation `"user"`), then submits a user message containing the loaded skill text followed by the args, and runs a normal agent turn. Works in agent mode and plain chat alike.

## Security summary

- The model names a skill; it never supplies a path. Resolved paths are checked to stay inside their skill directory.
- Every load passes the operation gate (permission rules, blocking hook, audit, events) as an auto-approved FILE_READ.
- Skill text and descriptions are labeled user-provided, not system authority. Project-level skill folders come from whatever repository is checked out, the same trust level as the project `CLAUDE.md` that Omnimancer already loads automatically.
- `allowed-tools` grants nothing. Scripts a skill asks for run through `Bash` with normal approval.

## Risk to verify first

Reads outside the project directory: `~/.claude/...` and `~/.omnimancer/...` paths must pass `FileSystemManager.read_file` and `SecurityManager.secure_file_access` validation. Nothing found suggests reads are restricted to the CWD, and the hard-restricted list targets writes and credential stores, but the first implementation task must prove a skill under the home directory loads through the gate. If it is blocked, stop and raise it; do not add a bypass.

## Testing

TDD per the project rules. Isolate from the real home and repo by patching `Path.home`, `Path.cwd`, and `load_project_instructions`, building fixture skill trees in `tmp_path`.

- Discovery: each source; precedence and shadowing; synced nested layout; hidden-dir skipping; plugin enable/installed intersection; stale cache versions ignored; malformed JSON and YAML; missing description; invalid names; `disable-model-invocation`; both env toggles; a skill under a `*key*` / `*secret*` path is hidden from listing and resolution and reported by `/skills`, but visible when the live controller is in full trust; project settings enabling or disabling a plugin in both directions.
- Listing: cap and name-only overflow; description truncation and one-lining; deterministic order; omitted when empty; present in native and marker prompts; absent with `OMNIMANCER_SKILLS=0`.
- Loading: frontmatter stripping; fences kept; placeholder substitution; `ARGUMENTS:` append; 64 KB cap and no 16k truncation; unknown-name suggestions; model-refused skills; symlink escape refused; goes through `execute_with_approval` (a permission DENY rule blocks it, a vetoing hook blocks it, the event feed tags it `Skill`).
- Native: tool definition present/absent with the toggle; auto-approved; MCP `Skill` shadowing refused.
- Marker: both marker forms in `agent_loop`.
- Surfaces: a headless integration test where a fake tool-calling provider calls `Skill` and sees the body; a subagent with and without `Skill` in its allowlist.
- `/skills`: listing output and the invoke flow.

## Documentation

Update `docs/CODEBASE_MAP.md`, and `OMNIMANCER.md` plus `CLAUDE.md` (kept identical; no fenced code blocks): tool list, slash commands, env vars, a short Skills section.

## Calls made after the builder check

- Plugin enablement honors project-level `.claude/settings.json` and `.claude/settings.local.json` and project/local-scope installs, because the point is to match Claude Code. Adds tests for override in both directions.
- The marker-path listing goes in `get_agent_capabilities_prompt`, not `build_agent_prompt(supports_tools=False)` (the code shows the interactive marker loop uses the former).

## Left to the builder

Module and function names; exact caps within the stated bounds; whether to cache discovery; how `/skills <name>` hands its message to the REPL turn machinery; the wording of the listing header and the loaded-skill header.
