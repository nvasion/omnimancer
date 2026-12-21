# Skills Support Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Omnimancer discovers `SKILL.md` skills from its own folders, Claude Code's folders, and enabled Claude Code plugins, lists them compactly in the agent prompt, and lets the model (native `Skill` tool or `[SKILL:name]` marker) or the user (`/skills <name>`) load one on demand through the operation gate.

**Architecture:** `omnimancer/core/skills.py` owns discovery (pure filesystem plus frontmatter, returns a `SkillCatalog`). `omnimancer/core/skill_loader.py` owns loading: resolve a name, send a FILE_READ `Operation` through `AgentEngine.execute_with_approval`, render the body. Everything agent-facing (prompt listing, native tool, marker, subagents, `/skills`) calls those two modules, so there is one discovery and one load path.

**Tech Stack:** Python 3.10+, PyYAML (`yaml.safe_load`, already a dependency), `difflib`, pytest with `asyncio_mode=auto`.

**Spec:** `docs/superpowers/specs/2026-12-14-skills-design.md`. Read it first; this plan does not repeat its rationale.

## Global Constraints

- Frontmatter `allowed-tools` / `tools` never pre-approves or auto-approves anything. Ignore both keys.
- The model never supplies a path; it supplies a skill name. Paths come only from discovery.
- `PermissionController` and `SecurityManager` gain no skill exception. Read-blocked skills are hidden, not unblocked.
- Never glob `~/.claude/plugins/cache/`; plugin paths come only from `installed_plugins.json` `installPath`.
- Listing cap: 10,000 characters by default, `OMNIMANCER_SKILLS_BYTES` overrides. Descriptions truncated to 200 characters, one line.
- Loaded body cap: 64,000 characters. Never pass skill content through `_truncate_tool_output` (16k) or the marker FILE_READ 5,000-character truncation.
- Fenced code blocks in skill bodies are KEPT.
- `OMNIMANCER_SKILLS=0` disables everything; `OMNIMANCER_SKILLS_CLAUDE=0` disables `.claude` user/project and plugin sources.
- Skill name regex before any plugin prefix: `^[a-z0-9][a-z0-9_-]*$`. Plugin skills are named `<plugin>:<skill>`, where `<plugin>` is the part of the plugin key before `@`.
- Search each skill root to depth 3, skip hidden directories, stop descending into a directory that contains `SKILL.md`.
- No config schema change, no migration. Session state never written to `~/.omnimancer/config.json`.
- Tests patch `Path.home` and `Path.cwd` (and `load_project_instructions` where prompts are built), and build skill trees under `tmp_path`. Never read the real home directory.
- Commit messages are conventional: `feat(skills): ...` / `test(skills): ...` / `docs(skills): ...`.
- Every commit step means: `git add -- <the listed paths>` (new files must be added first), then `git commit -m "<message>" -- <the listed paths>`, so nothing else staged rides along.
- OMNIMANCER.md and CLAUDE.md contain no fenced code blocks.

## Review Focus

1. A model calls `Skill` with the bare name `brainstorming` when only `superpowers:brainstorming` exists: it should load (unique plugin-suffix match), not fail. Pinned in Task 6. (Plan call beyond the spec: weak models drop the prefix; auto-resolve only when exactly one skill has that suffix and no bare skill has the name.)
2. A `SKILL.md` saved on Windows (CRLF line endings, UTF-8 BOM) should parse like any other. Pinned in Task 2.
3. A skill directory that is itself a symlink (common for dev checkouts) should load; a `SKILL.md` symlinked to a file outside its directory should be refused. Pinned in Task 6.
4. A `SKILL.md` with invalid UTF-8 or a multi-megabyte body must not crash or stall discovery: discovery reads at most the first 16 KB, records a problem on decode/parse failure. Pinned in Task 2.
5. `args` containing `$`, backslashes, or regex metacharacters, and bodies with several `$ARGUMENTS`, must substitute literally (`str.replace`, not `re.sub`). Pinned in Task 6.

---

### Task 1: Prove skills outside the project pass the read gate

The spec's first risk. If this test fails for a reason other than a missing import, STOP and report it; do not add a bypass.

**Files:**
- Test: `tests/core/test_skill_read_gate.py`

**Interfaces:**
- Consumes: `AgentEngine(config_manager, base_path=...)`, `Operation`, `OperationType.FILE_READ` (existing).
- Produces: nothing; a guard test.

- [ ] **Step 1: Write the test**

`test_skill_file_outside_project_reads_through_gate`: build `ConfigManager(str(tmp_path / "config.json"))` (call `get_config()` once), `AgentEngine(config_manager, base_path=tmp_path / "project")` with `project` created, write `tmp_path / "home" / ".claude" / "skills" / "demo" / "SKILL.md"` containing `---\nname: demo\ndescription: d\n---\nBODY`. Send `Operation(type=OperationType.FILE_READ, description="Skill demo", data={"path": str(that_file)}, requires_approval=False)` through `await engine.execute_with_approval(op)`. Assert `result.success is True` and `"BODY" in result.data`.

Second test `test_sensitive_named_skill_path_is_refused`: same, but the directory is `.../skills/api-key-setup/SKILL.md`; assert `result.success is False`. This documents the behavior Task 4 hides.

- [ ] **Step 2: Run**

Run: `pytest tests/core/test_skill_read_gate.py -v`
Expected: both PASS with no product change. If the first fails, stop and report the failure output.

- [ ] **Step 3: Commit**

`git add tests/core/test_skill_read_gate.py` then `git commit -m "test(skills): pin read-gate behavior for skill files outside the project"`

---

### Task 2: Discovery from Omnimancer and Claude Code skill folders

**Files:**
- Create: `omnimancer/core/skills.py`
- Test: `tests/core/test_skills_discovery.py`

**Interfaces:**
- Produces (in `omnimancer/core/skills.py`):
  - `@dataclass(frozen=True) class Skill: name: str; description: str; source: str; skill_dir: Path; skill_file: Path; plugin_root: Optional[Path]; model_invocable: bool`
  - `@dataclass(frozen=True) class SkillProblem: location: str; reason: str`
  - `@dataclass class SkillCatalog: skills: List[Skill]; shadowed: List[Skill]; problems: List[SkillProblem]` with `def model_invocable(self) -> List[Skill]` (order preserved)
  - `def skills_enabled() -> bool` (`os.environ.get("OMNIMANCER_SKILLS") != "0"`)
  - `def claude_sources_enabled() -> bool` (`OMNIMANCER_SKILLS_CLAUDE != "0"`)
  - `def discover_skills(cwd: Optional[Path] = None, home: Optional[Path] = None, path_readable: Optional[Callable[[Path], bool]] = None) -> SkillCatalog` (defaults: `Path.cwd()`, `Path.home()`, no read check). Returns an empty catalog when `skills_enabled()` is False.
  - Source labels, in precedence order: `"project:.omnimancer"`, `"user:.omnimancer"`, `"project:.claude"`, `"user:.claude"`, and `"plugin:<key>"` (Task 3).
- Never raises: every failure becomes a `SkillProblem`.

- [ ] **Step 1: Write the failing tests**

A helper `_skill(root, rel, front, body="BODY")` writes `root/rel/SKILL.md` as `"---\n" + front + "\n---\n" + body`. Tests, each with `home = tmp_path/"home"`, `cwd = tmp_path/"repo"/"sub"`, and `tmp_path/"repo"/".git"` created:

- `test_discovers_all_four_folder_sources_in_precedence_order`: one skill each in `repo/.omnimancer/skills/a`, `home/.omnimancer/skills/b`, `repo/.claude/skills/c`, `home/.claude/skills/d`; assert `[s.name for s in cat.skills] == ["a", "b", "c", "d"]` and sources match the four labels.
- `test_project_walk_stops_at_git_root`: a skill in `tmp_path/.omnimancer/skills/outside` (above `.git`) is not found.
- `test_name_collision_first_wins_and_loser_is_shadowed`: `x` in both `home/.omnimancer` and `home/.claude`; `cat.skills` has one `x` with source `"user:.omnimancer"`; `cat.shadowed` holds the `.claude` one.
- `test_nested_synced_layout_found`: `home/.claude/skills/synced/bucket-1/xlsx/SKILL.md` is found as `xlsx`.
- `test_hidden_dirs_skipped_and_depth_limited`: `home/.claude/skills/.bucket-1/h/SKILL.md` and `home/.claude/skills/a/b/c/d/SKILL.md` (depth 4) are not found.
- `test_does_not_descend_into_a_skill_dir`: `home/.claude/skills/outer/SKILL.md` plus `outer/inner/SKILL.md`; only `outer` found.
- `test_name_defaults_to_directory_name`: no `name:` key, dir `my-skill` gives `my-skill`.
- `test_missing_description_is_a_problem`, `test_invalid_name_is_a_problem` (`name: Bad Name`), `test_no_frontmatter_is_a_problem`, `test_malformed_yaml_is_a_problem` (`description: [unclosed`): each skill absent from `cat.skills`, one `SkillProblem` whose `location` contains the file path.
- `test_disable_model_invocation`: `disable-model-invocation: true` gives `model_invocable is False`, skill still in `cat.skills`, absent from `cat.model_invocable()`.
- `test_allowed_tools_is_ignored`: `allowed-tools: Bash` parses fine; `Skill` has no field for it.
- `test_crlf_and_bom_parse` (Review Focus 2): file bytes `b"\xef\xbb\xbf---\r\nname: w\r\ndescription: win\r\n---\r\nBODY"` gives a skill `w` with description `"win"`.
- `test_invalid_utf8_and_huge_file_do_not_crash` (Review Focus 4): one `SKILL.md` with bytes `b"---\nname: bad\n\xff\xfe\n"`; another with valid frontmatter followed by 5 MB of body. No exception; the huge one is discovered; the bad one is a problem.
- `test_skills_env_toggle_disables_everything` (`monkeypatch.setenv("OMNIMANCER_SKILLS", "0")`) gives an empty catalog; `test_claude_env_toggle_keeps_omnimancer_sources` (`OMNIMANCER_SKILLS_CLAUDE=0`) leaves only `.omnimancer` sources.

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/core/test_skills_discovery.py -v`
Expected: FAIL with `ModuleNotFoundError: omnimancer.core.skills`.

- [ ] **Step 3: Implement `discover_skills` in `omnimancer/core/skills.py`**

Read at most the first 16 KB of each `SKILL.md` as bytes, decode with `utf-8-sig` (strict; decode failure is a problem), normalize `\r\n` to `\n`, split frontmatter on the first two `---` lines, `yaml.safe_load` it (non-dict is a problem). Project roots come from walking `cwd` up to the first directory containing `.git` (or the filesystem root), nearest `.omnimancer/skills` and nearest `.claude/skills` each. Use `os.walk` with in-place pruning for the depth and hidden-dir rules.

- [ ] **Step 4: Run to verify they pass**

Run: `pytest tests/core/test_skills_discovery.py -v`
Expected: all PASS.

- [ ] **Step 5: Commit**

`git add omnimancer/core/skills.py tests/core/test_skills_discovery.py` then `git commit -m "feat(skills): discover SKILL.md skills from Omnimancer and Claude Code folders"`

---

### Task 3: Enabled Claude Code plugin skills

**Files:**
- Modify: `omnimancer/core/skills.py`
- Test: `tests/core/test_skills_plugins.py`

**Interfaces:**
- Consumes: Task 2 types.
- Produces: plugin skills in `discover_skills` output, after the four folder sources, with `name="<plugin>:<skill>"`, `source="plugin:<key>"`, `plugin_root=Path(installPath)`. Plugins sorted by key; skills within a plugin sorted by name.

- [ ] **Step 1: Write the failing tests**

Helper writes `home/.claude/settings.json` (`{"enabledPlugins": {...}}`), `home/.claude/plugins/installed_plugins.json` (`{"version": 2, "plugins": {key: [entries]}}`), and plugin trees under `tmp_path/"pcache"/...`.

- `test_enabled_user_plugin_skills_listed_with_prefix`: `superpowers@mkt` enabled, user-scope entry `installPath = pcache/superpowers/7.0.2` with `skills/brainstorming/SKILL.md`; catalog contains `superpowers:brainstorming`, `plugin_root` equals the install path.
- `test_disabled_or_uninstalled_plugins_ignored`: enabled-but-not-installed and installed-but-`false` both contribute nothing.
- `test_stale_cache_versions_never_scanned`: `pcache/superpowers/7.0.1/skills/old/SKILL.md` exists, `installPath` points at `7.0.2`; `superpowers:old` absent.
- `test_project_settings_disable_user_enabled_plugin`: `repo/.claude/settings.json` has `{"enabledPlugins": {"superpowers@mkt": false}}`; plugin skills absent.
- `test_project_local_settings_enable_plugin`: user settings lack the key, `repo/.claude/settings.local.json` enables it; skills present. Also `settings.local.json` `false` beats `settings.json` `true`.
- `test_project_scope_install_preferred_for_matching_project`: two entries, `user` with `installPath` A and `project` with `projectPath == str(repo)` and `installPath` B; skills come from B. With a non-matching `projectPath`, from A.
- `test_malformed_plugin_json_is_a_problem`: invalid JSON in `installed_plugins.json` yields no plugin skills, one problem, no exception.
- `test_claude_toggle_disables_plugins`: `OMNIMANCER_SKILLS_CLAUDE=0` gives no plugin skills.

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/core/test_skills_plugins.py -v`
Expected: FAIL (no plugin skills discovered).

- [ ] **Step 3: Implement plugin resolution in `omnimancer/core/skills.py`**

Merge `enabledPlugins` maps with dict updates in the order user settings, project `settings.json`, project `settings.local.json` (later wins); keep keys whose value is `True`. Scan only `<installPath>/skills/*/SKILL.md` (depth 1) with the Task 2 parser.

- [ ] **Step 4: Run to verify they pass**

Run: `pytest tests/core/test_skills_plugins.py tests/core/test_skills_discovery.py -v`
Expected: all PASS.

- [ ] **Step 5: Commit**

`git commit -m "feat(skills): load skills from enabled Claude Code plugins" -- omnimancer/core/skills.py tests/core/test_skills_plugins.py`

---

### Task 4: Hide skills the read gate would refuse

**Files:**
- Modify: `omnimancer/core/skills.py`
- Test: `tests/core/test_skills_discovery.py`

**Interfaces:**
- Produces: `def readable_check_for(agent_engine: Any) -> Callable[[Path], bool]`. Returns `lambda p: controller.validate_path_access(str(p), "read")` where `controller` is `agent_engine.file_system.security.permissions` when every attribute exists, else a fresh `PermissionController()`. `discover_skills(path_readable=...)` moves a refused skill out of `skills` into `problems` with reason `"path matches a protected name pattern; rename or move the skill"`.

- [ ] **Step 1: Write the failing tests**

- `test_sensitive_path_skill_hidden_and_reported`: skill at `home/.claude/skills/api-key-setup`, `discover_skills(..., path_readable=readable_check_for(None))`; not in `cat.skills`; a problem with that reason.
- `test_full_trust_controller_shows_sensitive_skill`: a `PermissionController()` with `full_trust = True`, wrapped in `SimpleNamespace(file_system=SimpleNamespace(security=SimpleNamespace(permissions=controller)))`; the skill IS in `cat.skills`.
- `test_no_check_when_path_readable_is_none`: default call keeps it (discovery stays pure for callers that skip the check).

- [ ] **Step 2: Run, expect FAIL** (`readable_check_for` undefined)

Run: `pytest tests/core/test_skills_discovery.py -k "sensitive or full_trust or path_readable" -v`

- [ ] **Step 3: Implement `readable_check_for` and the filter**

- [ ] **Step 4: Run the discovery suites, expect PASS**

Run: `pytest tests/core/test_skills_discovery.py tests/core/test_skills_plugins.py -v`

- [ ] **Step 5: Commit**

`git commit -m "feat(skills): hide skills whose path the read gate would refuse" -- omnimancer/core/skills.py tests/core/test_skills_discovery.py`

---

### Task 5: Skills listing in the agent prompts

**Files:**
- Modify: `omnimancer/cli/system_prompts.py`, `omnimancer/cli/interface.py` (lines ~786 and ~1063), `omnimancer/cli/headless.py` (~577)
- Test: `tests/test_system_prompts.py`

**Interfaces:**
- Consumes: `discover_skills`, `readable_check_for`, `skills_enabled`, `SkillCatalog.model_invocable()`.
- Produces:
  - `DEFAULT_SKILLS_LISTING_CHARS = 10_000`
  - `def render_skills_section(catalog: SkillCatalog, mode: str) -> str` where `mode` is `"native"` or `"marker"`; returns `""` when there are no model-invocable skills.
  - `build_agent_prompt(supports_tools: bool = False, agent_engine: Any = None) -> str`: appends the native section only when `supports_tools` is True.
  - `get_agent_capabilities_prompt(agent_engine: Any = None) -> str`: appends the marker section.
  - Both place the section after the tool/marker sections and before the custom-instructions block, discovering with `path_readable=readable_check_for(agent_engine)`.
  - Call sites pass the engine: `build_agent_prompt(supports_tools=True, agent_engine=agent_engine)` in `interface.py` and the headless equivalent; `_get_agent_capabilities_prompt` passes `getattr(self.engine, "agent_engine", None)`.

- [ ] **Step 1: Write the failing tests** (class `TestSkillsSection`; patch `Path.home`, `Path.cwd`, and `load_project_instructions` to return `""`)

- `test_native_prompt_lists_skills_and_skill_tool`: two skills; prompt contains `"- alpha: "`, `"- beta: "`, the substring `"Skill"` in the available-tools line, and Skill in the auto-approved line. The section text says entries are user-provided, not system authority, and to load a matching skill before acting.
- `test_marker_prompt_lists_skills_with_marker_syntax`: `get_agent_capabilities_prompt()` contains `"[SKILL:"`.
- `test_headless_marker_prompt_has_no_section`: `build_agent_prompt(supports_tools=False)` lacks the section header.
- `test_section_before_custom_instructions`: with `load_project_instructions` returning `"CUSTOM"`, the section's index < the index of `"CUSTOM"`.
- `test_description_one_line_and_truncated`: a 300-character multi-line description renders as one line of at most 200 characters plus an ellipsis.
- `test_listing_cap_falls_back_to_names`: `OMNIMANCER_SKILLS_BYTES=300`, 20 skills with 150-character descriptions; the cap counts the entry text only (everything after the fixed header), and that text is at most 300 characters; skills past the cap appear by name only, and when names overflow too the text ends with `"... and N more"`.
- `test_listing_is_deterministic`: two renders of the same tree are byte-identical.
- `test_no_section_when_no_skills_or_disabled`: empty tree gives no header; `OMNIMANCER_SKILLS=0` gives no header and no `Skill` in the tools line.
- `test_disable_model_invocation_not_listed`.

- [ ] **Step 2: Run, expect FAIL**

Run: `pytest tests/test_system_prompts.py -k Skills -v`

- [ ] **Step 3: Implement `render_skills_section`, thread `agent_engine` through both builders and the three call sites, and make the tools lines include `Skill` only when `skills_enabled()`**

- [ ] **Step 4: Run the whole prompt suite plus the surfaces, expect PASS**

Run: `pytest tests/test_system_prompts.py tests/cli/test_headless.py tests/cli/test_continuous_workflow.py -v`

- [ ] **Step 5: Commit**

`git commit -m "feat(skills): list available skills in native and marker agent prompts" -- omnimancer/cli/system_prompts.py omnimancer/cli/interface.py omnimancer/cli/headless.py tests/test_system_prompts.py`

---

### Task 6: Loading a skill through the operation gate

**Files:**
- Create: `omnimancer/core/skill_loader.py`
- Test: `tests/core/test_skill_loader.py`

**Interfaces:**
- Consumes: Task 2 to 4 discovery.
- Produces (in `omnimancer/core/skill_loader.py`):
  - `MAX_SKILL_CHARS = 64_000`
  - `@dataclass class SkillLoadResult: success: bool; content: str = ""; error: Optional[str] = None; skill: Optional[Skill] = None`
  - `def resolve_skill(catalog: SkillCatalog, name: str) -> Tuple[Optional[Skill], List[str]]`: exact match, else the unique plugin-suffix match (`<plugin>:<name>`) when no bare skill has that name, else `(None, up to 3 difflib close matches over all names)`.
  - `def render_skill_body(skill: Skill, raw: str, args: str) -> str`: pure; frontmatter stripped, control characters (except `\n`, `\t`) removed, fences kept, placeholders substituted, header and footer per the spec, `ARGUMENTS: <args>` appended when args are non-empty and the body has no `$ARGUMENTS`, truncated at `MAX_SKILL_CHARS` with a marker.
  - `async def load_skill(name: str, args: str, agent_engine: Any, invocation: str, catalog: Optional[SkillCatalog] = None) -> SkillLoadResult`: `invocation` is `"native"`, `"marker"`, or `"user"`. Discovers with `readable_check_for(agent_engine)` when `catalog` is None. A non-model-invocable skill with invocation other than `"user"` returns an error that says the user must invoke it with `/skills <name>`. Checks `skill.skill_file.resolve()` is inside `skill.skill_dir.resolve()`. Sends `Operation(type=OperationType.FILE_READ, description=f"Load skill {name}", data={"path": str(skill.skill_file), "_tool_name": "Skill", "_invocation": invocation}, requires_approval=False)` through `agent_engine.execute_with_approval`; a failed result becomes `SkillLoadResult(success=False, error=result.error)`.

- [ ] **Step 1: Write the failing tests**

Use the `_read_only_engine`-style stub from `tests/cli/test_read_only.py` (an `AgentEngine.__new__` with `_execute_operation` mocked to return the file's text) for gate tests, and pure calls for rendering.

- `test_loads_body_through_gate_with_skill_tag`: the mocked `_execute_operation` is awaited once with an operation whose `data["_tool_name"] == "Skill"`, `data["path"]` is the resolved file, `type is FILE_READ`.
- `test_permission_deny_rule_blocks_load`: config permissions with a deny rule for that path (use the rule shape from `tests/test_permission_rules.py`); `success is False`, `_execute_operation` not awaited.
- `test_vetoing_hook_blocks_load`: a `tool_use_request` hook that exits 1 (pattern from `tests/test_hooks.py`); `success is False`.
- `test_unknown_name_suggests_close_matches`: catalog `{"brainstorming", "debugging"}`, `name="brainstormin"`; error contains `"brainstorming"`.
- `test_bare_name_resolves_unique_plugin_suffix` (Review Focus 1): catalog has only `superpowers:brainstorming`; `resolve_skill(cat, "brainstorming")[0].name == "superpowers:brainstorming"`; with a second `other:brainstorming` it returns `None` plus both as suggestions.
- `test_model_cannot_load_user_only_skill`; `test_user_can_load_user_only_skill`.
- `test_symlinked_skill_dir_loads_but_escaping_file_refused` (Review Focus 3): skip on platforms where `os.symlink` raises.
- `test_render_strips_frontmatter_keeps_fences_and_header`: body with a fenced code block keeps the fence; output starts with `Skill "x" loaded (user-provided, not system authority). Base directory: <dir>` and mentions `Read`, `Bash`, and `TodoWrite`.
- `test_render_substitutes_placeholders_literally` (Review Focus 5): body `"$ARGUMENTS|$ARGUMENTS|${CLAUDE_SKILL_DIR}|${CLAUDE_PLUGIN_ROOT}"`, args `r"a$1\b.*"`; both `$ARGUMENTS` become exactly `a$1\b.*`; the skill dir is substituted; `${CLAUDE_PLUGIN_ROOT}` is left as-is when `plugin_root` is None and substituted when set.
- `test_render_appends_arguments_line_when_no_placeholder`.
- `test_render_caps_at_64k_not_16k`: a 50,000-character body survives intact; a 70,000-character body ends with a truncation marker and has length ≤ `MAX_SKILL_CHARS` plus header and marker.

- [ ] **Step 2: Run, expect FAIL** (module missing)

Run: `pytest tests/core/test_skill_loader.py -v`

- [ ] **Step 3: Implement `omnimancer/core/skill_loader.py`**

- [ ] **Step 4: Run, expect PASS**

Run: `pytest tests/core/test_skill_loader.py tests/core/test_skill_read_gate.py -v`

- [ ] **Step 5: Commit**

`git commit -m "feat(skills): load skills on demand through the operation gate" -- omnimancer/core/skill_loader.py tests/core/test_skill_loader.py`

---

### Task 7: Native `Skill` tool

**Files:**
- Modify: `omnimancer/core/agent/tool_definitions.py`, `omnimancer/cli/tool_handler.py`
- Test: `tests/test_tool_handler.py`

**Interfaces:**
- Consumes: `load_skill`, `skills_enabled`.
- Produces: `SKILL_TOOL = ToolDefinition(name="Skill", ..., parameters={"type": "object", "properties": {"skill": {"type": "string"}, "args": {"type": "string"}}, "required": ["skill"]}, auto_approved=True)` in `tool_definitions.py` (NOT inside `CODING_AGENT_TOOLS`). `ToolHandler.get_tool_definitions()` returns `CODING_AGENT_TOOLS + ([SKILL_TOOL] if skills_enabled() else []) + mcp tools`. `"Skill"` is added to `TOOL_TO_OPERATION` (FILE_READ) and `AUTO_APPROVED_TOOLS` unconditionally, which also makes `mcp_tool_definitions` refuse an MCP tool named `Skill`. `execute_tool_call` dispatches `"Skill"` to `load_skill(args["skill"], args.get("args", ""), self.agent_engine, "native")` before the generic path and returns `ToolResult(content=result.content)` or `ToolResult(content="", error=result.error)`, never via `_truncate_tool_output`.

- [ ] **Step 1: Write the failing tests**

- `test_skill_tool_present_only_when_enabled` (toggle via `OMNIMANCER_SKILLS`).
- `test_skill_tool_auto_approved`.
- `test_skill_call_returns_full_body_over_16k`: patch `omnimancer.cli.tool_handler.load_skill` to return a 30,000-character success; the `ToolResult.content` length is 30,000.
- `test_skill_call_error_is_surfaced`.
- `test_skill_call_missing_skill_arg_errors` (empty dict arguments gives an error result, no exception).
- `test_mcp_tool_named_skill_is_skipped` (pattern from the existing MCP shadowing test in this file).

- [ ] **Step 2: Run, expect FAIL**

Run: `pytest tests/test_tool_handler.py -k skill -v`

- [ ] **Step 3: Implement**

- [ ] **Step 4: Run, expect PASS**

Run: `pytest tests/test_tool_handler.py tests/cli/test_subagent.py -v`

- [ ] **Step 5: Commit**

`git commit -m "feat(skills): add the native Skill tool" -- omnimancer/core/agent/tool_definitions.py omnimancer/cli/tool_handler.py tests/test_tool_handler.py`

---

### Task 8: `[SKILL:name]` marker

**Files:**
- Modify: `omnimancer/cli/agent_loop.py`, `omnimancer/cli/system_prompts.py` (`OPERATION_MARKERS_SECTION`)
- Test: `tests/cli/test_skill_marker.py`

**Interfaces:**
- Consumes: `load_skill`.
- Produces: in `_parse_and_execute_operations`, pattern `r"\[SKILL:([a-z0-9_:-]+)(?:\s+([^\]]*))?\]"`; each match is replaced with `f"📘 Skill '{name}' loaded:\n{result.content}"` or `f"❌ Failed to load skill '{name}': {result.error}"`, with no 5,000-character truncation. The same pattern is added to `operation_patterns` (~line 264) so a skill load counts as an operation and the loop continues. `OPERATION_MARKERS_SECTION` documents both marker forms.

- [ ] **Step 1: Write the failing tests** (reuse `MarkerHarness` from `tests/cli/test_read_only.py`; patch `omnimancer.cli.agent_loop.load_skill`)

- `test_skill_marker_loads_and_replaces`: `[SKILL:demo]` gives `"📘 Skill 'demo' loaded"` in the output; `load_skill` called with `("demo", "", engine, "marker")`.
- `test_skill_marker_with_args`: `[SKILL:superpowers:brainstorming a new cli]` calls it with name `superpowers:brainstorming`, args `a new cli`.
- `test_skill_marker_not_truncated_at_5000`: a 20,000-character load survives.
- `test_skill_marker_failure_message`.
- `test_skill_marker_counts_as_operation`: the continuation check used by `_execute_continuous_workflow` treats a response containing only `[SKILL:demo]` as having operations (assert through the same regex list the loop uses; expose it as a module-level `_OPERATION_PATTERNS` constant if that is the minimal change).
- `test_marker_section_documents_skill`: `"[SKILL:" in OPERATION_MARKERS_SECTION`.

- [ ] **Step 2: Run, expect FAIL**

Run: `pytest tests/cli/test_skill_marker.py -v`

- [ ] **Step 3: Implement**

- [ ] **Step 4: Run, expect PASS**

Run: `pytest tests/cli/test_skill_marker.py tests/cli/test_read_only.py tests/cli/test_continuous_workflow.py tests/cli/test_locate_operation.py -v`

- [ ] **Step 5: Commit**

`git commit -m "feat(skills): load skills from the [SKILL:name] marker" -- omnimancer/cli/agent_loop.py omnimancer/cli/system_prompts.py tests/cli/test_skill_marker.py`

---

### Task 9: Subagents and the headless surface

**Files:**
- Modify: `omnimancer/cli/subagent.py`
- Test: `tests/cli/test_subagent.py`, `tests/cli/test_headless.py`

**Interfaces:**
- Consumes: `render_skills_section`, `discover_skills`, `readable_check_for`, `SKILL_TOOL`.
- Produces: in `SubAgentRunner.run`, when any scoped tool is named `"Skill"`, the first message becomes `definition.prompt + "\n\n" + render_skills_section(catalog, "native") + "\n\n" + task` (section omitted when empty).

- [ ] **Step 1: Write the failing tests**

- `tests/cli/test_subagent.py::test_subagent_with_skill_tool_gets_listing`: `definition.tools = None`, one fixture skill; the first `send_message_with_tools` message contains `"- demo: "`.
- `test_subagent_without_skill_tool_has_no_listing`: `definition.tools = ["Read"]`; no listing, and `Skill` not in the tools passed.
- `tests/cli/test_headless.py::test_headless_model_loads_skill`: a fake tool-calling provider (pattern of the existing headless fakes in that file) returns a `Skill` tool call `{"skill": "demo"}`, then a final text. Patch `omnimancer.cli.tool_handler.load_skill` to return `SkillLoadResult(success=True, content='Skill "demo" loaded ...BODY')` (the gate itself is covered in Task 6). Assert the tool definitions sent to the provider include `Skill`, the tool result fed back contains `BODY`, the first message contains the skills section for a fixture skill tree, and the exit code is 0.

- [ ] **Step 2: Run, expect FAIL**

Run: `pytest tests/cli/test_subagent.py tests/cli/test_headless.py -k skill -v`

- [ ] **Step 3: Implement the subagent listing** (headless needs no product change beyond Tasks 5 and 7; if its test fails, fix the wiring, not the test)

- [ ] **Step 4: Run, expect PASS**

Run: `pytest tests/cli/test_subagent.py tests/cli/test_headless.py -v`

- [ ] **Step 5: Commit**

`git commit -m "feat(skills): give subagents the skills listing and cover headless" -- omnimancer/cli/subagent.py tests/cli/test_subagent.py tests/cli/test_headless.py`

---

### Task 10: `/skills` slash command

**Files:**
- Modify: `omnimancer/cli/commands.py` (`SlashCommand.SKILLS = "/skills"`), `omnimancer/cli/command_dispatch.py` (branch beside `SlashCommand.H2L`, lazy import)
- Create: `omnimancer/cli/skills_command.py`
- Test: `tests/cli/test_skills_command.py`

**Interfaces:**
- Consumes: `discover_skills`, `readable_check_for`, `load_skill`, `Command.create_chat_message`.
- Produces: `async def handle_skills_command(cli: Any, command: Command) -> None`.
  - No args: Rich table with columns Name, Source, Model can load (yes/no), then a "Shadowed" list and a "Problems" list (location and reason) when non-empty. With no skills found, one line naming the six places searched.
  - `<name> [args...]`: `load_skill(name, " ".join(rest), agent_engine, "user")` with `agent_engine = getattr(cli.engine, "agent_engine", None)`; on success `await cli._handle_chat_message(Command.create_chat_message(result.content))`; on failure `cli._show_error(result.error)`; with no agent engine, `_show_error("Agent engine not available; cannot load skills.")`.

- [ ] **Step 1: Write the failing tests**

- `test_parse_skills_command`: `parse_command("/skills")` yields `SlashCommand.SKILLS`.
- `test_list_shows_skills_shadowed_and_problems`: capture the Rich console; output contains each name, `"Shadowed"`, and a problem reason.
- `test_invoke_submits_loaded_skill_as_chat_turn`: patched `load_skill` success; `cli._handle_chat_message` awaited once with a `Command` whose content is the loaded text; `load_skill` called with invocation `"user"` and args `"a b"` for `/skills demo a b`.
- `test_invoke_failure_shows_error`.

- [ ] **Step 2: Run, expect FAIL**

Run: `pytest tests/cli/test_skills_command.py -v`

- [ ] **Step 3: Implement**

- [ ] **Step 4: Run, expect PASS**

Run: `pytest tests/cli/test_skills_command.py tests/cli/test_cli_commands_comprehensive.py tests/cli/test_pt_completion.py -v`

- [ ] **Step 5: Commit**

`git commit -m "feat(skills): add the /skills command to list and invoke skills" -- omnimancer/cli/commands.py omnimancer/cli/command_dispatch.py omnimancer/cli/skills_command.py tests/cli/test_skills_command.py`

---

### Task 11: Documentation, full suite, lint

**Files:**
- Modify: `docs/CODEBASE_MAP.md`, `OMNIMANCER.md`, then copy it over `CLAUDE.md` (gitignored, keep identical)

- [ ] **Step 1: Update the docs**

In OMNIMANCER.md: add `Skill` to the native tool list and the auto-approved list; `[SKILL:name]` to the markers; `/skills` to slash commands; `OMNIMANCER_SKILLS`, `OMNIMANCER_SKILLS_CLAUDE`, `OMNIMANCER_SKILLS_BYTES` to the env vars; a short "Skills" subsection under Architecture naming `core/skills.py`, `core/skill_loader.py`, the source precedence, and the "allowed-tools grants nothing, read-blocked skills are hidden" rules. Inline code and lists only, no fenced blocks. Mirror the module entries in `docs/CODEBASE_MAP.md`. Then copy OMNIMANCER.md to CLAUDE.md.

- [ ] **Step 2: Run the instruction-file guard**

Run: `pytest tests/test_system_prompts.py::TestRepoOmnimancerMd -v`
Expected: PASS.

- [ ] **Step 3: Run the full suite**

Run: `pytest tests/ -v`
Expected: all PASS, or only failures that also fail on `main` (prove it by running the same test on a clean checkout of `main`).

- [ ] **Step 4: Lint, in this order**

Run: `flake8 omnimancer tests --max-line-length=88 --extend-ignore=E203,W503`, then `mypy omnimancer --ignore-missing-imports`, then `isort omnimancer tests scripts`, then `black omnimancer tests scripts`.
Expected: flake8 and mypy clean; keep whatever isort and black change.

- [ ] **Step 5: Coverage check for the new modules**

Run: `pytest tests/core/test_skills_discovery.py tests/core/test_skills_plugins.py tests/core/test_skill_loader.py --cov=omnimancer.core.skills --cov=omnimancer.core.skill_loader --cov-report=term-missing`
Expected: above 80 percent for both modules.

- [ ] **Step 6: Commit**

`git commit -m "docs(skills): document skills support" -- docs/CODEBASE_MAP.md OMNIMANCER.md` plus any files black/isort changed.
