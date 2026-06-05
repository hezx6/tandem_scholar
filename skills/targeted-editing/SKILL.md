---
name: targeted-editing
description: >
  Efficiently review or modify manuscript sections without full-file reads.
  Relies on Manuscript Memory for line-level section index.
---
instructions: |
  ## When to use
  - User asks to check, revise, or rewrite a specific section (e.g., abstract, introduction).
  - User wants to recompile after a small change.

  ## Prerequisites
  - The system prompt must contain a `## Manuscript Memory` block with up-to-date line numbers per section.
  - If absent or stale, call `refresh_memory` first.

  ## Workflow
  1. **Find section** in Manuscript Memory (note the line range).
  2. **Read only that range** using the tool that supports line offsets (e.g., `sed`, or `read_file` with `start_line`/`end_line`).
  3. **If editing**, modify using `edit_file` / `replace`.
  4. **Verify** with `compile_latex`.
  5. **Cache the section content** in a `note` so later steps in the same conversation don’t re-read it (unless the file changes).

  ## Rules
  - Never read the whole file unless explicitly asked to.
  - If reading fails to show expected header, treat memory as stale.
  - For bibliography checks, consult the `### Bibliography` part of memory.