---
name: speckit-implement
description: Execute the implementation plan by processing all tasks in tasks.md.
compatibility: Requires spec-kit project structure with .specify/ directory
metadata:
  author: github-spec-kit
  source: preset:lean
  version: 1.0.0
---

# Speckit Implement Skill

## User Input

```text
$ARGUMENTS
```

## Outline

1. Read `.specify/feature.json` to get the feature directory path.

2. **Load context**: `.specify/memory/constitution.md` and `<feature_directory>/spec.md` and `<feature_directory>/plan.md` and `<feature_directory>/tasks.md`.

3. **Execute tasks** in order:
   - Complete each task before moving to the next
   - Mark completed tasks by changing `- [ ]` to `- [x]` in `<feature_directory>/tasks.md`
   - Halt on failure and report the issue

4. **Validate**: Verify all tasks are completed and the implementation matches the spec.

## Project Requirements

- Read `AGENTS.md` and relevant pages linked from `docs/目录.md` before implementing.
- Keep developer communication and new iteration documents in Chinese. Preserve conventional English code identifiers, paths, commands, and protocol fields.
- Write the required isolated unit tests with each new or modified behavior. Never make unit tests depend on databases, Docker, real HTTP/WebSocket requests, or external services. Existing untested code only needs tests when modified.
- TDD is preferred. Tests and implementation may happen together for small or medium changes. For broad or high-risk changes, follow a test-first task order.
- Run only configured and relevant checks. Report test and build results accurately. Report coverage when available without imposing a percentage gate.
- Update the appropriate current-state `docs/` page when behavior, structure, dependencies, setup, or workflow changes. Preserve completed `specs/` history except for minimal correction of a clear error.
- Manage the Python virtual environment with uv. The current dependency list remains `requirements.txt`, so do not assume `uv sync` project metadata is configured.
