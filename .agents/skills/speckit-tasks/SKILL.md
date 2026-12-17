---
name: speckit-tasks
description: Create the tasks needed for implementation and store them in tasks.md.
compatibility: Requires spec-kit project structure with .specify/ directory
metadata:
  author: github-spec-kit
  source: preset:lean
  version: 1.0.0
---

# Speckit Tasks Skill

## User Input

```text
$ARGUMENTS
```

## Outline

1. Read `.specify/feature.json` to get the feature directory path.

2. **Load context**: `.specify/memory/constitution.md` and `<feature_directory>/spec.md` and `<feature_directory>/plan.md`.

3. Create dependency-ordered implementation tasks in `<feature_directory>/tasks.md`, in Chinese. Use unique checklist IDs, connect tasks to requirements or user scenarios, and include real file paths or code boundaries.

4. Every increment of business behavior must include a corresponding isolated unit-test task. Tests must not depend on a database, Docker, real requests, network services, or external environment. Add tests for old code only when that code is modified.

5. TDD is preferred. Tests and implementation may be completed together for small or medium work. For large or complex changes, arrange test design and implementation in an appropriate order.

6. Treat coverage as a reported output, not a threshold. Include documentation updates and only validation commands that exist or are explicitly configured as tasks.
