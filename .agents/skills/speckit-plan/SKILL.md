---
name: speckit-plan
description: Create a plan and store it in plan.md.
compatibility: Requires spec-kit project structure with .specify/ directory
metadata:
  author: github-spec-kit
  source: preset:lean
  version: 1.0.0
---

# Speckit Plan Skill

## User Input

```text
$ARGUMENTS
```

## Outline

1. Read `.specify/feature.json` to get the feature directory path.

2. **Load context**: `.specify/memory/constitution.md` and `<feature_directory>/spec.md`.

3. Read relevant `docs/` pages and inspect repository configuration and source before recording project facts.

4. Create `<feature_directory>/plan.md` in Chinese. Cover affected frontend/backend areas, real dependencies, design and data flow, file paths, test isolation, available validation commands, risks, and current-state documentation updates.

5. Do not claim tools or commands are configured unless the repository confirms this. Manage the Python virtual environment with uv and use the current `requirements.txt` dependency list. Do not assume project metadata for `uv sync` is configured.
