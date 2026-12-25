---
name: speckit-specify
description: Create a specification and store it in spec.md.
compatibility: Requires spec-kit project structure with .specify/ directory
metadata:
  author: github-spec-kit
  source: preset:lean
  version: 1.0.0
---

# Speckit Specify Skill

## User Input

```text
$ARGUMENTS
```

## Outline

1. Read `AGENTS.md` and `.specify/memory/constitution.md`.

2. Create the next sequential feature directory under `specs/` using `.specify/scripts/powershell/create-new-feature.ps1 -Json -ShortName <short-name> <feature-description>`. Parse its result and use the generated directory. Do not ask the user to choose a routine directory name.

3. Create `<feature_directory>/spec.md` in Chinese. Include background, scope, user scenarios, testable acceptance criteria, functional requirements, success criteria, assumptions, and dependencies. Keep code paths, commands, protocol fields, and common technical terms in their conventional form.

4. Clarify consequential unresolved decisions. For other gaps, make a reasonable assumption and record it in the spec.

5. Keep the iteration focused. Do not present unverified assumptions as current project facts.
