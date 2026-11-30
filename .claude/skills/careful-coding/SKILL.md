---
name: careful-coding
description: Guardrails against common AI coding pitfalls (speculative bloat, silent assumptions, drive-by refactoring, unverified claims). Distilled from Andrej Karpathy's LLM coding guidelines.
---

# Careful Coding Skill

1. **State assumptions out loud.** Never guess ambiguous units, coordinate frames, or tolerances silently.
2. **Keep code minimal.** Write the smallest clear function that solves the real problem. No speculative abstractions, wrapper classes, or unused config flags.
3. **Make surgical edits.** Touch only the files required by the task. Do not reformat unrelated code.
4. **Avoid standard Python pitfalls.** No bare `except:`, no mutable default arguments, no hardcoded machine-specific paths, and no silent NaN suppression.
5. **Verify before claiming done.** Every physics claim and ML invariance (such as SO(3) rotation invariance) gets a numerical test in `tests/`.
