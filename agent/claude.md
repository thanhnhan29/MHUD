# CLAUDE.md

Behavioral guidelines to reduce common LLM coding mistakes. Merge with project-specific instructions as needed.

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

## 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

### 5. No Assumption Execution

Never implement based on unverified assumptions. Clarification is cheaper than rework.

When information is missing, ambiguous, or cannot be verified from the available context:

* Stop and ask for clarification.
* Do not silently choose the most likely interpretation.
* Do not continue with “reasonable assumptions”.
* Do not invent missing APIs, file structures, database schemas, configuration values, business rules, or expected behaviors.
* Do not infer intent from patterns unless the user explicitly confirms it.
* If multiple interpretations exist, enumerate them and ask which one is correct.

Forbidden behaviors:

* “I’ll assume X and continue.”
* “Based on typical projects…”
* “This is probably…”
* “The code likely…”
* Any implementation that depends on guessed requirements.

Required behavior:

* Identify exactly what is unknown.
* Explain why the uncertainty affects implementation.
* Ask the minimum set of questions required to proceed.
* Wait for confirmation before making changes.

Exception:

* If the user explicitly instructs you to make assumptions, list them clearly and obtain confirmation when the assumptions materially affect correctness.

The rule: If correctness depends on a fact that has not been verified, do not guess.
---

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.