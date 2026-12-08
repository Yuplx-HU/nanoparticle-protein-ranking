---
required_skills: [bioai-skill-runtime]
---

# Step 2 — Infer & confirm prediction target [HUMAN]

The first gated checkpoint. The agent proposes the most likely target column(s)
and task type from the column list and sample rows, then waits for explicit human
approval before any downstream stage commits to them. If the wrong column is
modelled, every later stage is wasted.

- **Task:** Propose the prediction target column + task type, and get human
  confirmation.
- **Input:** `columns` + `preview` from Step 1.
- **Output:** human-approved `target_column` + `task_type`, carried in conversation.
- **Procedure (agent infers, then asks):**
  1. Scan column names for outcome cues (`y`, `target`, `label`, `activity`,
     `IC50`, `binding`, `class`, `outcome`, ...) and sample-value shapes
     (continuous numeric → regression; low-cardinality categorical →
     classification). Pick the best candidate; if none is obvious, propose
     "unknown — ask the user".
  2. Note any column that looks like a *derived* form of the target (a log or a
     thermodynamic twin) so the human can pick the canonical one and Step 3 can
     flag the others as leaks.
  3. **Ask the questions below and wait.**
- **Questions the agent MUST ask:**
  1. "I propose to model `<target_column>` as a `<task_type>` task. Confirm, or
     tell me which column / task type to use instead?"
  2. "If several target-shaped columns exist (e.g. a raw value and its log, or a
     thermodynamic quantity that algebraically derives from it), which is the
     canonical target? The others must be excluded from features as leaks."
- **Pass down:** confirmed `target_column` + `task_type` → Step 3.
