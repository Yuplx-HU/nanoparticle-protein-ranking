---
name: bioai-skill-runtime
description: |
  System-level specification for agents operating in the bioai-lab-skills
  ecosystem: what a skill is, how tools and workflows differ, how to call a
  tool endpoint under either deployment surface (MCP or HTTP), the three node
  types (CODE / AGENT / HUMAN) that govern every workflow, and how compute is
  divided between services and thin local glue scripts.
version: 0.3.0
kind: meta
---

# BioAI Lab Skills — Runtime Specification

This is the system-level reference every agent MUST load before using any skill
in this ecosystem. It defines the structural rules, the service interface, and
the decision taxonomy that keeps workflows correct and safe.

---

## 1. Skill anatomy

A skill is **any directory whose root contains `SKILL.md`** — that file is the
canonical marker. The skill folder may also contain `references/`, `data/`,or
other supporting material.

Internal cross-references within a skill are **relative to the skill folder
root**. From `SKILL.md`, a reference to `references/foo.md` means the file at
`<skill>/references/foo.md`. Never reference another skill's internal files
this way — cross-skill handoff uses output file paths documented in each skill's
own `## Output` section.

---

## 2. Tool vs. Workflow

Every skill is exactly one of two kinds:

### Tool (`kind: tool`)

A tool skill guides the agent through a **single, atomic task** and delivers a
concrete result. Examples: parse a PDF, impute missing values, train one model,
generate a correlation plot.

- Tools are **mutually independent** — one tool never calls, imports, or
  depends on another tool's code.
- A tool may expose endpoints (via `server.py`) or be agent-side logic only.
  When endpoints exist, the gateway serves them (§3).

### Workflow (`kind: workflow`)

A workflow skill **orchestrates** multiple tools into a coherent pipeline. It
tells the agent which tools to call, in what order, and with what decisions
between them.

- Workflows are server-less (no `server.py`). They contain only documentation.
- Workflows chain tools and may also chain other workflows.
- **Data alignment between tools is the workflow's responsibility.** When the
  output format of tool A does not exactly match the input format tool B
  expects, the workflow instructs the agent to align the data — this may
  involve selecting columns, renaming fields, or running a short alignment
  script. The workflow may delegate alignment to a CODE node.

---

## 3. Calling a tool endpoint

Tool and workflow documents name endpoints by **identifier only** —
`preview_table`, `imp_impute_knn`, `fs_lasso`. Examples are written as function
calls:

```
preview_table(data_path="<path>/raw.csv", n_preview=5)
```

That notation is deliberately transport-neutral: it states the endpoint and its
named parameters, nothing about how the bytes travel. The agent resolves it at
call time against whichever surface the deployment exposes.

| Surface | How the agent issues the call | Parameters |
|---|---|---|
| MCP | invoke the endpoint as an MCP tool of the `bioai-lab-skills` server | named arguments, exactly as written in the example |
| HTTP | send the request to that endpoint's route on the gateway | JSON body or query string; keys are the same names |

Both surfaces are backed by the same handler, so behaviour, defaults, and return
values are identical. Values map directly: `True` → JSON `true`, a dict stays a
JSON object, a comma-joined string stays a string. If both surfaces are
available, prefer MCP.

**No document outside this file may mention a host, a port, a URL, or an HTTP
verb.** Deployment is the user's choice; a tool or workflow document that
hard-codes one surface is wrong for every other deployment.

### The agent never runs the service

Starting, stopping, and restarting the service is the **user's** responsibility.
The agent MUST NOT launch it, kill it, or otherwise change its process state —
not to recover from a failed call, and not to make a code change take effect.

When an endpoint is unreachable, or a change has not taken effect:

1. Report the endpoint called, the parameters sent, and what came back.
2. State that the service must be started or restarted by the user.
3. Stop and wait. Do NOT re-implement the endpoint locally as a workaround
   (§5) — a local reimplementation silently diverges from the service.

---

## 4. Workflow node types

Every node in a workflow's stage flowchart is tagged with exactly one of three
types. The agent MUST follow the node order and type contract strictly.

### `[CODE]` — Tool processing

A CODE node is **deterministic and mechanical**. Same input always produces the
same output. The agent invokes a tool endpoint or runs a short script and
collects the result. Examples: run an imputation endpoint, generate a
correlation matrix, split data into train/test sets.

### `[AGENT]` — Agent decision

An AGENT node is a judgment call the agent makes **without blocking for human
input**. It is used for decisions where:

- The cost of a wrong answer is low (can be redone quickly).
- The risk of downstream corruption is minimal.
- Letting the agent decide spares the human from repetitive, low-stakes choices.

Examples: whether to sample a large file or read it whole, which columns are
categorical, rough feature screening (drop obviously redundant columns), which
visualization endpoint best answers a question.

### `[HUMAN]` — Human intervention

A HUMAN node is a **gated checkpoint** — a decision where a wrong answer would
cause **high-cost or high-risk** downstream damage. The agent must stop, present
options with analysis, and wait for explicit human approval before continuing.

The litmus test: *If getting this wrong would silently corrupt everything that
follows, it is a HUMAN gate.*

The canonical example is feature-set sign-off before model training. If a
leaked column (e.g. a thermodynamic quantity that algebraically derives from the
target) survives into the feature matrix, every trained model is invalid — hours
of compute wasted, conclusions untrustworthy. The agent cannot know the physics
behind every column; the human must inspect and approve.

### Hard rule

**Every HUMAN node MUST be preceded by an AGENT recommendation.** Before asking
the human to decide, the agent must analyze the situation, propose concrete
options with pros and cons, and state which option it recommends and why. The
human is the decider; the agent is the advisor.

---

## 5. Services do the heavy lifting; local scripts are thin glue

Any computation a tool endpoint already provides MUST be obtained by calling
that endpoint (§3). Do NOT re-implement an endpoint locally, and do NOT wrap one
in a local script — record the exact call (endpoint name + parameters) so the
run stays reproducible, then re-issue it.

Write a local script only for work no endpoint covers: typically aligning data
between two tools, or merging results the services return separately. When one
is needed:

- Keep it to 20–60 lines of thin glue — no argparse, no heavy docstring header,
  no archive/versioning ceremony.
- Run one-off inspections as `python -c` or a heredoc, never as a saved file.
- Store it alongside the run's outputs, not inside the skill folder.

This rule is ecosystem-wide. A workflow skill references it; it never restates
or forks it.

### 5.1 File writes by local scripts MUST follow `safe-file-writing`

Every text-bearing file a thin glue script writes — CSV, Markdown, JSON,
YAML, TXT, .py with non-ASCII docstrings — must be written through the
recipe in the `safe-file-writing` skill. That skill defines the encoding
profile (BOM UTF-8 vs plain UTF-8), the four canonical write paths
(Python `utf-8-sig`, .NET `UTF8Encoding($true)`, PowerShell
`Out-File -Encoding utf8`, `iconv`), the canary codepoint set that detects
mojibake, and the three-check post-write verifier. The agent MUST load
`safe-file-writing` before writing any text file. The canonical pattern is
`open(path, "w", encoding="utf-8-sig", newline="")` for CSV / Markdown and
`open(path, "w", encoding="utf-8")` for JSON / .py / shell.
