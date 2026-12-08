---
name: safe-file-writing
description: |
  Cross-cutting skill that pins down the agent's file-write contract for any
  text-bearing artifact (CSV, Markdown, JSON, TXT, .py with non-ASCII docstrings,
  etc.). Defines (a) when UTF-8 BOM is mandatory (Windows consumers reading the
  file back, e.g. PowerShell Get-Content, Excel, Notepad), (b) when plain
  UTF-8 (no BOM) is required (Unix toolchains, JSON parsers, Python source
  files), (c) the mojibake failure mode that occurs when an LLM tool writes
  Latin-1 supplementary characters via Windows byte APIs, (d) the four
  canonical write recipes (Python `utf-8-sig`, .NET `UTF8Encoding($true)`,
  `printf | Out-File -Encoding utf8`, `iconv`), and (e) a six-character
  mojibake blacklist plus a three-byte BOM sniff for verification. Server-less
  workflow; applies to every text artifact any agent creates inside this
  ecosystem.
version: 0.1.0
kind: workflow
required_skills: [bioai-skill-codegen, bioai-skill-runtime]
---

# Safe File Writing

## Overview

LLM-driven file writers on Windows routinely produce mojibake. Characters such
as `pH = 7.2` with a plus-minus sign, a squared superscript, a degree symbol,
or a Greek letter `zeta` render as a chain of GBK-decoded glyphs when the
writer pipeline encodes the string through a single-byte codepage instead of
preserving the UTF-8 byte sequence. The downstream effect is that PowerShell
`Get-Content`, Excel's CSV import, and Notepad all show garbled text — and
the agent has no idea because its own log line was correct. This skill pins
down the four things every text write must get right: the **encoding**, the
**byte order mark (BOM)**, the **write path** (Python vs .NET vs PowerShell
`Out-File`), and a **post-write verifier**. Server-less workflow; no
endpoints, no gateway — the agent writes files locally and must follow the
recipe in `references/file-encoding.md`.

## Pipeline

`[AGENT] Step 1 Choose encoding profile` → `[CODE] Step 2 Write` → `[CODE] Step 3 Verify`

## Step 1 — Choose encoding profile  [AGENT]

- **Task:** Pick the encoding profile (BOM UTF-8 / plain UTF-8) for the file
  about to be written, based on the consumer that will read it back.
- **Input:** The path of the file to write and (implicitly) the agent's
  knowledge of how the user will read it.
- **Output:** A single decision: `BOM UTF-8` or `plain UTF-8`. No files written.
- **Procedure:** Apply the consumer table in `references/file-encoding.md` §2
  — PowerShell 5.x, Excel, and double-clicked CSV require BOM; Python
  parsers, JSON, .py source, YAML, shell scripts require no BOM. When in
  doubt, prefer `utf-8-sig` (Python strips the BOM transparently for
  parsers that accept it).

## Step 2 — Write  [CODE]

- **Task:** Produce the file on disk using one of the four canonical write
  recipes, with the encoding chosen in Step 1.
- **Input:** File path, content, encoding decision from Step 1.
- **Output:** The file on disk, with the chosen encoding.
- **Procedure:** Apply the recipe that matches the host environment —
  Python `open(..., encoding="utf-8-sig")` if Python is available
  (`references/file-encoding.md` §3.1); else the .NET
  `[System.IO.File]::WriteAllText` overload (§3.2); else PowerShell
  `Out-File -Encoding utf8` (§3.3); else `iconv` from a Unix shell (§3.4).
  Do NOT use a `write`-style tool that opens the file in platform-default
  encoding — that is the entire failure mode this skill prevents.

## Step 3 — Verify  [CODE]

- **Task:** Confirm the write produced the bytes the recipe promised
  (BOM or no-BOM, no mojibake, content round-trips).
- **Input:** The file written in Step 2.
- **Output:** No files written; an in-process assertion or log line stating
  whether the three checks pass.
- **Procedure:** Run the three checks in order — BOM sniff
  (`references/file-encoding.md` §4.1), mojibake blacklist (§4.2),
  round-trip read (§4.3). If any check fails, re-run the write recipe
  from Step 2 (do not patch the mojibake — see `references/file-encoding.md`
  §5).

## When to load this skill

- Before writing any `.csv`, `.tsv`, `.md`, `.txt`, `.json`, `.yaml`, `.toml`
  that contains non-ASCII characters (CJK, math symbols, scientific notation
  glyphs, dashes, Greek letters).
- Before writing extraction tables that aggregate user-facing labels.
- After any tool that reports a successful write but the user reports garbled
  output — re-run with the recipe from Step 2.
- NOT for binary files (`.png`, `.pdf`, `.xlsx`, `.parquet`) — those go through
  their own binary write paths.

## Assumptions (confirm on review; correct by editing this file)

- **Host OS is Windows.** The failure mode is Windows-specific (single-byte
  codepage default in `Out-File`, Excel's CSV import, Notepad auto-detect).
  On Linux/macOS, plain UTF-8 without BOM is safe everywhere; the recipes
  still apply but the BOM prefix is harmless.
- **Default reader is PowerShell + Excel + Notepad.** These three are the
  source of every reported mojibake. If the deployment only consumes files
  through Python (e.g. a downstream pipeline), plain UTF-8 (no BOM) is fine.
- **CSV is the riskiest format.** Excel silently re-encodes CSV on open;
  PowerShell `Import-Csv` silently re-encodes on read; the BOM is the only
  reliable signal that the bytes are UTF-8.
- **JSON / .py stay plain UTF-8 (no BOM).** A BOM in a Python source file
  is a syntax error on some interpreters; a BOM in a JSON file fails every
  strict parser. Do NOT add BOM to these.

## Anti-patterns

- Writing with a `write`-style tool that opens a file in platform-default
  encoding (Windows ANSI / cp936 / cp1252) and trusting it to handle CJK.
- Using PowerShell `Out-File` without `-Encoding utf8` (default is
  Unicode-16-LE in PS 5.x, ASCII in PS 7.x, neither matches what Excel wants).
- Re-encoding mojibake bytes through `iconv -f GBK -t UTF-8` as a "fix" —
  it round-trips the wrong codepage; the original UTF-8 bytes are gone.
- Adding BOM to a `.py` file (Python 3 refuses to compile a source file
  starting with BOM unless invoked with `-c`).
- Stripping BOM with `sed -i '1s/^\xEF\xBB\xBF//'` after writing — this
  re-introduces the original problem. Use `utf-8` (no BOM) writing from the
  start if BOM is not wanted.

## Exit checklist

A write is safe when:

1. The encoding profile in Step 1 was selected by the recipe, not by guessing.
2. The write path in Step 2 produced a file whose first three bytes are either
   `EF BB BF` (BOM UTF-8) or `66 6F 6F` / similar ASCII (plain UTF-8, no BOM).
3. The mojibake blacklist in Step 3 returned zero hits across the file body.
4. The reader used to verify (`Get-Content`, `Import-Csv`, `cat`, `pandas`)
   shows the original characters verbatim.

If any check fails, re-run the write through Step 2; do not attempt a
patch-up re-encode (the bytes are already lost).

## Custom folders

| Folder | Contents |
|--------|----------|
| `references/file-encoding.md` | the canary codepoint set, the consumer table, the four write recipes, and the three-check verifier |

> Read `references/file-encoding.md` for the deep-dive recipes, the canary
> codepoint set, and the recovery procedure when a write has already
> produced mojibake.