---
name: safe-file-writing/file-encoding
description: |
  Encoding profile selection, write recipes, and post-write verification for
  every text-bearing artifact. Single source of truth on BOM / no-BOM,
  mojibake detection, and the four canonical write paths. Read this when
  writing any CSV / Markdown / JSON / Python source containing non-ASCII
  characters.
required_skills: [bioai-skill-codegen, bioai-skill-runtime]
---

# File Encoding — the agent's write contract

## 1. Background — why this matters

LLM agents write files through a toolchain that often ends in a Windows byte
API. The default `open(path, 'w')` on Windows uses the **active code page**
(cp936 / cp1252 / cp949 / ...), which is a single-byte codepage and **cannot
represent characters outside its repertoire**. When the tool sees a string
such as `pH = 7.2 plus-or-minus 0.1` (the canonical example) and tries to
write it, it either replaces unrepresentable characters with `?`, transcodes
to a lossy mapping, or — worst of all — re-interprets the UTF-8 byte
sequence as a Windows code-page byte sequence and saves GBK bytes that look
like mojibake when later read as UTF-8.

The most diagnostic single symptom is the following chain, observed on a
Windows 11 host with PowerShell default encoding. The "source" column is
the original UTF-8 codepoint the agent intended to write; the "GBK-decoded
mojibake" column is what shows up in the user's reader when the writer
toolchain transcoded through a single-byte codepage. The codepoint column is
the Unicode scalar value of the mojibake glyph (not of the source).

| Source char | GBK-decoded mojibake | codepoint |
|---|---|---|
| plus-or-minus `+-` (U+00B1) | CJK glyph A | U+5364 |
| superscript 2 (U+00B2) | CJK glyph B | U+6402 |
| degree sign (U+00B0) | CJK glyph C | U+63B3 |
| micro sign (U+03BC) | CJK glyph D | U+6E2D |
| section sign (U+00A7) | CJK glyph E | U+5473 |
| multiplication sign (U+00D7) | CJK glyph F | U+4F2A |
| Greek zeta (U+03B6) | CJK glyph G | U+8796 |

These seven codepoints (the GBK-decoded mojibake column) are the **canary** —
if a file body contains any of them after a write, the write was lossy. The
**source characters** (left column) are all standard scientific typesetting
glyphs the agent is likely to emit; the **GBK glyphs** (middle column) are
what Windows users see instead. The exact GBK glyphs are environment-
specific (they depend on the Windows code page); only the codepoints are
universal. Verification code uses the codepoint set, never the glyphs, so
the rule is portable across Windows hosts.

## 2. Encoding profile — pick one before writing

The default reader determines the encoding profile. **Pick before writing;
do not write first and patch afterwards.**

| Consumer of the file | Encoding | BOM | Reason |
|---|---|---|---|
| PowerShell `Get-Content` (Win PS 5.x) | UTF-8 | **yes** | PS 5.x reads `Out-File` default as cp1252; only BOM signals UTF-8 |
| PowerShell `Get-Content` (PS 7.x) | UTF-8 | optional | PS 7.x reads UTF-8 with or without BOM |
| Excel "Import Text" or double-click CSV | UTF-8 | **yes** | Excel ignores the codepage hint and trusts the BOM |
| Notepad (Win 11) | UTF-8 | optional | Detects BOM if present; detects UTF-8 if not |
| Python `pandas.read_csv` | UTF-8 | **no** | `utf-8-sig` strips the BOM transparently; `utf-8` reads it as the literal char `\ufeff` in the first column header |
| Python `json.loads` | UTF-8 | **no** | BOM is a parse error in strict JSON parsers |
| Python `import` / `.py` source | UTF-8 | **no** | BOM is a syntax error in Python 3 source |
| YAML parsers (ruamel, PyYAML) | UTF-8 | **no** | Most strict YAML parsers reject BOM |
| Unix shell (`cat`, `grep`, `awk`) | UTF-8 | **no** | BOM in a script header breaks `#!/bin/bash` |
| `git diff` / `git log` | UTF-8 | **no** | A BOM-prefixed line is displayed as `<U+FEFF>` |

**Rule of thumb:**

- **CSV / TSV / Markdown read by a human on Windows → BOM.**
- **JSON / .py / YAML / shell scripts / anything machine-parsed → no BOM.**
- **When in doubt → `utf-8-sig`.** Python strips the BOM transparently for
  parsers that accept it (`pandas`, `csv.DictReader`), so it never hurts
  readers and saves Windows users from mojibake.

## 3. Write recipes — pick by environment

The four recipes below all produce identical UTF-8 bytes. Use the one that
matches the host environment, NOT the one that is "closest" — wrong-path
writes are the entire problem.

### 3.1 Python (preferred — survives all four failure modes)

```python
# BOM UTF-8 (CSV / Markdown / TXT / YAML-readable-by-Python)
with open(path, "w", encoding="utf-8-sig", newline="") as f:
    f.write(content)

# Plain UTF-8 (JSON / .py / shell / strict YAML)
with open(path, "w", encoding="utf-8") as f:
    f.write(content)
```

`utf-8-sig` writes `EF BB BF` then the UTF-8 bytes. `utf-8` writes only the
UTF-8 bytes. Both handle every Unicode codepoint, including the supplementary
planes, surrogate pairs, and right-to-left marks.

For one-shot writes, the `Path.write_text` shortcut is equivalent:

```python
from pathlib import Path
Path(path).write_text(content, encoding="utf-8-sig")
```

### 3.2 PowerShell .NET API (when Python is unavailable)

```powershell
$utf8Bom = New-Object System.Text.UTF8Encoding $true   # $true -> emit BOM
[System.IO.File]::WriteAllText($path, $content, $utf8Bom)

# Plain UTF-8, no BOM:
$utf8NoBom = New-Object System.Text.UTF8Encoding $false
[System.IO.File]::WriteAllText($path, $content, $utf8NoBom)
```

The `$true` / `$false` argument to `UTF8Encoding` controls the BOM. Both
overloads are byte-identical to the Python recipes above.

### 3.3 PowerShell `Out-File` (avoid unless necessary)

```powershell
$content | Out-File -FilePath $path -Encoding utf8      # PS 5.x: UTF-8 with BOM
```

PowerShell 5.x's `-Encoding utf8` writes BOM UTF-8. PowerShell 7.x's default
encoding is utf8NoBOM. **Do not use `>` redirection** — it picks an
encoding based on `$OutputEncoding` and is rarely what you want.

### 3.4 iconv (Unix / WSL / Git Bash)

```bash
printf '%s' "$content" | iconv -t UTF-8 > "$path"          # plain UTF-8
printf '\xEF\xBB\xBF' > "$path"; printf '%s' "$content" >> "$path"   # BOM + UTF-8
```

The two-step pipe for the BOM variant is deliberate — `iconv` does not have a
BOM flag, so the BOM bytes must be written separately.

## 4. Verification — three checks, in this order

A write is safe when **all three** checks pass. If any fails, re-run the
write recipe (do not patch the mojibake — see §5).

### 4.1 BOM sniff (PowerShell)

```powershell
$bytes = [System.IO.File]::ReadAllBytes($path)
$hasBom = $bytes.Length -ge 3 -and $bytes[0] -eq 0xEF -and $bytes[1] -eq 0xBB -and $bytes[2] -eq 0xBF
"BOM: $hasBom"
```

Expected:
- CSV/Markdown read by Windows tools: `$hasBom` is `True`, bytes `EF BB BF`.
- JSON / .py / shell: `$hasBom` is `False`.

### 4.2 Mojibake blacklist (Python)

```python
# Canary codepoint set — see section 1. These are the GBK-decoded glyph
# codepoints (the "mojibake" in Windows readers), NOT the source characters.
MOJIBAKE_CODEPOINTS = {0x5364, 0x6402, 0x63B3, 0x6E2D, 0x5473, 0x4F2A, 0x8796}

with open(path, encoding="utf-8") as f:
    text = f.read()
hits = [c for c in text if ord(c) in MOJIBAKE_CODEPOINTS]
print(f"mojibake hits: {len(hits)}")
```

Expected: `mojibake hits: 0`.

The seven codepoints are the canary — they appear only when a Windows
code-page transcoding has corrupted a UTF-8 sequence. Other corruption
modes exist (e.g. cp1252 re-mapping of Latin-1 punctuation into
unintended glyphs) but the seven-codepoint set above covers the vast
majority of LLM-tool write failures.

### 4.3 Round-trip read (Python)

```python
with open(path, encoding="utf-8-sig") as f:
    raw = f.read()
assert raw == content, "round-trip mismatch"
```

A round-trip mismatch indicates the writer did not preserve bytes. Re-run
the recipe in §3.

## 5. Recovery — when the file is already mojibake'd

**Do not patch.** The original UTF-8 bytes are gone; the file body is now
GBK-encoded mojibake. The only correct recovery is to **re-issue the write
with the right recipe** — i.e. fetch the original content again from the
source (the agent's prompt, the spec file, the upstream tool's stdout) and
re-save through §3.

`iconv -f GBK -t UTF-8` round-trips the wrong codepage: it converts GBK
bytes back to whatever GBK thought they meant, which is the wrong
character, not the original UTF-8. This is a common anti-pattern; do not
use it.

The right time to discover the mojibake is **before** declaring the write
complete — i.e. always run §4.1, §4.2, and §4.3 immediately after the
write. If the file has already been delivered to the user, re-write it
from source and tell the user "previous version was mojibake'd, here is
the correct version".

## 6. End-to-end example

A common case: agent writes a CSV containing a pH measurement with a
plus-or-minus glyph to `papers/foo/data.csv` and a sibling `README.md`.

```python
# _write_outputs.py — agent's glue script
CSV_PATH = "papers/foo/data.csv"
README_PATH = "papers/foo/README.md"
# Use the literal source character set from section 1: plus-or-minus.
csv_body = "system,pH\nBSA,7.5 +- 0.1\n"
readme_body = "# foo\n\nThe BSA sample was held at pH = 7.5 +- 0.1.\n"

# Step 1: pick profile. Consumer = PowerShell + Excel. Profile = BOM UTF-8.
# Step 2: write through Python (recipe 3.1).
with open(CSV_PATH, "w", encoding="utf-8-sig", newline="") as f:
    f.write(csv_body)
with open(README_PATH, "w", encoding="utf-8-sig") as f:
    f.write(readme_body)

# Step 3: verify (section 4).
with open(CSV_PATH, "rb") as f:
    raw = f.read()
assert raw[:3] == b"\xef\xbb\xbf", "missing BOM"

MOJIBAKE = {0x5364, 0x6402, 0x63B3, 0x6E2D, 0x5473, 0x4F2A, 0x8796}
with open(CSV_PATH, encoding="utf-8") as f:
    text = f.read()
assert not any(ord(c) in MOJIBAKE for c in text), "mojibake detected"
```

If both assertions pass, the write is safe and the file will display
correctly in PowerShell `Get-Content`, Excel's CSV import, and Notepad.

In the example above the body uses the ASCII fallback `+-` so the test code
itself is byte-identical regardless of the host's display fonts. In a real
write the agent's prompt contains the actual `±` (U+00B1) glyph; the recipe
preserves that codepoint through §3.1's `utf-8-sig` and the assertions pass
because the file body contains U+00B1, not the mojibake codepoints in
`MOJIBAKE`.

## 7. When the agent has no control over the writer

Some upstream tools (PDF exporters, drawio file writes, browser-based
download flows) write files in an encoding the agent cannot choose. When
that happens, the file is whatever the tool produces — the agent's job
is to **not promise encoding guarantees** about the file and to add a
verification step that catches whatever the tool did wrong, then to
re-save through §3 if the tool's output is unsafe.

The verification pattern is the same; the recovery is to copy the bytes
through Python:

```python
# Re-save an arbitrary file through the safe recipe, preserving bytes.
with open(path, "rb") as f:
    raw = f.read()
text = raw.decode("utf-8")          # may raise; that's the signal
with open(path, "w", encoding="utf-8-sig") as f:
    f.write(text)
```

If `decode` raises, the upstream bytes are not UTF-8; the recovery is to
fix the upstream tool, not to patch the file.
