"""
Set one YAML field in many digitizing YAMLs at once, templates included, so a
fact you read once in a paper (for example "the quoted intensity is the sum of
both beams") is typed once.

    python scripts/set_field.py "gleeson2011_*" intensity_definition total
    python scripts/set_field.py "gleeson2011_growth_*" y_multiplier 1.0e-3

The pattern matches file names (without .yaml) in data/literature/ and
data/literature/templates/. Only the named key changes; comments and every
other line stay as they are. The file is re-read as YAML afterwards and left
untouched if the result would not parse. Prints every file it changed.
"""
from __future__ import annotations

import fnmatch
import os
import re
import sys

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402

LIT = os.path.join(paths.data_root(), "literature")


def set_key(text: str, key: str, value: str) -> str | None:
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        if re.match(rf"^{re.escape(key)}\s*:", ln):
            j = i + 1
            while j < len(lines) and lines[j].startswith((" ", "\t")) and lines[j].strip():
                j += 1                                   # continuation of a wrapped value
            lines[i:j] = [f"{key}: {value}"]
            return "\n".join(lines)
    return None


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 3:
        print(__doc__)
        return 1
    pattern, key, value = argv
    changed = 0
    for d in (LIT, os.path.join(LIT, "templates")):
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".yaml") or not fnmatch.fnmatch(fn[:-5], pattern):
                continue
            path = os.path.join(d, fn)
            old = open(path, encoding="utf-8").read()
            new = set_key(old, key, value)
            if new is None or new == old:
                continue
            try:
                yaml.safe_load(new)
            except yaml.YAMLError as e:
                print(f"skip {fn}: result would not parse ({e})")
                continue
            open(path, "w", encoding="utf-8").write(new)
            changed += 1
            print(f"set {key}: {value}  in {os.path.relpath(path, LIT)}")
    print(f"{changed} file(s) changed")
    return 0 if changed else 1


if __name__ == "__main__":
    sys.exit(main())
