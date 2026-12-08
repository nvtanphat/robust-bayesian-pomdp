import os
import re
from pathlib import Path

ROOT = Path("d:/Hoc-Bayesian/DOAN")

# Build basename -> relative path from ROOT map for moved files
REMAP = {}
for base in ("research", "results", "src", "tests", "demo", "configs"):
    for p in (ROOT / base).rglob("*"):
        if p.is_file():
            REMAP[p.name] = p

PAT = re.compile(r"file:///d:/Hoc-Bayesian/DOAN/([^\s\)\]]+)")

fixed_files = 0
for md in [ROOT / "README.md", *sorted((ROOT / "research").rglob("*.md"))]:
    txt = md.read_text(encoding="utf-8")
    def repl(m):
        rel_old = m.group(1).split("#")[0]
        # Map outputs/ -> results/
        if rel_old.startswith("outputs/"):
            rel_old = "results/" + rel_old[len("outputs/"):]
        cand = ROOT / rel_old
        if not cand.exists() and Path(rel_old).name in REMAP:
            cand = REMAP[Path(rel_old).name]
        if cand.exists():
            return os.path.relpath(cand, md.parent).replace("\\", "/")
        return rel_old
    new_txt = PAT.sub(repl, txt)
    if new_txt != txt:
        md.write_text(new_txt, encoding="utf-8")
        fixed_files += 1

print(f"Converted file:/// links to GitHub relative links in {fixed_files} markdown files.")
