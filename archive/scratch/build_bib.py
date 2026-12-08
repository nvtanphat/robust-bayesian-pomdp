import csv
from pathlib import Path

csv_path = Path("d:/Hoc-Bayesian/DOAN/research/LITERATURE_REVIEW.csv")
bib_path = Path("d:/Hoc-Bayesian/DOAN/research/REFERENCES.bib")

rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
entries = []
for r in rows:
    venue = r["venue"]
    ident = r["identifier"]
    is_conf = any(k in venue for k in ["NeurIPS", "ICML", "ICLR", "IJCAI", "CoRL", "RSS", "ICAPS", "IROS", "JACC", "Joint Automatic Control", "PESGM", "MLSP", "ICASSP"])
    etype = "inproceedings" if is_conf else ("phdthesis" if "Thesis" in venue else "article")
    lines = [f"@{etype}{{{r['id']},"]
    lines.append(f"  title = {{{r['title']}}},")
    lines.append(f"  author = {{{r['authors']}}},")
    lines.append(f"  year = {{{r['year']}}},")
    if etype == "inproceedings":
        lines.append(f"  booktitle = {{{venue}}},")
    elif etype == "phdthesis":
        lines.append(f"  school = {{Queen Mary University of London}},")
    else:
        lines.append(f"  journal = {{{venue}}},")
    if ident.startswith("10."):
        lines.append(f"  doi = {{{ident}}},")
    elif ident.startswith("arXiv:"):
        lines.append(f"  eprint = {{{ident.replace('arXiv:', '')}}},")
        lines.append("  archivePrefix = {arXiv},")
    if r["source_code"] not in ("N/A", "Not Reported", "Not Verified", ""):
        lines.append(f"  url = {{{r['source_code']}}},")
    lines.append("}")
    entries.append("\n".join(lines))

bib_path.write_text("\n\n".join(entries) + "\n", encoding="utf-8")
print(f"Wrote {len(entries)} BibTeX entries to {bib_path}")
