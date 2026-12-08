"""Verify all DOIs via CrossRef API and all arXiv IDs via arXiv API (public identifiers only)."""
import csv
import json
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

CSV_PATH = Path("d:/Hoc-Bayesian/DOAN/research/LITERATURE_REVIEW.csv")
OUT_PATH = Path("d:/Hoc-Bayesian/DOAN/scratch/verified_metadata.json")

NEW_IDS = [
    ("2013_MAPF", "10.1016/j.automatica.2013.02.046"),
    ("2021_RPF", "10.1016/j.jfranklin.2021.01.021"),
    ("2024_VBGM", "10.1016/j.sigpro.2023.109271"),
    ("2024_PT7", "10.1016/j.sigpro.2023.109306"),
    ("2024_RAFS", "10.1109/TAES.2024.3405928"),
    ("2026_STVIARKF", "10.1016/j.dsp.2026.106329"),
    ("2026_VBISPF", "10.1016/j.dsp.2026.106531"),
    ("Kalif2026", "arXiv:2612.05173"),
]

def fetch_crossref(doi: str):
    url = f"https://api.crossref.org/works/{doi}"
    req = urllib.request.Request(url, headers={"User-Agent": "BayesianResearchAudit/1.0 (mailto:audit@example.org)"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        msg = json.loads(resp.read().decode("utf-8"))["message"]
    title = (msg.get("title") or [""])[0]
    authors = [f"{a.get('given', '')} {a.get('family', '')}".strip() for a in msg.get("author", [])]
    container = (msg.get("container-title") or [""])[0]
    year = None
    for k in ("published-print", "published-online", "issued"):
        if k in msg and "date-parts" in msg[k]:
            year = msg[k]["date-parts"][0][0]
            break
    return {"source": "crossref", "title": title, "authors": authors, "venue": container, "year": year, "type": msg.get("type")}

def fetch_arxiv(arxiv_ids: list[str]):
    url = f"http://export.arxiv.org/api/query?id_list={','.join(arxiv_ids)}&max_results={len(arxiv_ids)}"
    with urllib.request.urlopen(url, timeout=20) as resp:
        xml_data = resp.read()
    root = ET.fromstring(xml_data)
    ns = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
    out = {}
    for entry in root.findall("a:entry", ns):
        aid = entry.find("a:id", ns).text.split("/abs/")[-1].split("v")[0]
        title = " ".join(entry.find("a:title", ns).text.split())
        authors = [au.find("a:name", ns).text for au in entry.findall("a:author", ns)]
        pub = entry.find("a:published", ns).text[:4]
        jref_el = entry.find("arxiv:journal_ref", ns)
        jref = jref_el.text if jref_el is not None else ""
        out[aid] = {"source": "arxiv", "title": title, "authors": authors, "year": int(pub), "journal_ref": jref}
    return out

rows = list(csv.DictReader(CSV_PATH.open(encoding="utf-8")))
items = [(r["id"], r["identifier"]) for r in rows] + NEW_IDS

verified = {}
arxiv_batch = [ident.replace("arXiv:", "") for _, ident in items if ident.startswith("arXiv:")]
arxiv_map = {}
if arxiv_batch:
    try:
        arxiv_map = fetch_arxiv(arxiv_batch)
    except Exception as e:
        print("arXiv batch error:", e)

for pid, ident in items:
    if ident.startswith("10."):
        try:
            verified[pid] = fetch_crossref(ident)
            print(f"[OK-CR] {pid:15s} | {verified[pid]['year']} | {verified[pid]['title'][:65]}")
        except Exception as e:
            verified[pid] = {"source": "error", "error": str(e)}
            print(f"[ERR-CR] {pid:15s} | {ident} -> {e}")
        time.sleep(0.1)
    elif ident.startswith("arXiv:"):
        aid = ident.replace("arXiv:", "")
        if aid in arxiv_map:
            verified[pid] = arxiv_map[aid]
            print(f"[OK-AX] {pid:15s} | {verified[pid]['year']} | {verified[pid]['title'][:65]}")
        else:
            verified[pid] = {"source": "arxiv_missing", "id": aid}
            print(f"[MISS-AX] {pid:15s} | {aid}")
    else:
        verified[pid] = {"source": "non_doi_id", "identifier": ident}
        print(f"[SKIP] {pid:15s} | {ident}")

OUT_PATH.write_text(json.dumps(verified, indent=2, ensure_ascii=False), encoding="utf-8")
print("Saved verified metadata to", OUT_PATH)
