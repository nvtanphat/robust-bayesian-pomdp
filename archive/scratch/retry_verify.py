"""Retry 429 CrossRef DOIs and arXiv batches cleanly."""
import json
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

META_PATH = Path("d:/Hoc-Bayesian/DOAN/scratch/verified_metadata.json")
verified = json.loads(META_PATH.read_text(encoding="utf-8"))

RETRY_DOIS = [
    ("Bissiri2016", "10.1111/rssb.12158"),
    ("Grunwald2017", "10.1214/17-BA1085"),
    ("Jewson2018", "10.3390/e20060442"),
    ("Lyddon2019", "10.1093/biomet/asz006"),
    ("Syring2019", "10.1093/biomet/asy054"),
    ("DelMoral2006", "10.1111/j.1467-9868.2006.00553.x"),
    ("Sage1969", "10.1109/TAC.1969.1099181"),
    ("Ting2007", "10.1109/IROS.2007.4399166"),
    ("Platt2010", "10.15607/RSS.2010.VI.037"),
]

for pid, doi in RETRY_DOIS:
    try:
        url = f"https://api.crossref.org/works/{doi}"
        req = urllib.request.Request(url, headers={"User-Agent": "BayesianResearchAudit/1.0 (mailto:audit@example.org)"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            msg = json.loads(resp.read().decode("utf-8"))["message"]
        title = (msg.get("title") or [""])[0]
        authors = [f"{a.get('given', '')} {a.get('family', '')}".strip() for a in msg.get("author", [])]
        container = (msg.get("container-title") or [""])[0]
        year = None
        for k in ("published-print", "published-online", "issued"):
            if k in msg and "date-parts" in msg[k]:
                year = msg[k]["date-parts"][0][0]
                break
        verified[pid] = {"source": "crossref", "title": title, "authors": authors, "venue": container, "year": year, "type": msg.get("type")}
        print(f"[OK-CR] {pid:15s} | {year} | {title[:65]}")
    except Exception as e:
        print(f"[ERR-CR] {pid:15s} | {doi} -> {e}")
    time.sleep(0.9)

ARXIV_BATCHES = [
    [("Knoblauch2022", "1904.02063"), ("Matsubara2022", "2104.01259"), ("Boustati2020", "2002.09998"), ("DuranMartin2024", "2405.05646"), ("DuranMartin2025", "2505.07267"), ("Altamirano2023", "2302.04759"), ("Roth2017", "1703.02428"), ("Abdulsamad2025", "2505.16732")],
    [("Tan2026", "2610.27575"), ("Igl2018", "1806.02426"), ("Lee2020", "1907.00953"), ("Wang2020", "1909.13003"), ("Karkus2018", "1805.08975"), ("Karkus2017", "1703.06692"), ("Jonschkowski2018", "1805.11122"), ("Kalif2026", "2612.05173")],
]

ns = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
for batch in ARXIV_BATCHES:
    ids = [aid for _, aid in batch]
    try:
        url = f"https://export.arxiv.org/api/query?id_list={','.join(ids)}&max_results={len(ids)}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=45) as resp:
            root = ET.fromstring(resp.read())
        by_id = {}
        for entry in root.findall("a:entry", ns):
            aid = entry.find("a:id", ns).text.split("/abs/")[-1].split("v")[0]
            title = " ".join(entry.find("a:title", ns).text.split())
            authors = [au.find("a:name", ns).text for au in entry.findall("a:author", ns)]
            pub = int(entry.find("a:published", ns).text[:4])
            jref_el = entry.find("arxiv:journal_ref", ns)
            jref = jref_el.text if jref_el is not None else ""
            summ = " ".join(entry.find("a:summary", ns).text.split())
            by_id[aid] = {"source": "arxiv", "title": title, "authors": authors, "year": pub, "journal_ref": jref, "abstract": summ}
        for pid, aid in batch:
            if aid in by_id:
                verified[pid] = by_id[aid]
                print(f"[OK-AX] {pid:15s} | {by_id[aid]['year']} | {by_id[aid]['title'][:65]}")
    except Exception as e:
        print("arXiv batch error:", e)
    time.sleep(1.0)

META_PATH.write_text(json.dumps(verified, indent=2, ensure_ascii=False), encoding="utf-8")
print("Updated", META_PATH)
