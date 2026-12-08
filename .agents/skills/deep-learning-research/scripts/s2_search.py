#!/usr/bin/env python3
"""Structured literature search and citation snowballing with the Semantic Scholar Graph API.

  python s2_search.py search "small object detection fixed input resolution" --year 2021- --limit 60 \
      --out research/candidates.csv --ledger research/search_ledger.csv
  python s2_search.py refs  ARXIV:2103.14030 --out research/candidates.csv      # backward snowballing
  python s2_search.py cites DOI:10.1109/CVPR.2016.90 --limit 300 --out research/candidates.csv   # forward

Paper ids: Semantic Scholar id, DOI:..., ARXIV:..., CorpusId:..., or URL:<paper page>.
Results are appended to --out and deduplicated by any matching stable ID; title fallback only for ID-less records.
With --ledger, one row is appended to the search ledger (templates/search_ledger.csv format).

Hits are discovery leads, not evidence: open each paper before citing it or using its numbers.
Standard library only; needs internet access. Optional S2_API_KEY environment variable.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request

API = "https://api.semanticscholar.org/graph/v1"
FIELDS = "paperId,title,year,venue,publicationDate,citationCount,externalIds,authors,openAccessPdf,url"
COLUMNS = ["paperId", "title", "year", "venue", "publicationDate", "citationCount", "doi", "arxiv",
           "first_author", "n_authors", "open_access_pdf", "url", "found_via", "query_or_seed", "retrieved_at"]
LEDGER_COLUMNS = ["date", "query", "source", "filters", "n_results", "n_screened", "candidates_kept",
                  "exclusion_reasons", "unresolved", "notes"]
INTERVAL = 1.1
_last = [0.0]


class HttpError(Exception):
    def __init__(self, code, msg=""):
        super().__init__(f"HTTP {code} {msg}".strip())
        self.code = code


def _get(url):
    wait = INTERVAL - (time.time() - _last[0])
    if wait > 0:
        time.sleep(wait)
    headers = {"User-Agent": "s2_search/1.0 (deep-learning-research skill)"}
    if os.environ.get("S2_API_KEY"):
        headers["x-api-key"] = os.environ["S2_API_KEY"]
    for attempt in range(5):
        _last[0] = time.time()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < 4:
                time.sleep(2 ** (attempt + 1))
                continue
            body = ""
            try:
                body = e.read().decode("utf-8", errors="replace")[:200]
            except Exception:
                pass
            raise HttpError(e.code, body) from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            if attempt < 2:
                time.sleep(2 ** (attempt + 1))
                continue
            raise HttpError(0, str(e)) from None
    raise HttpError(0, "retries exhausted")


def norm_title(t):
    t = unicodedata.normalize("NFKD", t or "")
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"[^0-9a-z]+", " ", t.lower()).strip()


def flatten(p, via, seed, now):
    ext = p.get("externalIds") or {}
    authors = p.get("authors") or []
    oa = p.get("openAccessPdf") or {}
    return {
        "paperId": p.get("paperId") or "",
        "title": " ".join((p.get("title") or "").split()),
        "year": p.get("year") or "",
        "venue": p.get("venue") or "",
        "publicationDate": p.get("publicationDate") or "",
        "citationCount": p.get("citationCount") if p.get("citationCount") is not None else "",
        "doi": ext.get("DOI", ""),
        "arxiv": ext.get("ArXiv", ""),
        "first_author": authors[0].get("name", "") if authors else "",
        "n_authors": len(authors),
        "open_access_pdf": oa.get("url", "") if isinstance(oa, dict) else "",
        "url": p.get("url") or "",
        "found_via": via,
        "query_or_seed": seed,
        "retrieved_at": now,
    }


def dedup_keys(row):
    """All known stable identifiers; conservative title fallback for ID-less records."""
    keys = set()
    for field, prefix in (("paperId", "id:"), ("doi", "doi:"), ("arxiv", "arxiv:")):
        value = str(row.get(field) or "").strip().lower()
        if field == "doi":
            value = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", value)
        elif field == "arxiv":
            value = re.sub(r"^https?://arxiv\.org/(?:abs|pdf)/", "", value)
            value = re.sub(r"\.pdf$", "", value)
            value = re.sub(r"v\d+$", "", value.removeprefix("arxiv:"))
        if value:
            keys.add(prefix + value)
    if not keys:
        title = norm_title(row.get("title", ""))
        author = norm_title(row.get("first_author", ""))
        year = str(row.get("year") or "")
        if title and author and year:
            keys.add(f"fallback:{title}|{author}|{year}")
    return keys


def run_search(query, limit, year=None, fields_of_study=None):
    out, offset = [], 0
    while len(out) < limit:
        page = min(100, limit - len(out))
        params = {"query": query, "fields": FIELDS, "limit": page, "offset": offset}
        if year:
            params["year"] = year
        if fields_of_study:
            params["fieldsOfStudy"] = fields_of_study
        d = _get(f"{API}/paper/search?" + urllib.parse.urlencode(params))
        data = d.get("data") or []
        out.extend(data)
        if not data or d.get("next") is None:
            break
        offset = d["next"]
        if offset >= 1000:  # relevance search pages stop at 1000 results
            break
    return out[:limit]


def run_graph(paper_id, kind, limit):
    """kind = 'references' (papers this one cites) or 'citations' (papers citing it)."""
    nested = "citedPaper" if kind == "references" else "citingPaper"
    pid = urllib.parse.quote(paper_id, safe=":")
    out, offset = [], 0
    while len(out) < limit:
        page = min(100, limit - len(out))
        d = _get(f"{API}/paper/{pid}/{kind}?" + urllib.parse.urlencode({"fields": FIELDS, "limit": page, "offset": offset}))
        data = d.get("data") or []
        out.extend(x.get(nested) or {} for x in data)
        if not data or d.get("next") is None:
            break
        offset = d["next"]
    return [p for p in out if p.get("title")][:limit]


def append_rows(path, rows):
    existing, keys = [], set()
    if path and os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as f:
            existing = list(csv.DictReader(f))
        keys = set().union(*(dedup_keys(r) for r in existing))
    new = []
    for r in rows:
        k = dedup_keys(r)
        if not k.intersection(keys):
            new.append(r)
        keys.update(k)
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        write_header = not os.path.exists(path) or os.path.getsize(path) == 0
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
            if write_header:
                w.writeheader()
            w.writerows(new)
    return new


def append_ledger(path, query, filters, n_results, n_new):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    write_header = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LEDGER_COLUMNS)
        if write_header:
            w.writeheader()
        w.writerow({"date": dt.date.today().isoformat(), "query": query, "source": "semantic_scholar_api",
                    "filters": filters, "n_results": n_results, "n_screened": "", "candidates_kept": "",
                    "exclusion_reasons": "", "unresolved": "", "notes": f"{n_new} new after dedup (s2_search.py)"})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search", help="relevance search")
    s.add_argument("query")
    s.add_argument("--year", help="e.g. 2021-, 2019-2023, 2024")
    s.add_argument("--fields-of-study", help="e.g. Computer Science,Medicine")
    for name, hlp in (("refs", "papers cited by PAPER_ID (backward)"), ("cites", "papers citing PAPER_ID (forward)")):
        g = sub.add_parser(name, help=hlp)
        g.add_argument("paper_id")
    for p in sub.choices.values():
        p.add_argument("--limit", type=int, default=50)
        p.add_argument("--out", help="CSV to append to (deduplicated)")
        p.add_argument("--ledger", help="search ledger CSV to append one row to")
    args = ap.parse_args(argv)

    if args.limit <= 0:
        ap.error("--limit must be positive")
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    try:
        if args.cmd == "search":
            papers = run_search(args.query, args.limit, args.year, args.fields_of_study)
            seed, via = args.query, "search"
            filters = ";".join(x for x in (f"year={args.year}" if args.year else "",
                                           f"fos={args.fields_of_study}" if args.fields_of_study else "") if x)
        else:
            kind = "references" if args.cmd == "refs" else "citations"
            papers = run_graph(args.paper_id, kind, args.limit)
            seed, via, filters = args.paper_id, args.cmd, ""
    except HttpError as e:
        sys.exit(f"error: Semantic Scholar request failed: {e}")

    rows = [flatten(p, via, seed, now) for p in papers]
    new = append_rows(args.out, rows)
    if args.ledger:
        append_ledger(args.ledger, f"{args.cmd}: {seed}", filters, len(rows), len(new))

    w = csv.writer(sys.stdout)
    w.writerow(["year", "citations", "first_author", "title", "venue", "doi_or_arxiv"])
    for r in rows:
        w.writerow([r["year"], r["citationCount"], r["first_author"], r["title"][:110], r["venue"][:40],
                    r["doi"] or (("arXiv:" + r["arxiv"]) if r["arxiv"] else "")])
    print(f"# {len(rows)} results, {len(new)} new" + (f" appended to {args.out}" if args.out else ""), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
