#!/usr/bin/env python3
"""Check that every BibTeX entry refers to a real publication with matching title, first author and year.

Lookup per entry:
  DOI            -> doi.org content negotiation (Crossref, DataCite, ...)
  arXiv id       -> arXiv API   (arXiv DOIs 10.48550/arXiv.* are treated as arXiv ids)
  otherwise      -> Semantic Scholar title match, then DBLP search
If a DOI or arXiv id does not resolve, or resolves to a different title, a title search is run to
suggest the correct record.

Status
  VERIFIED   title matches (similarity >= --threshold), first-author surname matches, year within +-1
  PARTIALLY_VERIFIED  title matches but first author or year is unavailable
  CHECK      found, but author/year/title differ slightly, or the DOI/id is wrong while the title exists:
             open the source and correct the entry
  MISMATCH   the DOI/arXiv id resolves to a different paper: wrong or fabricated identifier
  NOT_FOUND  no record found by id or title: unresolved; absence from indexes is not proof of fabrication
  ERROR      network/API failure: rerun later; says nothing about the entry
Exit code 1 for MISMATCH or NOT_FOUND; --strict rejects every non-VERIFIED result.
VERIFIED means approximate title, first-author surname and year only, not full citation accuracy.

Standard library only; needs internet access. Run --selftest first to confirm the APIs are reachable.
Optional: S2_API_KEY environment variable for Semantic Scholar; --mailto for polite API use.

  python verify_bib.py paper/refs.bib --csv paper/bib_check.csv
  python verify_bib.py --selftest
"""
from __future__ import annotations

import argparse
import csv
import difflib
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

TIMEOUT = 20
_last_call: dict[str, float] = {}
MIN_INTERVAL = {"export.arxiv.org": 3.1}  # arXiv asks for >= 3 s between calls
DEFAULT_INTERVAL = 1.0
USER_AGENT = "verify_bib/1.0 (deep-learning-research skill)"


# ----------------------------------------------------------------------------- HTTP
class HttpError(Exception):
    def __init__(self, code, msg=""):
        super().__init__(f"HTTP {code} {msg}".strip())
        self.code = code


def _get(url, headers=None):
    """GET url and return text. Raises HttpError(code) for HTTP errors, HttpError(0) for network errors."""
    host = urllib.parse.urlparse(url).netloc
    wait = MIN_INTERVAL.get(host, DEFAULT_INTERVAL) - (time.time() - _last_call.get(host, 0))
    if wait > 0:
        time.sleep(wait)
    h = {"User-Agent": USER_AGENT}
    h.update(headers or {})
    for attempt in range(4):
        _last_call[host] = time.time()
        try:
            req = urllib.request.Request(url, headers=h)
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                return r.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < 3:
                retry = e.headers.get("Retry-After") if e.headers else None
                time.sleep(float(retry) if retry and retry.isdigit() else 2 ** (attempt + 1))
                continue
            raise HttpError(e.code, str(e.reason)) from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            if attempt < 2:
                time.sleep(2 ** (attempt + 1))
                continue
            raise HttpError(0, str(e)) from None
    raise HttpError(0, "retries exhausted")


# ----------------------------------------------------------------------------- BibTeX parsing
def parse_bibtex(text):
    """Minimal BibTeX parser: returns [{'type', 'key', 'fields': {name: value}}]. Skips @string/@comment/@preamble."""
    entries, i, n = [], 0, len(text)
    while True:
        at = text.find("@", i)
        if at < 0:
            break
        m = re.match(r"@\s*([A-Za-z]+)\s*([({])", text[at:])
        if not m:
            i = at + 1
            continue
        etype, opener = m.group(1).lower(), m.group(2)
        closer = "}" if opener == "{" else ")"
        j = at + m.end()
        if etype in ("comment", "preamble", "string"):
            depth, k = 1, j
            while k < n and depth:
                if text[k] == opener:
                    depth += 1
                elif text[k] == closer:
                    depth -= 1
                k += 1
            i = k
            continue
        comma = text.find(",", j)
        if comma < 0:
            break
        key = text[j:comma].strip()
        k, fields = comma + 1, {}
        while k < n:
            while k < n and text[k] in " \t\r\n,":
                k += 1
            if k >= n or text[k] == closer:
                k += 1
                break
            fm = re.match(r"([A-Za-z0-9_\-:.]+)\s*=\s*", text[k:])
            if not fm:  # malformed: skip to next comma or closer
                k += 1
                continue
            name = fm.group(1).lower()
            k += fm.end()
            parts = []
            while k < n:
                c = text[k]
                if c == "{":
                    depth, s = 1, k + 1
                    k += 1
                    while k < n and depth:
                        if text[k] == "{":
                            depth += 1
                        elif text[k] == "}":
                            depth -= 1
                        k += 1
                    parts.append(text[s:k - 1])
                elif c == '"':
                    s, depth = k + 1, 0
                    k += 1
                    while k < n and not (text[k] == '"' and depth == 0 and text[k - 1] != "\\"):
                        if text[k] == "{":
                            depth += 1
                        elif text[k] == "}":
                            depth -= 1
                        k += 1
                    parts.append(text[s:k])
                    k += 1
                else:
                    vm = re.match(r"[^,#}\)\s]+", text[k:])
                    if vm:
                        parts.append(vm.group(0))
                        k += vm.end()
                while k < n and text[k] in " \t\r\n":
                    k += 1
                if k < n and text[k] == "#":
                    k += 1
                    while k < n and text[k] in " \t\r\n":
                        k += 1
                    continue
                break
            fields[name] = " ".join(p.strip() for p in parts)
        entries.append({"type": etype, "key": key, "fields": fields})
        i = k
    return entries


# ----------------------------------------------------------------------------- normalization
_FONT_CMD = re.compile(r"\\(?:textit|textbf|textrm|textsc|texttt|textsf|emph|mathrm|mathbf|mathcal|mathit|mathsf|text|bf|it|sc|rm)\b\s*")
_SYMBOL_ACCENT = re.compile(r"\\[`'^\"~=.]\s*\{?\s*([A-Za-z])\s*\}?")
_LETTER_ACCENT = re.compile(r"\\[uvHtcdbrk](?:\s*\{\s*([A-Za-z])\s*\}|\s+([A-Za-z]))")
_SPECIAL = {"ss": "ss", "ae": "ae", "oe": "oe", "aa": "a", "o": "o", "l": "l", "i": "i", "j": "j"}


def strip_latex(s):
    s = s or ""
    s = _FONT_CMD.sub("", s)
    s = re.sub(r"\\(ss|ae|oe|aa|o|l|i|j)\b", lambda m: _SPECIAL[m.group(1).lower()], s, flags=re.I)  # before accents: \"{\i}
    s = _SYMBOL_ACCENT.sub(r"\1", s)
    s = _LETTER_ACCENT.sub(lambda m: m.group(1) or m.group(2), s)
    s = re.sub(r"\\[&%$#_]", lambda m: m.group(0)[1], s)
    s = re.sub(r"\\[A-Za-z]+\s*", " ", s)  # any other command: drop the command name, keep its argument
    s = s.replace("~", " ").replace("{", "").replace("}", "").replace("\\", " ")
    return re.sub(r"\s+", " ", s)


def norm(s):
    s = unicodedata.normalize("NFKD", strip_latex(s))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.replace("đ", "d").replace("Đ", "D")
    s = re.sub(r"[^0-9a-zA-Z]+", " ", s).lower()
    return re.sub(r"\s+", " ", s).strip()


def title_sim(a, b):
    a, b = norm(a), norm(b)
    if not a or not b:
        return 0.0
    r = difflib.SequenceMatcher(None, a, b).ratio()
    short, long_ = sorted((a, b), key=len)
    if len(short.split()) >= 4 and long_.startswith(short) and len(short) / len(long_) >= 0.5:
        r = max(r, 0.9)  # bib title omits a subtitle (or vice versa)
    return r


def first_author_surname(author_field):
    if not author_field:
        return ""
    first = re.split(r"\s+and\s+", author_field.strip(), flags=re.I)[0].strip()
    if first.lower() in ("others", ""):
        return ""
    if "," in first:
        last = first.split(",")[0]
    else:
        toks = strip_latex(first).split()
        last = toks[-1] if toks else ""
    t = norm(last).split()
    return t[-1] if t else ""


def author_matches(bib_surname, found_names):
    """True / False / None(unknown). Lenient: surname token must appear in the found first author's name."""
    if not bib_surname or not found_names:
        return None
    found_first = re.sub(r"\b\d{4}\b", "", found_names[0])  # DBLP homonym suffix "Wei Liu 0001"
    return bib_surname in norm(found_first).split()


def year_of(fields):
    m = re.search(r"(19|20)\d{2}", fields.get("year", "") or fields.get("date", ""))
    return int(m.group(0)) if m else None


# ----------------------------------------------------------------------------- identifiers
ARXIV_NEW = r"\d{4}\.\d{4,5}"
ARXIV_OLD = r"[a-z\-]+(?:\.[A-Z]{2})?/\d{7}"


def extract_doi(f):
    for k in ("doi", "url", "note", "howpublished"):
        v = f.get(k, "")
        m = re.search(r"(10\.\d{4,9}/[^\s,}]+)", v)
        if m:
            return m.group(1).rstrip(".")
    return None


def extract_arxiv(f, doi=None):
    if doi and doi.lower().startswith("10.48550/arxiv."):
        return doi.split(".", 2)[2] if doi.count(".") >= 2 else None
    ep = f.get("eprint", "")
    if ep and (f.get("archiveprefix", "").lower() == "arxiv" or re.fullmatch(f"(?:{ARXIV_NEW}|{ARXIV_OLD})(v\\d+)?", ep.strip())):
        return re.sub(r"v\d+$", "", ep.strip())
    for k in ("journal", "booktitle", "note", "url", "howpublished", "volume"):
        v = f.get(k, "")
        m = re.search(rf"(?:arxiv[:\s/]*|arxiv\.org/(?:abs|pdf)/)({ARXIV_NEW}|{ARXIV_OLD})", v, flags=re.I)
        if m:
            return m.group(1)
    return None


# ----------------------------------------------------------------------------- sources
def lookup_doi(doi):
    txt = _get("https://doi.org/" + urllib.parse.quote(doi, safe="/:;()._-"),
               {"Accept": "application/vnd.citationstyles.csl+json"})
    d = json.loads(txt)
    title = d.get("title", "")
    if isinstance(title, list):
        title = title[0] if title else ""
    year = None
    for k in ("issued", "published-print", "published-online", "created"):
        dp = (d.get(k) or {}).get("date-parts")
        if dp and dp[0] and dp[0][0]:
            year = int(dp[0][0])
            break
    names = []
    for a in d.get("author", []) or []:
        names.append(" ".join(x for x in (a.get("given", ""), a.get("family", "")) if x) or a.get("literal", ""))
    return {"title": title, "year": year, "authors": names, "id": "doi:" + doi}


def lookup_arxiv(aid):
    txt = _get("https://export.arxiv.org/api/query?" + urllib.parse.urlencode({"id_list": aid, "max_results": 1}))
    ns = {"a": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(txt)
    e = root.find("a:entry", ns)
    if e is None:
        return None
    title = " ".join((e.findtext("a:title", "", ns) or "").split())
    eid = e.findtext("a:id", "", ns) or ""
    if not title or title.lower() == "error" or "api/errors" in eid:
        return None
    pub = e.findtext("a:published", "", ns) or ""
    names = [a.findtext("a:name", "", ns) for a in e.findall("a:author", ns)]
    return {"title": title, "year": int(pub[:4]) if pub[:4].isdigit() else None, "authors": names, "id": "arXiv:" + aid}


def lookup_s2_title(title):
    hdr = {"x-api-key": os.environ["S2_API_KEY"]} if os.environ.get("S2_API_KEY") else {}
    url = "https://api.semanticscholar.org/graph/v1/paper/search/match?" + urllib.parse.urlencode(
        {"query": title, "fields": "title,year,authors,externalIds,venue"})
    try:
        d = json.loads(_get(url, hdr))
    except HttpError as e:
        if e.code == 404:
            return None
        raise
    data = d.get("data") or []
    if not data:
        return None
    p = data[0]
    ext = p.get("externalIds") or {}
    pid = ("doi:" + ext["DOI"]) if ext.get("DOI") else ("arXiv:" + ext["ArXiv"]) if ext.get("ArXiv") else "s2:" + str(p.get("paperId"))
    return {"title": p.get("title", ""), "year": p.get("year"), "authors": [a.get("name", "") for a in p.get("authors") or []], "id": pid}


def lookup_dblp_title(title):
    url = "https://dblp.org/search/publ/api?" + urllib.parse.urlencode({"q": title, "format": "json", "h": 5})
    d = json.loads(_get(url))
    hits = ((d.get("result") or {}).get("hits") or {}).get("hit") or []
    best, best_s = None, 0.0
    for h in hits:
        info = h.get("info") or {}
        t = (info.get("title") or "").rstrip(".")
        s = title_sim(title, t)
        if s > best_s:
            au = (info.get("authors") or {}).get("author") or []
            if isinstance(au, dict):
                au = [au]
            y = info.get("year")
            best_s, best = s, {"title": t, "year": int(y) if y and str(y).isdigit() else None,
                               "authors": [a.get("text", "") if isinstance(a, dict) else str(a) for a in au],
                               "id": ("doi:" + info["doi"]) if info.get("doi") else "dblp:" + str(info.get("key", ""))}
    return best


def title_search(title):
    """Return (record, source, error)."""
    errs = []
    query = strip_latex(title).strip()
    for name, fn in (("semantic_scholar", lookup_s2_title), ("dblp", lookup_dblp_title)):
        try:
            rec = fn(query)
        except (HttpError, ValueError, ET.ParseError) as e:
            errs.append(f"{name}: {e}")
            continue
        if rec and title_sim(title, rec["title"]) >= 0.75:
            return rec, name, None
    return None, None, "; ".join(errs) or None


# ----------------------------------------------------------------------------- judging
def judge(entry, threshold=0.9):
    f = entry["fields"]
    title = f.get("title", "")
    res = {"key": entry["key"], "status": "", "source": "", "found_id": "", "title_sim": "", "note": "",
           "bib_title": strip_latex(title).strip(), "found_title": "",
           "author_check": "UNKNOWN", "year_check": "UNKNOWN", "identifier_check": "NOT_CHECKED"}
    if not title:
        res.update(status="CHECK", note="entry has no title")
        return res
    surname, year = first_author_surname(f.get("author", "")), year_of(f)
    doi = extract_doi(f)
    aid = extract_arxiv(f, doi)
    if doi and doi.lower().startswith("10.48550/arxiv."):
        doi = None

    def compare(rec, source, via_id):
        s = title_sim(title, rec["title"])
        res.update(source=source, found_id=rec["id"], title_sim=f"{s:.2f}", found_title=rec["title"])
        notes = []
        am = author_matches(surname, rec["authors"])
        if am is False:
            notes.append(f"first author '{surname}' vs '{rec['authors'][0]}'")
        elif am is None:
            notes.append("first author not compared")
        ym = None if not year or not rec["year"] else abs(year - rec["year"]) <= 1
        res["author_check"] = "MATCH" if am is True else "MISMATCH" if am is False else "UNKNOWN"
        res["year_check"] = "MATCH_WITHIN_ONE_YEAR" if ym is True else "MISMATCH" if ym is False else "UNKNOWN"
        res["identifier_check"] = "RESOLVED" if via_id else "NOT_CHECKED"
        if ym is False:
            notes.append(f"year {year} vs {rec['year']}")
        elif ym is None:
            notes.append("year not compared")
        if s >= threshold and am is True and ym is True:
            res["status"] = "VERIFIED"
        elif s >= threshold and am is not False and ym is not False:
            res["status"] = "PARTIALLY_VERIFIED"
        elif s < 0.6 and via_id:
            res["status"] = "MISMATCH"
            notes.insert(0, "identifier resolves to a different title")
        else:
            res["status"] = "CHECK"
            if s < threshold:
                notes.insert(0, f"title similarity {s:.2f}")
        res["note"] = "; ".join(notes)

    errors = []
    for kind, ident, fn in (("doi", doi, lookup_doi), ("arxiv", aid, lookup_arxiv)):
        if not ident:
            continue
        try:
            rec = fn(ident)
        except HttpError as e:
            if e.code in (400, 404):
                rec = None
            else:
                errors.append(f"{kind}: {e}")
                continue
        except (ValueError, ET.ParseError) as e:
            errors.append(f"{kind}: unparseable response ({e})")
            continue
        if rec is None:
            alt, src, err = title_search(title)
            if alt:
                res.update(status="CHECK", source=src, found_id=alt["id"], found_title=alt["title"],
                           title_sim=f"{title_sim(title, alt['title']):.2f}",
                           note=f"{kind} '{ident}' does not resolve; title found as {alt['id']}")
            elif err:
                res.update(status="ERROR", note=f"{kind} '{ident}' does not resolve; title search failed: {err}")
            else:
                res.update(status="NOT_FOUND", note=f"{kind} '{ident}' does not resolve and title not found")
            return res
        compare(rec, kind, via_id=True)
        if res["status"] == "MISMATCH":
            alt, src, _ = title_search(title)
            if alt:
                res["note"] += f"; the title exists as {alt['id']}: fix the identifier"
        return res

    if errors:
        res.update(status="ERROR", note="; ".join(errors))
        return res
    rec, src, err = title_search(title)
    if rec:
        compare(rec, src, via_id=False)
    elif err:
        res.update(status="ERROR", note=err)
    else:
        res.update(status="NOT_FOUND", note="no DOI/arXiv id and no matching title in Semantic Scholar or DBLP")
    return res


SELFTEST_BIB = r"""
@inproceedings{he2016resnet,
  title     = {Deep Residual Learning for Image Recognition},
  author    = {He, Kaiming and Zhang, Xiangyu and Ren, Shaoqing and Sun, Jian},
  booktitle = {CVPR}, year = {2016}, doi = {10.1109/CVPR.2016.90}
}
@article{vaswani2017attention,
  title   = {Attention Is All You Need},
  author  = {Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and others},
  journal = {arXiv preprint arXiv:1706.03762}, year = {2017}
}
@article{fake2024,
  title  = {Quantum Gradient Folding for Self-Supervised Hyperspectral Llamas},
  author = {Nguyen, An}, journal = {Journal of Imaginary Results}, year = {2024},
  doi    = {10.9999/imaginary.2024.000001}
}
"""


def main(argv=None):
    global DEFAULT_INTERVAL
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bib", nargs="?", help="BibTeX file")
    ap.add_argument("--csv", help="write the report as CSV")
    ap.add_argument("--threshold", type=float, default=0.9, help="title similarity needed for VERIFIED")
    ap.add_argument("--strict", action="store_true", help="exit 1 on any result other than VERIFIED")
    ap.add_argument("--mailto", help="contact e-mail added to the User-Agent (polite API use)")
    ap.add_argument("--interval", type=float, default=1.0, help="minimum seconds between calls to one host")
    ap.add_argument("--selftest", action="store_true", help="check two real papers and one fake one")
    args = ap.parse_args(argv)
    if not 0 < args.threshold <= 1 or not 0 <= args.interval < float("inf"):
        ap.error("threshold must be in (0, 1]; interval must be finite and nonnegative")
    global USER_AGENT
    base_ua = "verify_bib/1.0 (deep-learning-research skill)"
    USER_AGENT = f"{base_ua} mailto:{args.mailto}" if args.mailto else base_ua
    DEFAULT_INTERVAL = args.interval

    if args.selftest:
        text = SELFTEST_BIB
    elif args.bib:
        with open(args.bib, encoding="utf-8-sig") as fh:
            text = fh.read()
    else:
        ap.error("give a .bib file or --selftest")

    entries = parse_bibtex(text)
    if not entries:
        sys.exit("error: no BibTeX entries found")
    seen, results = {}, []
    for e in entries:
        r = judge(e, args.threshold)
        nt = norm(e["fields"].get("title", ""))
        if nt and nt in seen:
            r["note"] = (r["note"] + "; " if r["note"] else "") + f"duplicate of {seen[nt]}"
        seen.setdefault(nt, e["key"])
        results.append(r)
        print(f"{r['status']:<18} {r['key']:<32} {r['source']:<16} sim={r['title_sim'] or '-':<5} {r['note']}", flush=True)

    counts = {}
    for r in results:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print("summary: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(results[0]))
            w.writeheader()
            w.writerows(results)

    if args.selftest:
        expected = {"he2016resnet": "VERIFIED", "vaswani2017attention": "VERIFIED", "fake2024": "NOT_FOUND"}
        got = {r["key"]: r["status"] for r in results}
        ok = all(got.get(k) == v for k, v in expected.items())
        print("selftest:", "PASS" if ok else f"FAIL (expected {expected}, got {got})")
        if not ok and all(v == "ERROR" for v in got.values()):
            print("hint: every lookup failed with a network error; this environment cannot reach doi.org/arXiv/"
                  "Semantic Scholar/DBLP. Run where internet access is allowed, or verify references manually.")
        return 0 if ok else 1
    bad = sum(v for k, v in counts.items() if k != "VERIFIED") if args.strict else counts.get("MISMATCH", 0) + counts.get("NOT_FOUND", 0)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
