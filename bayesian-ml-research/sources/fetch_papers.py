"""Download and extract arXiv primary PDFs into page-indexed text files."""

from pathlib import Path
import urllib.request
import fitz

PAPERS = {
    "BLoB_2406.11675": "2406.11675",
    "IVON_LoRA_2411.04421": "2411.04421",
    "TFB_2412.05723": "2412.05723",
    "BayesianLoRA_2601.21003": "2601.21003",
    "AmortizedGBI_NPE_2601.22367": "2601.22367",
    "PrecondRobustNPE_2602.18004": "2602.18004",
    "BAL_PM_2406.10023": "2406.10023",
    "TemperedRobustBO_2601.07094": "2601.07094",
    "MESU_2504.13569": "2504.13569",
}

BASE = Path(__file__).resolve().parent
PDF_DIR = BASE / "pdfs"
TXT_DIR = BASE / "extracted"
PDF_DIR.mkdir(parents=True, exist_ok=True)
TXT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    headers = {"User-Agent": "Mozilla/5.0 (Academic Literature Audit)"}
    for name, aid in PAPERS.items():
        pdf_path = PDF_DIR / f"{name}.pdf"
        txt_path = TXT_DIR / f"{name}.txt"
        if not pdf_path.exists():
            url = f"https://arxiv.org/pdf/{aid}.pdf"
            req = urllib.request.Request(url, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    pdf_path.write_bytes(resp.read())
            except Exception as exc:
                print(f"FAILED {name} ({aid}): {exc}")
                continue
        doc = fitz.open(pdf_path)
        pages = []
        for idx, page in enumerate(doc, start=1):
            pages.append(f"=== PAGE {idx} ===\n" + page.get_text("text"))
        txt_path.write_text("\n".join(pages), encoding="utf-8")
        print(f"OK {name:30s} | pages={len(doc):2d} | bytes={txt_path.stat().st_size}")


if __name__ == "__main__":
    main()
