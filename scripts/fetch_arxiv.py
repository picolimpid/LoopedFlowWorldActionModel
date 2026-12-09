#!/usr/bin/env python3
"""Fetch arXiv PDFs and extract text.

Usage: fetch_arxiv.py <arxiv_id> [<arxiv_id> ...]
Writes lit/pdf/<id>.pdf and lit/txt/<id>.txt (both git-ignored). Skips ids already present.
Sleeps between requests to stay within arXiv's rate limits.
"""
import pathlib
import subprocess
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
PDF = ROOT / "lit" / "pdf"
TXT = ROOT / "lit" / "txt"
UA = "Mozilla/5.0 (research literature fetch)"


def fetch(aid: str) -> str:
    PDF.mkdir(parents=True, exist_ok=True)
    TXT.mkdir(parents=True, exist_ok=True)
    safe = aid.replace("/", "_")
    pdf, txt = PDF / f"{safe}.pdf", TXT / f"{safe}.txt"
    if not (pdf.exists() and pdf.stat().st_size > 10_000):
        req = urllib.request.Request(f"https://arxiv.org/pdf/{aid}", headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        if not data.startswith(b"%PDF"):
            return f"{aid}: not a PDF ({len(data)} bytes)"
        pdf.write_bytes(data)
        time.sleep(3)
    if not (txt.exists() and txt.stat().st_size > 1_000):
        subprocess.run(["pdftotext", "-layout", str(pdf), str(txt)], check=False, timeout=120, stderr=subprocess.DEVNULL)
    return f"{aid}: pdf {pdf.stat().st_size // 1024} KB, txt {txt.stat().st_size // 1024 if txt.exists() else 0} KB"


if __name__ == "__main__":
    for a in sys.argv[1:]:
        try:
            print(fetch(a), flush=True)
        except Exception as e:  # keep going on one bad id
            print(f"{a}: FAILED {type(e).__name__}: {e}", flush=True)
