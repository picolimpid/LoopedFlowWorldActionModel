#!/usr/bin/env python3
"""Fetch arXiv PDFs and extract text.

Usage: fetch_arxiv.py <arxiv_id> [<arxiv_id> ...]
       fetch_arxiv.py --file ids.txt        (one id per line; '#' starts a comment)
Writes lit/pdf/<id>.pdf and lit/txt/<id>.txt (both git-ignored). Skips ids already present.
Sleeps between requests to stay within arXiv's rate limits, retries on 429 / 5xx with a growing wait, and writes
each file under a temporary name first so that a reader never sees a half-written file.
"""
import os
import pathlib
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
PDF = ROOT / "lit" / "pdf"
TXT = ROOT / "lit" / "txt"
UA = "Mozilla/5.0 (research literature fetch)"
PAUSE = 3.0


def download(aid: str) -> bytes:
    wait = 20.0
    for attempt in range(4):
        req = urllib.request.Request(f"https://arxiv.org/pdf/{aid}", headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                data = r.read()
            if data.startswith(b"%PDF"):
                return data
            err = f"not a PDF ({len(data)} bytes)"
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise
            err = f"HTTP {e.code}"
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            err = f"{type(e).__name__}: {e}"
        if attempt < 3:
            time.sleep(wait)
            wait *= 2
    raise RuntimeError(err)


def fetch(aid: str) -> str:
    PDF.mkdir(parents=True, exist_ok=True)
    TXT.mkdir(parents=True, exist_ok=True)
    safe = aid.replace("/", "_")
    pdf, txt = PDF / f"{safe}.pdf", TXT / f"{safe}.txt"
    if not (pdf.exists() and pdf.stat().st_size > 10_000):
        data = download(aid)
        tmp = pdf.with_suffix(f".pdf.part{os.getpid()}")
        tmp.write_bytes(data)
        tmp.replace(pdf)
        time.sleep(PAUSE)
    if not (txt.exists() and txt.stat().st_size > 1_000):
        tmp = txt.with_suffix(f".txt.part{os.getpid()}")
        subprocess.run(["pdftotext", "-layout", str(pdf), str(tmp)], check=False, timeout=180, stderr=subprocess.DEVNULL)
        if tmp.exists():
            tmp.replace(txt)
    return f"{aid}: pdf {pdf.stat().st_size // 1024} KB, txt {txt.stat().st_size // 1024 if txt.exists() else 0} KB"


def main(argv):
    ids = []
    if len(argv) >= 2 and argv[0] == "--file":
        for line in pathlib.Path(argv[1]).read_text().splitlines():
            line = line.split("#")[0].strip()
            if line:
                ids.append(line)
    else:
        ids = list(argv)
    for a in ids:
        try:
            print(fetch(a), flush=True)
        except Exception as e:  # keep going on one bad id
            print(f"{a}: FAILED {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
