"""Download the public Banking & Finance corpus listed in corpus/sources.csv (run in Colab / any machine with internet).

    python scripts/download_corpus.py                 # download all, skip files already present
    python scripts/download_corpus.py --workers 6 --retries 3
    python scripts/download_corpus.py --check         # only report what is present / missing

For each row it downloads the URL to the corpus folder (config paths.corpus_dir, default '../financial files'), checks the bytes are a real PDF/PPTX
(magic bytes, size > 20 KB, opens with PyMuPDF), drops exact duplicates (SHA-256), and finally writes
  corpus/manifest.csv          - institution / aliases / doc_type / fiscal_year for the ontology (successful files only)
  corpus/download_report.csv   - status, bytes, pages, sha256, error for every row
Every source is a public regulator or listed-company disclosure. Some hosts (e.g. nsearchives.nseindia.com)
occasionally refuse automated downloads: those rows are reported as failed and the rest continue. The list
has ~120 rows so that >= 100 documents survive; if fewer do, open the failed URLs in a browser and save the
PDFs into the corpus folder by hand (keep the file names), then re-run with --check.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "corpus" / "sources.csv"


def corpus_dir_from_config() -> Path:
    import yaml
    p = Path(yaml.safe_load((ROOT / "config.yaml").read_text())["paths"]["corpus_dir"])
    return p if p.is_absolute() else (ROOT / p).resolve()


DOCS = corpus_dir_from_config()
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
    "Accept": "application/pdf,application/octet-stream;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-IN,en;q=0.9",
}


def referer_for(url: str) -> dict:
    if "nseindia.com" in url:
        return {"Referer": "https://www.nseindia.com/"}
    if "rbi.org.in" in url:
        return {"Referer": "https://www.rbi.org.in/"}
    return {}


def validate(path: Path) -> tuple[bool, int, str]:
    data = path.read_bytes()[:8]
    if path.stat().st_size < 20_000:
        return False, 0, "file too small (<20 KB) - probably an error page"
    if path.suffix.lower() == ".pdf" and not data.startswith(b"%PDF"):
        return False, 0, "not a PDF (got HTML or a block page)"
    if path.suffix.lower() == ".pptx" and not data.startswith(b"PK"):
        return False, 0, "not a PPTX"
    try:
        if path.suffix.lower() == ".pdf":
            import pymupdf
            with pymupdf.open(path) as d:
                return True, d.page_count, ""
        from pptx import Presentation
        return True, len(Presentation(str(path)).slides), ""
    except Exception as e:  # noqa: BLE001
        return False, 0, f"cannot open: {e}"


def fetch(row: dict, retries: int, timeout: int) -> dict:
    out = DOCS / row["file"]
    res = {**row, "status": "", "bytes": 0, "pages": 0, "sha256": "", "error": ""}
    if out.exists():
        ok, pages, err = validate(out)
        if ok:
            res.update(status="present", bytes=out.stat().st_size, pages=pages, sha256=hashlib.sha256(out.read_bytes()).hexdigest())
            return res
        out.unlink()
    s = requests.Session()
    if "nseindia.com" in row["url"]:
        try:  # NSE sets cookies on its home page before serving archives
            s.get("https://www.nseindia.com/", headers=HEADERS, timeout=timeout)
        except Exception:  # noqa: BLE001
            pass
    last = ""
    for attempt in range(1, retries + 1):
        try:
            r = s.get(row["url"], headers={**HEADERS, **referer_for(row["url"])}, timeout=timeout, stream=True, allow_redirects=True)
            if r.status_code != 200:
                last = f"HTTP {r.status_code}"
            else:
                tmp = out.with_suffix(out.suffix + ".part")
                with tmp.open("wb") as fh:
                    for chunk in r.iter_content(1 << 16):
                        fh.write(chunk)
                tmp.rename(out)
                ok, pages, err = validate(out)
                if ok:
                    res.update(status="downloaded", bytes=out.stat().st_size, pages=pages,
                               sha256=hashlib.sha256(out.read_bytes()).hexdigest())
                    return res
                last = err
                out.unlink(missing_ok=True)
        except Exception as e:  # noqa: BLE001
            last = f"{type(e).__name__}: {e}"
        time.sleep(2 * attempt)
    res.update(status="failed", error=last)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=90)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--dest", default=None, help="folder for the PDFs (default: paths.corpus_dir in config.yaml)")
    args = ap.parse_args()
    global DOCS
    if args.dest:
        DOCS = Path(args.dest).resolve()
    print(f"Corpus folder: {DOCS}")
    DOCS.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(SRC.open(encoding="utf-8")))
    results = []
    if args.check:
        for r in rows:
            p = DOCS / r["file"]
            ok, pages, err = validate(p) if p.exists() else (False, 0, "missing")
            results.append({**r, "status": "present" if ok else "missing", "bytes": p.stat().st_size if p.exists() else 0,
                            "pages": pages, "sha256": hashlib.sha256(p.read_bytes()).hexdigest() if ok else "", "error": err})
    else:
        with ThreadPoolExecutor(args.workers) as ex:
            futs = {ex.submit(fetch, r, args.retries, args.timeout): r for r in rows}
            for i, f in enumerate(as_completed(futs), 1):
                res = f.result()
                results.append(res)
                mark = {"downloaded": "OK ", "present": "HAS", "failed": "ERR"}[res["status"]]
                print(f"[{i:3d}/{len(rows)}] {mark} {res['file'][:70]:70s} {res['pages']:>4} p  {res['error']}")
    # de-duplicate identical files (same bytes under two names)
    seen = {}
    for r in sorted(results, key=lambda x: x["file"]):
        if r["sha256"] and r["sha256"] in seen:
            (DOCS / r["file"]).unlink(missing_ok=True)
            r.update(status="duplicate", error=f"same bytes as {seen[r['sha256']]}")
        elif r["sha256"]:
            seen[r["sha256"]] = r["file"]
    # extra files the group added by hand (not in sources.csv) are kept and counted
    listed = {r["file"] for r in rows}
    extras = [p.name for p in DOCS.iterdir() if p.suffix.lower() in (".pdf", ".pptx", ".ppt") and p.name not in listed]
    good = [r for r in results if r["status"] in ("downloaded", "present")]
    with (ROOT / "corpus" / "manifest.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "institution", "aliases", "doc_type", "fiscal_year", "source_url"])
        for r in sorted(good, key=lambda x: x["file"]):
            w.writerow([r["file"], r["institution"], r["aliases"], r["doc_type"], r["fiscal_year"], r["url"]])
    keys = ["file", "status", "pages", "bytes", "category", "institution", "url", "sha256", "error"]
    with (ROOT / "corpus" / "download_report.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader(); w.writerows(sorted(results, key=lambda x: (x["status"], x["file"])))
    total = len(good) + len(extras)
    print(f"\nUsable documents: {len(good)} from sources.csv + {len(extras)} added by hand = {total} "
          f"({sum(int(r['pages']) for r in good)} pages). Failed: {sum(r['status'] == 'failed' for r in results)}.")
    print("FR1 (>= 100 documents):", "PASS" if total >= 100 else "NOT YET - add the failed ones by hand (see corpus/download_report.csv)")
    if extras:
        print("Note: add rows for hand-added files to corpus/manifest.csv so the ontology tags them correctly.")
    sys.exit(0 if total >= 100 else 1)


if __name__ == "__main__":
    main()
