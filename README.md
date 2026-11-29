# PFA Recrutement — CV extraction benchmark

Benchmark of CV/PDF text-extraction approaches (classic PDF libraries, OCR engines and
Docling) on synthetic French/English resumes with JSON ground truth.

The benchmark itself lives in [`cv_benchmark/`](cv_benchmark/) — see its
[README](cv_benchmark/README.md) for installation and usage.

## Pipeline

1. `01_generate_data.py` — synthetic CVs as JSON (ground truth)
2. `02_generate_pdfs.py` — native PDFs in 3 layouts (`one_column`, `sidebar`, `table`)
3. `03_make_scans.py` — degraded image-only PDFs (`scan_light`, `scan_heavy`)
4. `04_evaluate.py` — runs one family of extractors and scores them
5. `05_report.py` — Markdown comparison report
6. `06_decision_table.py` — which tool to use for each (input type × layout) cell

Extractor families by engine: `classic` (pdfplumber, pymupdf, pypdf, pdfminer), `ocr`
(tesseract, easyocr, rapidocr) and `layout` (Docling + best-of baselines). Two more
families regroup the same caches by **input condition**, to answer “which tool for
this document?”: `digital` (pymupdf, pdfplumber, Docling without OCR) and `scan`
(tesseract, rapidocr, easyocr, Docling + RapidOCR).

## Router

[`cv_pipeline/`](cv_pipeline/) applies the benchmark's verdict: each PDF is routed to
`digital` (PyMuPDF, no OCR) or `ocr` (RapidOCR French), with an automatic escalation
from `digital` to `ocr` when the text layer turns out to be unusable. See its
[README](cv_pipeline/README.md).

## Quick start

```bash
uv sync
cd cv_benchmark
python 01_generate_data.py --n 30
python 02_generate_pdfs.py
python 03_make_scans.py --ratio 0.4
python 04_evaluate.py --family classic
python 04_evaluate.py --family ocr
python 04_evaluate.py --family digital --use-cache
python 04_evaluate.py --family scan --use-cache
python 06_decision_table.py
```

System dependencies (Tesseract, Poppler, Pango) are described in
[`cv_benchmark/README.md`](cv_benchmark/README.md).

## Generated artifacts

`cv_benchmark/data/` (JSON, PDFs, scans) and `cv_benchmark/results/extracted/`
(extraction cache) are generated and ignored by git. The aggregate
`results/results_*.csv`, `results/report_*.md` and `results/decision_table.*` files are
kept for reference.
