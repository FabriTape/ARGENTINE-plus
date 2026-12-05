#!/usr/bin/env python3
"""Extrae texto de papers en PDF, con OCR local para páginas escaneadas.

Uso:
    .venv/bin/python tools/paper_ocr.py paper.pdf
    .venv/bin/python tools/paper_ocr.py --lang es --dpi 300 --searchable-pdf *.pdf
    .venv/bin/python tools/paper_ocr.py --force-ocr --out-dir texto año_viejo.pdf

No envía documentos a ningún servicio externo: todo se procesa en esta máquina.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pymupdf as fitz  # 'fitz' está deprecado en PyMuPDF 2.x
import numpy as np
from rapidocr import EngineType, ModelType, OCRVersion, RapidOCR

MIN_DIGITAL_CHARS = 40
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp"}


def build_engine(lang: str) -> RapidOCR:
    """Motor OCR local. PP-OCRv6 'small' es multilingüe e incluye en/es."""
    return RapidOCR(
        params={
            "Det.engine_type": EngineType.ONNXRUNTIME,
            "Det.lang_type": lang,
            "Det.model_type": ModelType.SMALL,
            "Det.ocr_version": OCRVersion.PPOCRV6,
            "Rec.engine_type": EngineType.ONNXRUNTIME,
            "Rec.lang_type": lang,
            "Rec.model_type": ModelType.SMALL,
            "Rec.ocr_version": OCRVersion.PPOCRV6,
        }
    )


def has_text_layer(page: fitz.Page) -> bool:
    text = page.get_text("text") or ""
    return sum(ch.isalnum() for ch in text) >= MIN_DIGITAL_CHARS


def ocr_page(page: fitz.Page, engine: RapidOCR, dpi: int):
    zoom = dpi / 72.0
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), colorspace=fitz.csRGB, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    result = engine(img)
    if result is None or getattr(result, "txts", None) is None:
        return "", result, zoom
    return result.to_markdown(), result, zoom


def add_invisible_text(page: fitz.Page, result, zoom: float) -> None:
    """Añade una capa de texto invisible sobre la imagen escaneada."""
    if result is None or getattr(result, "boxes", None) is None:
        return
    for box, text in zip(result.boxes, result.txts or []):
        text = text.encode("latin-1", "replace").decode("latin-1").strip()
        if not text:
            continue
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
        x0, y0 = min(xs) / zoom, min(ys) / zoom
        height = (max(ys) - min(ys)) / zoom
        fontsize = max(5.0, min(28.0, height * 0.78))
        try:
            page.insert_text(
                (x0, y0 + height * 0.82),
                text,
                fontsize=fontsize,
                fontname="helv",
                render_mode=3,  # invisible
                overlay=True,
            )
        except Exception as exc:  # no debe arruinar la extracción por una línea rara
            print(f"  aviso: no se pudo insertar una línea: {exc}", file=sys.stderr)


def process(path: Path, args, engine: RapidOCR) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = path.stem

    with fitz.open(path) as doc:
        md_pages: list[str] = []
        plain_pages: list[str] = []
        ocr_used: list[int] = []

        for number, page in enumerate(doc, start=1):
            if args.force_ocr or not has_text_layer(page):
                text, result, zoom = ocr_page(page, engine, args.dpi)
                ocr_used.append(number)
                if args.searchable_pdf:
                    add_invisible_text(page, result, zoom)
            else:
                text = page.get_text("text") or ""

            md_pages.append(f"## Página {number}\n\n{text.strip()}\n")
            plain_pages.append(f"===== PÁGINA {number} =====\n{text.strip()}\n")
            print(f"  pág. {number}: {'OCR' if number in ocr_used else 'capa de texto'}")

        method = f"OCR en páginas {ocr_used} con lang={args.lang}, dpi={args.dpi}" if ocr_used else "capa de texto existente"
        header = f"# {stem}\n\nFuente: `{path.resolve()}`\n\nMétodo: {method}\n\n"

        (out_dir / f"{stem}.md").write_text(header + "\n".join(md_pages), encoding="utf-8")
        (out_dir / f"{stem}.txt").write_text("\n".join(plain_pages), encoding="utf-8")

        if args.searchable_pdf:
            pdf_path = out_dir / f"{stem}.searchable.pdf"
            doc.save(pdf_path, garbage=4, deflate=True)
            print(f"  PDF buscable: {pdf_path}")

        print(f"  salida: {out_dir / (stem + '.md')} | {out_dir / (stem + '.txt')}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=Path, help="PDFs o imágenes a procesar")
    parser.add_argument("--out-dir", default="ocr_output", help="carpeta de salida (por defecto: ocr_output)")
    parser.add_argument("--lang", default="en", choices=["en", "es"], help="idioma del OCR (por defecto: en)")
    parser.add_argument("--dpi", type=int, default=300, help="resolución para escaneos (por defecto: 300)")
    parser.add_argument("--force-ocr", action="store_true", help="OCR también en PDFs con capa de texto")
    parser.add_argument("--searchable-pdf", action="store_true", help="guardar un PDF con texto invisible buscable")
    args = parser.parse_args()

    files = [p for p in args.files if p.is_file()]
    if not files:
        parser.error("ningún archivo existe")
    unsupported = [p for p in args.files if not p.is_file()]
    for p in unsupported:
        print(f"aviso: no existe o no es archivo: {p}", file=sys.stderr)

    engine = build_engine(args.lang)
    for path in files:
        if path.suffix.lower() not in {".pdf"} | IMAGE_SUFFIXES:
            print(f"aviso: extensión no reconocida, se intentará igualmente: {path}", file=sys.stderr)
        print(f"Procesando {path}")
        process(path, args, engine)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
