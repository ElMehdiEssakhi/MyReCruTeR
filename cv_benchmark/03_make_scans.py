"""Étape 3 : transforme une partie des PDF natifs en faux scans (image seule, sans couche texte).

Nom des fichiers : <id>__<template>__scan_light.pdf  ou  __scan_heavy.pdf

Le canevas d'origine (A4) est conservé : la rotation est recadrée/centrée sur une page
de mêmes dimensions, pour que les scans restent comparables aux PDF natifs.

Usage : python 03_make_scans.py --ratio 0.4 --dpi 200 [--clean] [--no-stratify]
"""
import argparse
import io
import random
from collections import defaultdict

import numpy as np
from pdf2image import convert_from_path
from PIL import Image, ImageFilter

from common import PDF_DIR

LEVELS = {
    "light": dict(scale=0.8, blur=0.4, noise=6, rot=0.8, jpeg=80, gray=False),
    "heavy": dict(scale=0.5, blur=1.0, noise=15, rot=2.0, jpeg=45, gray=True),
}


def _fit_canvas(img: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Recadre/centre l'image tournée sur un canevas de la taille d'origine.

    La rotation avec ``expand=True`` agrandit l'image ; sans ce recadrage la page PDF
    ne serait plus au format A4. Les zones laissées vides restent blanches.
    """
    fill = 255 if img.mode == "L" else (255, 255, 255)
    canvas = Image.new(img.mode, size, fill)
    canvas.paste(img, ((size[0] - img.width) // 2, (size[1] - img.height) // 2))
    return canvas


def degrade(img: Image.Image, level: str, rng: random.Random) -> Image.Image:
    p = LEVELS[level]
    img = img.convert("L") if p["gray"] else img.convert("RGB")
    size = img.size
    w, h = size
    img = img.resize((int(w * p["scale"]), int(h * p["scale"])), Image.BILINEAR).resize(size, Image.BILINEAR)
    img = img.filter(ImageFilter.GaussianBlur(p["blur"]))
    arr = np.asarray(img).astype(np.float32)
    arr += np.random.default_rng(rng.randint(0, 10**6)).normal(0, p["noise"], arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype("uint8"))
    fill = 255 if img.mode == "L" else (255, 255, 255)
    img = img.rotate(rng.uniform(-p["rot"], p["rot"]), expand=True, fillcolor=fill, resample=Image.BICUBIC)
    img = _fit_canvas(img, size)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=p["jpeg"])
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def select(natives: list, ratio: float, rng: random.Random, stratify: bool) -> list:
    """Choisit les PDF à scanner.

    Par défaut, le ratio est appliqué template par template afin d'éviter qu'un
    template (ex. ``sidebar``) soit sous-représenté dans les scans.
    """
    if not stratify:
        k = max(1, int(len(natives) * ratio))
        return rng.sample(natives, k=min(k, len(natives)))

    groups = defaultdict(list)
    for pdf in natives:
        parts = pdf.stem.split("__")
        if len(parts) == 3:
            groups[parts[1]].append(pdf)
    chosen = []
    for name in sorted(groups):
        group = groups[name]
        k = max(1, round(len(group) * ratio))
        chosen.extend(rng.sample(group, k=min(k, len(group))))
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratio", type=float, default=0.4, help="part des PDF natifs à scanner")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stratify", action=argparse.BooleanOptionalAction, default=True,
                    help="répartir le ratio par template (défaut : oui)")
    ap.add_argument("--clean", action="store_true", help="supprimer les scans existants avant génération")
    args = ap.parse_args()

    if args.clean:
        old = list(PDF_DIR.glob("*__scan_*.pdf"))
        for pdf in old:
            pdf.unlink()
        print(f"{len(old)} anciens scans supprimés")

    rng = random.Random(args.seed)
    natives = sorted(PDF_DIR.glob("*__native.pdf"))
    chosen = select(natives, args.ratio, rng, args.stratify)

    count = 0
    by_kind = defaultdict(int)
    for pdf in chosen:
        level = rng.choice(list(LEVELS))
        pages = [degrade(im, level, rng) for im in convert_from_path(str(pdf), dpi=args.dpi)]
        if not pages:
            print(f"ignoré (0 page) : {pdf.name}")
            continue
        out = PDF_DIR / pdf.name.replace("__native.pdf", f"__scan_{level}.pdf")
        pages[0].save(str(out), "PDF", resolution=args.dpi, save_all=True, append_images=pages[1:])
        count += 1
        by_kind[level] += 1
    print(f"{count} scans générés dans {PDF_DIR} ({dict(by_kind)})")


if __name__ == "__main__":
    main()
