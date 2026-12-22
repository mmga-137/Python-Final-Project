"""Measure single-patch occlusion for course photo 10 and export an offline demo."""
import argparse
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import PIL
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from clip import CLIP
from preprocess_image import PreprocessImage

PHOTO = 10
GRID = 7
SIDE = 32


class PreviewInput(PreprocessImage):
    """Capture the exact crop immediately before the course tensor conversion."""

    def to_tensor(self, image):
        self.crop = image.copy()
        return super().to_tensor(image)


def png(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def occlude_row(pixels, row):
    """Seven independent copies. A normalized value of zero means channel mean."""
    batch = np.repeat(pixels, GRID, axis=0)
    for col in range(GRID):
        y, x = row * SIDE, col * SIDE
        batch[col, :, y:y + SIDE, x:x + SIDE] = 0
    return batch


def evaluate(model, texts, pixels):
    def query(batch):
        features = model.image_encoder(batch)
        scores = model.similarity(features, texts)
        return [{"scores": values.tolist(), "winner": int(model.rank(values)[0]) + 1}
                for values in scores]

    baseline = query(pixels)[0]
    cells = []
    for row in range(GRID):
        cells.extend(query(occlude_row(pixels, row)))
    changes = sum(cell["winner"] != baseline["winner"] for cell in cells)
    return {"baseline": baseline, "cells": cells, "changes": changes}


def run():
    demo = ROOT / "demo_data"
    records = json.loads((demo / "cases.json").read_text(encoding="utf-8"))["gallery"]
    model = CLIP()
    texts = model.encode_text([record["text"] for record in records])
    source = demo / records[PHOTO - 1]["image"]
    with Image.open(source) as opened:
        gray = ImageOps.grayscale(opened.convert("RGB"))
    prep = PreviewInput()
    results = {"photo": PHOTO, "grid": GRID, "side": SIDE, "fill_normalized": 0,
               "environment": {"python": platform.python_version(), "numpy": np.__version__,
                               "pillow": PIL.__version__},
               "candidates": [record["text"] for record in records]}
    previews = {}
    for mode, image in (("color", source), ("gray", BytesIO(png(gray)))):
        pixels = prep(image)
        previews[mode] = "data:image/png;base64," + base64.b64encode(png(prep.crop)).decode()
        results[mode] = evaluate(model, texts, pixels)
        print(mode, results[mode]["changes"], "of 49 changed the winner", flush=True)
    return results, previews


def export_demo(folder, results, previews):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "patch-results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    template = (ROOT / "web/workbench_ui/patch_demo.html").read_text(encoding="utf-8")
    data = json.dumps(dict(results, previews=previews), ensure_ascii=False, allow_nan=False)
    page = template.replace("/*EXPERIMENT_DATA*/null", data.replace("<", r"\u003c"))
    (folder / "patch-demo.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "web/results/patch-demo")
    args = parser.parse_args()
    export_demo(args.output, *run())
