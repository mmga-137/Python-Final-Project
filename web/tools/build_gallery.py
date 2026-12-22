"""Build Lens's local 500-pair index from the course CSV. Run once before starting Lens."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
import hashlib
import html
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from urllib.request import urlopen

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from clip import CLIP

CACHE = ROOT / "lens_gallery"
DEMO = ROOT / "demo_data"


def clean(value):
    return " ".join(html.unescape(value).split())


def restore(item):
    category, row = item
    article = row["article_id"]
    path = CACHE / "images" / (article + ".jpg")
    if not path.exists():
        with urlopen(row["image_url"], timeout=25) as response:
            payload = response.read()
        with Image.open(BytesIO(payload)) as original:
            image = original.convert("RGB")
            image.thumbnail((512, 512))
            output = BytesIO()
            image.save(output, format="JPEG", quality=88)
            payload = output.getvalue()
    else:
        payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != row["image_sha256"]:
        raise ValueError(f"Image checksum mismatch for {article}")
    if not path.exists():
        path.write_bytes(payload)
    caption, headline = clean(row["caption"]), clean(row["headline"])
    return dict(article_id=article, category=category, image=path.relative_to(ROOT).as_posix(),
                caption=caption, headline=headline, text=(caption + " " + headline).strip())


def records():
    manifest = json.loads((ROOT / "web" / "lens500.json").read_text(encoding="utf-8"))
    original = json.loads((DEMO / "cases.json").read_text(encoding="utf-8"))["gallery"]
    result = [dict(row, image="demo_data/" + row["image"], category=category)
              for row, category in zip(original, manifest["original_categories"])]
    with (ROOT / "data.csv").open(encoding="utf-8-sig", newline="") as source:
        data = {row["article_id"]: row for row in csv.DictReader(source)}
    items = [(category, data[key]) for category, keys in manifest["categories"].items() for key in keys]
    ids = [row["article_id"] for row in original] + [row["article_id"] for _, row in items]
    if len(ids) != 500 or len(set(ids)) != 500 or len(result) != 10:
        raise ValueError("Expected ten original pairs and 490 distinct additions")
    (CACHE / "images").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(6) as pool:
        result.extend(pool.map(restore, items))
    hashes = {hashlib.sha256((ROOT / row["image"]).read_bytes()).digest() for row in result}
    if len(hashes) != len(result):
        raise ValueError("Duplicate photo in Lens gallery")
    return result


def init_model():
    global model
    model = CLIP()


def encode(batch):
    pixels = np.concatenate([model.preprocess_image(ROOT / row["image"]) for row in batch])
    return model.image_encoder(pixels), model.encode_text([row["text"] for row in batch])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2, help="Model processes (use 1 on low memory)")
    args = parser.parse_args()
    gallery = records()
    batches = [gallery[i:i+8] for i in range(0, len(gallery), 8)]
    parts = []
    with ProcessPoolExecutor(args.workers, initializer=init_model) as pool:
        for pair in pool.map(encode, batches):
            parts.append(pair)
            if len(parts) % 10 == 0:
                print(f"Encoded {len(parts) * 8} / {len(gallery)}", flush=True)
    images, texts = (np.concatenate(group) for group in zip(*parts))
    for vectors in (images, texts):
        if vectors.shape != (500, 512) or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
            raise ValueError("Invalid gallery vectors")
    target = CACHE / "index.npz"
    temporary = CACHE / "building.npz"
    np.savez(temporary, records=json.dumps(gallery, ensure_ascii=False), images=images, texts=texts)
    temporary.replace(target)
    print(f"Saved {len(gallery)} pairs to {target}")


if __name__ == "__main__":
    main()
