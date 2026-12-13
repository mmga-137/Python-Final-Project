"""Local interactive experiments using the course NumPy OpenCLIP model."""
import argparse
import base64
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
from PIL import Image, ImageOps

from clip import CLIP

ROOT = Path(__file__).resolve().parent
GALLERY = ROOT / "demo_data"
ASSETS = ROOT / "workbench_ui"


class Experiments:
    def __init__(self):
        self.model = CLIP()
        data = json.loads((GALLERY / "cases.json").read_text(encoding="utf-8"))
        self.records = data["gallery"]
        self.paths = [GALLERY / row["image"] for row in self.records]
        pixels = np.concatenate([self.model.preprocess_image(path) for path in self.paths])
        self.images = self.model.image_encoder(pixels)
        self.texts = self.model.encode_text([row["text"] for row in self.records])

    def gallery(self):
        return [
            {"id": index, "image": f"/images/{index}", "headline": row["headline"],
             "caption": row["caption"]}
            for index, row in enumerate(self.records, start=1)
        ]

    def ranking(self, scores):
        return [
            {"id": int(index) + 1, "score": float(scores[index]), "rank": rank}
            for rank, index in enumerate(self.model.rank(scores), start=1)
        ]

    def compare_text(self, left, right, top_k):
        query = self.model.encode_text([left, right])
        scores = self.model.similarity(self.images, query)
        a, b = [self.ranking(scores[:, column]) for column in range(2)]
        b_by_id = {row["id"]: row for row in b}
        changes = [
            {"id": row["id"], "rank_a": row["rank"], "rank_b": b_by_id[row["id"]]["rank"],
             "score_a": row["score"], "score_b": b_by_id[row["id"]]["score"]}
            for row in a
        ]
        overlap = len({row["id"] for row in a[:top_k]} & {row["id"] for row in b[:top_k]})
        return {"a": a[:top_k], "b": b[:top_k], "changes": changes, "overlap": overlap,
                "margins": [a[0]["score"] - a[1]["score"], b[0]["score"] - b[1]["score"]]}

    def compare_image(self, record_id, top_k):
        source = self.paths[record_id - 1]
        with Image.open(source) as opened:
            photo = opened.convert("RGB")
        width, height = photo.size
        # Retain the middle 55% of each dimension before the teacher preprocessing.
        crop = photo.crop((int(width * .225), int(height * .225),
                           width - int(width * .225), height - int(height * .225)))
        inputs = [self.model.preprocess_image(source)]
        variants = [{"name": "原图", "preview": f"/images/{record_id}"}]
        for name, variant in (("灰度", ImageOps.grayscale(photo)), ("中心裁剪", crop)):
            encoded = BytesIO()
            variant.save(encoded, format="PNG")
            inputs.append(self.model.preprocess_image(encoded))
            image_data = base64.b64encode(encoded.getvalue()).decode("ascii")
            variants.append({"name": name, "preview": "data:image/png;base64," + image_data})
        queries = self.model.image_encoder(np.concatenate(inputs))
        scores = self.model.similarity(queries, self.texts)
        for entry, values in zip(variants, scores):
            order = self.ranking(values)
            entry["top"] = order[:top_k]
            entry["original_pair"] = next(row for row in order if row["id"] == record_id)
        return {"variants": variants}


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, experiments, **kwargs):
        self.experiments = experiments
        super().__init__(*args, **kwargs)

    def send_content(self, data, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, result, status=200):
        self.send_content(json.dumps(result, ensure_ascii=False).encode("utf-8"),
                          "application/json; charset=utf-8", status)

    def do_GET(self):
        if self.path == "/api/gallery":
            self.send_json(self.experiments.gallery())
            return
        static_files = {
            "/": ("index.html", "text/html; charset=utf-8"),
            "/style.css": ("style.css", "text/css; charset=utf-8"),
            "/app.js": ("app.js", "text/javascript; charset=utf-8"),
        }
        if self.path in static_files:
            filename, content_type = static_files[self.path]
            self.send_content((ASSETS / filename).read_bytes(), content_type)
            return
        for index, path in enumerate(self.experiments.paths, start=1):
            if self.path == f"/images/{index}":
                self.send_content(path.read_bytes(), "image/jpeg")
                return
        self.send_error(404)

    def do_POST(self):
        if self.path not in ("/api/compare-text", "/api/compare-image"):
            self.send_error(404)
            return
        start = time.perf_counter()
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 10000:
                raise ValueError("请求大小无效。")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("输入格式无效。")
            count = len(self.experiments.records)
            top_k = data.get("top_k")
            if type(top_k) is not int or not 1 <= top_k <= count:
                raise ValueError(f"Top-K 必须在 1 到 {count} 之间。")
            if self.path == "/api/compare-text":
                left, right = data.get("a"), data.get("b")
                if any(not isinstance(value, str) or not 1 <= len(value.strip()) <= 300
                       for value in (left, right)):
                    raise ValueError("两条描述都需要填写，每条最多 300 个字符。")
                result = self.experiments.compare_text(left.strip(), right.strip(), top_k)
            else:
                record_id = data.get("id")
                if type(record_id) is not int or not 1 <= record_id <= count:
                    raise ValueError("请选择图库中的图片。")
                result = self.experiments.compare_image(record_id, top_k)
        except (ValueError, UnicodeError) as error:
            self.send_json({"error": str(error)}, 400)
            return
        result["elapsed_ms"] = round((time.perf_counter() - start) * 1000)
        self.send_json(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not (ROOT / "openclip.npz").is_file():
        parser.error("Missing openclip.npz. See README for the checkpoint extraction command.")
    print("Loading the NumPy model and encoding the 10 gallery pairs...", flush=True)
    handler = partial(Handler, experiments=Experiments())
    with HTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"Open http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
