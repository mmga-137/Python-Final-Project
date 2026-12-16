"""Local image search and comparisons using the course NumPy OpenCLIP model."""
import argparse
import base64
from functools import lru_cache, partial
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
import time
import webbrowser

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
from PIL import Image, ImageOps

from clip import CLIP

ROOT = Path(__file__).resolve().parent
GALLERY = ROOT / "demo_data"
ASSETS = ROOT / "workbench_ui"
INDEX = ROOT / "lens_gallery" / "index.npz"


class Experiments:
    def __init__(self):
        self.model = CLIP()
        if INDEX.is_file():
            with np.load(INDEX, allow_pickle=False) as cache:
                self.records = json.loads(str(cache["records"]))
                self.images, self.texts = cache["images"], cache["texts"]
            self.paths = [ROOT / row["image"] for row in self.records]
            if (len(self.paths) != 500 or self.images.shape != (500, 512)
                    or self.texts.shape != (500, 512) or not all(p.is_file() for p in self.paths)):
                raise ValueError("Incomplete Lens gallery. Run python tools/build_gallery.py")
            return
        data = json.loads((GALLERY / "cases.json").read_text(encoding="utf-8"))
        self.records = data["gallery"]
        self.paths = [GALLERY / row["image"] for row in self.records]
        pixels = np.concatenate([self.model.preprocess_image(path) for path in self.paths])
        self.images = self.model.image_encoder(pixels)
        self.texts = self.model.encode_text([row["text"] for row in self.records])

    def gallery(self):
        return [
            {"id": index, "image": f"/images/{index}", "headline": row["headline"],
             "caption": row["caption"], "category": row.get("category", "样例")}
            for index, row in enumerate(self.records, start=1)
        ]

    def ranking(self, scores):
        """把模型返回的数组下标转换成网页使用的图片编号和排名。"""
        ordered_indices = self.model.rank(scores)
        matches = []
        for rank, index in enumerate(ordered_indices, start=1):
            # 数组从 0 开始，图库编号从 1 开始。例如下标 71 对应图 72。
            match = {
                "id": int(index) + 1,
                "score": float(scores[index]),
                "rank": rank,
            }
            matches.append(match)
        return matches

    @lru_cache(maxsize=1)
    def text_scores(self, query):
        """文搜图。只编码新输入的句子，图库中的图像向量已经算好。"""
        text_vector = self.model.encode_text(query)
        score_matrix = self.model.similarity(self.images, text_vector)

        # 一句话对应一列。每张图只取这一行的第 0 个分数，交给前端排序。
        scores = []
        for image_row in score_matrix:
            scores.append(float(image_row[0]))
        return scores

    def captions(self, record_id):
        """图搜文。取出一张图的向量，与所有新闻文本比较。"""
        index = record_id - 1
        # 切片包含起点，不包含终点。图 72 对应 [71:72]，保留一行。
        # 直接取 self.images[71] 只得到一维数组，不能保留 [1, 512] 的形状。
        image_batch = self.images[index:index + 1]
        score_matrix = self.model.similarity(image_batch, self.texts)
        text_scores = score_matrix[0]
        matches = self.ranking(text_scores)
        return {"matches": matches}

    def search(self, query, reference):
        """先各自打分，再由浏览器按滑块权重重新排序。"""
        by_text = None
        if query:
            by_text = self.text_scores(query)

        by_image = None
        if reference is not None:
            reference_index = reference - 1
            reference_vector = self.images[reference_index]
            image_scores = self.images @ reference_vector
            by_image = image_scores.tolist()

        candidates = []
        for index in range(len(self.records)):
            record_id = index + 1
            if record_id == reference:
                # 搜相似图片时，排除参考图本身。
                continue

            candidate = {"id": record_id, "text": None, "image": None}
            if by_text is not None:
                candidate["text"] = by_text[index]
            if by_image is not None:
                candidate["image"] = by_image[index]
            candidates.append(candidate)

        return {"candidates": candidates}

    def compare_text(self, left, right, top_k):
        query = self.model.encode_text([left, right])
        scores = self.model.similarity(self.images, query)
        # 每行对应一张图片，两列分别来自左、右两条描述。
        left_scores = []
        right_scores = []
        for row in scores:
            left_scores.append(row[0])
            right_scores.append(row[1])
        a = self.ranking(left_scores)
        b = self.ranking(right_scores)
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
    # Browsers can pre-open connections without sending a request.
    timeout = 15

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
        if self.path == "/api/ready":
            self.send_json({"app": "Lens", "ready": True})
            return
        if self.path == "/api/gallery":
            self.send_json(self.experiments.gallery())
            return
        static_files = {
            "/": ("index.html", "text/html; charset=utf-8"),
            "/style.css": ("style.css", "text/css; charset=utf-8"),
            "/app.js": ("app.js", "text/javascript; charset=utf-8"),
            "/vendor/motion.js": ("vendor/motion.js", "text/javascript; charset=utf-8"),
            "/vendor/motion.LICENSE.txt": ("vendor/motion.LICENSE.txt", "text/plain; charset=utf-8"),
        }
        if self.path in static_files:
            filename, content_type = static_files[self.path]
            self.send_content((ASSETS / filename).read_bytes(), content_type)
            return
        prefix, _, number = self.path.rpartition("/")
        if prefix == "/images" and number.isdecimal() and len(number) <= 3:
            index = int(number) - 1
            if 0 <= index < len(self.experiments.paths):
                self.send_content(self.experiments.paths[index].read_bytes(), "image/jpeg")
                return
        self.send_error(404)

    def do_POST(self):
        if self.path not in ("/api/search", "/api/captions", "/api/compare-text", "/api/compare-image"):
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
            if self.path.startswith("/api/compare-"):
                top_k = data.get("top_k")
                if type(top_k) is not int or not 1 <= top_k <= count:
                    raise ValueError(f"Top-K 必须在 1 到 {count} 之间。")
            if self.path == "/api/search":
                query, reference = data.get("query", ""), data.get("reference")
                if not isinstance(query, str) or len(query) > 300:
                    raise ValueError("请输入不超过 300 个字符的描述。")
                if reference is not None and (type(reference) is not int or not 1 <= reference <= count):
                    raise ValueError("请选择图库中的参考图。")
                if not query.strip() and reference is None:
                    raise ValueError("请输入描述或选择一张参考图。")
                result = self.experiments.search(query.strip(), reference)
            elif self.path == "/api/compare-text":
                left, right = data.get("a"), data.get("b")
                if any(not isinstance(value, str) or not 1 <= len(value.strip()) <= 300
                       for value in (left, right)):
                    raise ValueError("两条描述都需要填写，每条最多 300 个字符。")
                result = self.experiments.compare_text(left.strip(), right.strip(), top_k)
            else:
                record_id = data.get("id")
                if type(record_id) is not int or not 1 <= record_id <= count:
                    raise ValueError("请选择图库中的图片。")
                if self.path == "/api/captions":
                    result = self.experiments.captions(record_id)
                else:
                    result = self.experiments.compare_image(record_id, top_k)
        except (ValueError, UnicodeError) as error:
            self.send_json({"error": str(error)}, 400)
            return
        result["elapsed_ms"] = round((time.perf_counter() - start) * 1000)
        self.send_json(result)


def already_running(port):
    connection = HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        connection.request("GET", "/api/ready")
        response = connection.getresponse()
        return response.status == 200 and json.loads(response.read(512)) == {"app": "Lens", "ready": True}
    except (OSError, HTTPException, ValueError):
        return False
    finally:
        connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open Lens in the default browser")
    args = parser.parse_args()
    if args.open and already_running(args.port):
        webbrowser.open(f"http://127.0.0.1:{args.port}/")
        return
    if not (ROOT / "openclip.npz").is_file():
        parser.error("Missing openclip.npz. See README for the checkpoint extraction command.")
    print("Loading the NumPy model and gallery...", flush=True)
    experiments = Experiments()
    print(f"Loaded {len(experiments.records)} gallery pairs.", flush=True)
    handler = partial(Handler, experiments=experiments)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Open {url}", flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
