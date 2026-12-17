"""
Local web app for annotating keypoints on new images.

    python annotate.py                              # images from data/images/inference
    python annotate.py --images path/to/new/images

Work is autosaved to <data>/annotations.json.  "Add to training set" in the app copies each
finished image to <data>/images/default/<Class>_<n>.<ext> and merges its annotation into
<data>/kp_data.pkl, the file insect_dataset.py reads (the previous pickle is kept as a backup).

Needs only Pillow on top of the standard library.  The optional "Pre-annotate" feature, which
asks a Claude vision model for a first draft, also needs `pip install anthropic` and a Claude
API credential; see preannotate.py.
"""

import argparse
import io
import json
import math
import os
import pickle
import re
import shutil
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from PIL import Image

import preannotate

# What the annotator is told to click, by 8-point ID.  4-8 were read off the ground-truth plots
# in Inference.ipynb; 1-3 are NOT recorded anywhere in this repository and are inferred from
# kp_6map8 (3 is the partner of 2, as 7 is of 5).  Edit these to match your protocol.
KEYPOINTS = {
    1: "Front tip of head",
    2: "Head, animal's left",
    3: "Head, animal's right",
    4: "Head meets body",
    5: "Widest part, animal's left",
    6: "Widest part, centre",
    7: "Widest part, animal's right",
    8: "Rear tip of body",
}

# Profile annotations are stored with their own 1-6 numbering.  This must stay identical to
# kp_6map8 in insect_dataset.py, which undoes it at load time.
KP_6MAP8 = {1: 1, 2: 2, 3: 4, 4: 6, 5: 5, 6: 8}

VIEW_KEYPOINTS = {"frontal": list(range(1, 9)), "profile": sorted(KP_6MAP8.values())}

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
BROWSER_FORMATS = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}
CLASS_RE = re.compile(r"[A-Za-z0-9-]+")     # no "_": the loader splits the class off there
PAGE = Path(__file__).resolve().parent / "annotator.html"
MAX_JSON = 1 << 20
MAX_UPLOAD = 200 << 20


class BadRequest(Exception):
    pass


def write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def class_of(filename):
    return os.path.basename(filename).split("_")[0]


def clean_annotation(raw):
    """Validate an annotation from the browser and return it in canonical form."""
    def number(v):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise BadRequest("coordinates must be finite numbers")
        return round(float(v), 2)

    if not isinstance(raw, dict) or raw.get("view") not in VIEW_KEYPOINTS:
        raise BadRequest("invalid annotation")
    cls = raw.get("cls") or ""
    if cls and not (isinstance(cls, str) and CLASS_RE.fullmatch(cls)):
        raise BadRequest("class may only contain letters, digits and hyphens")

    box = raw.get("box")
    if box is not None:
        if not isinstance(box, list) or len(box) != 4:
            raise BadRequest("box must be [x1, y1, x2, y2]")
        box = [number(v) for v in box]
        if box[2] <= box[0] or box[3] <= box[1]:
            raise BadRequest("box is empty")

    points = {}
    for key, xy in (raw.get("points") or {}).items():
        if key not in {str(k) for k in KEYPOINTS} or not isinstance(xy, list) or len(xy) != 2:
            raise BadRequest("invalid keypoint")
        points[key] = [number(v) for v in xy]
    return {"view": raw["view"], "cls": cls, "box": box, "points": points,
            "skipped": bool(raw.get("skipped")),
            # Drafted by a model and not yet accepted by a person.
            "suggested": bool(raw.get("suggested"))}


def is_complete(ann):
    return bool(not ann["skipped"] and not ann.get("suggested") and ann["cls"] and ann["box"]
                and all(str(k) in ann["points"] for k in VIEW_KEYPOINTS[ann["view"]]))


def to_training_points(ann):
    """Annotation -> the [(x, y, id), ...] list stored in kp_data.pkl."""
    if ann["view"] == "frontal":
        ids = {k: k for k in KEYPOINTS}
    else:
        ids = KP_6MAP8
    return [(*ann["points"][str(full)], raw) for raw, full in sorted(ids.items())]


class Store:
    def __init__(self, images_dir, data_dir):
        self.images_dir = images_dir.resolve()
        self.data_dir = data_dir.resolve()
        self.default_dir = self.data_dir / "images" / "default"
        self.pkl_path = self.data_dir / "kp_data.pkl"
        self.json_path = self.data_dir / "annotations.json"
        self.lock = threading.Lock()
        self.images_dir.mkdir(parents=True, exist_ok=True)
        # Keyed by absolute path so that several --images folders can share one file.
        self.annotations = {}
        if self.json_path.exists():
            self.annotations = json.loads(self.json_path.read_text(encoding="utf-8"))

    # -- images ---------------------------------------------------------------------------

    def names(self):
        found = []
        for root, _, files in os.walk(self.images_dir):
            for f in files:
                if f.lower().endswith(IMAGE_EXTS):
                    found.append((Path(root) / f).relative_to(self.images_dir).as_posix())
        return sorted(found, key=lambda n: [int(t) if t.isdigit() else t.lower()
                                            for t in re.split(r"(\d+)", n)])

    def resolve(self, name):
        path = (self.images_dir / name).resolve()
        if self.images_dir not in path.parents or path.suffix.lower() not in IMAGE_EXTS \
                or not path.is_file():
            raise BadRequest(f"no such image: {name}")
        return path

    def image_bytes(self, name):
        """
        Image data the browser will display with the same pixel grid PIL gives the training
        code.  Browsers honour EXIF rotation and PIL's Image.open does not, so an image
        carrying an orientation tag is re-encoded without it; otherwise every click on it
        would be recorded in a rotated frame.  TIFF and BMP are converted too.
        """
        path = self.resolve(name)
        with Image.open(path) as im:
            if im.format in BROWSER_FORMATS and im.getexif().get(274, 1) == 1:
                return path.read_bytes(), BROWSER_FORMATS[im.format]
            pixels = Image.new("RGB", im.size)      # a fresh image carries no EXIF
            pixels.paste(im.convert("RGB"))
            buf = io.BytesIO()
            pixels.save(buf, "PNG", compress_level=1)
            return buf.getvalue(), "image/png"

    def upload(self, filename, data):
        filename = re.sub(r"[^\w.\- ]", "-", os.path.basename(filename.replace("\\", "/")))
        stem, ext = os.path.splitext(filename)
        if not stem or ext.lower() not in IMAGE_EXTS:
            raise BadRequest(f"{filename}: not a supported image type")
        try:
            with Image.open(io.BytesIO(data)) as im:
                im.verify()
        except Exception:
            raise BadRequest(f"{filename}: not a readable image")
        with self.lock:
            target, n = self.images_dir / filename, 1
            while target.exists():
                target, n = self.images_dir / f"{stem}-{n}{ext}", n + 1
            target.write_bytes(data)
        return target.name

    # -- annotations ----------------------------------------------------------------------

    def key(self, name):
        return (self.images_dir / name).resolve().as_posix()

    def load_pickle(self):
        if not self.pkl_path.exists():
            return {"images": [], "boxes": [], "points": [], "skip_list": []}
        with open(self.pkl_path, "rb") as handle:
            return pickle.load(handle)

    def state(self):
        with self.lock:
            known = {class_of(f) for f in self.load_pickle()["images"]}
            known |= {a["cls"] for a in self.annotations.values() if a["cls"]}
            images = []
            for name in self.names():
                # A class folder is an explicit label.  A filename prefix is trusted only if
                # that class already exists, or IMG_0001.jpg would become class "IMG".
                folder, prefix = name.split("/")[0], class_of(name)
                guess = ""
                if "/" in name and CLASS_RE.fullmatch(folder):
                    guess = folder
                elif prefix in known:
                    guess = prefix
                parts = {p.lower() for p in name.split("/")[:-1]}
                view = ("profile" if parts & {"profile", "lateral"} else
                        "frontal" if parts & {"frontal", "dorsal"} else None)
                images.append({"name": name, "guess": guess, "view_guess": view,
                               "ann": self.annotations.get(self.key(name))})
            return {"images": images, "classes": sorted(known), "keypoints": KEYPOINTS,
                    "views": VIEW_KEYPOINTS, "images_dir": str(self.images_dir),
                    "default_dir": str(self.default_dir), "pkl": str(self.pkl_path)}

    def save_json(self):
        write_atomic(self.json_path, json.dumps(self.annotations, indent=1).encode("utf-8"))

    def save(self, name, raw):
        self.resolve(name)
        new = clean_annotation(raw)
        with self.lock:
            old = self.annotations.get(self.key(name), {})
            # exported: filename in images/default.  dirty: edited since it was exported.
            if old.get("exported"):
                changed = any(old.get(k, False) != new[k] for k in new)
                new["exported"] = old["exported"]
                new["dirty"] = bool(old.get("dirty") or changed)
            self.annotations[self.key(name)] = new
            self.save_json()
            return new

    def boxes(self):
        """Hand-drawn boxes in the format infer_unlabeled.py --box-mode file reads."""
        with self.lock:
            anns = {n: self.annotations.get(self.key(n)) for n in self.names()}
        return {n: a["box"] for n, a in anns.items()
                if a and a["box"] and not a["skipped"] and not a.get("suggested")}

    # -- suggestions ----------------------------------------------------------------------

    def examples(self, view, count=2):
        """Annotated training images of this view, from different classes where possible."""
        with self.lock:
            data = self.load_pickle()
        wanted = 8 if view == "frontal" else 6
        skip = set(data["skip_list"])
        first, rest, seen = [], [], set()
        for i, name in enumerate(data["images"]):
            if i in skip or len(data["points"][i]) != wanted:
                continue
            (rest if class_of(name) in seen else first).append(i)
            seen.add(class_of(name))
        found = []
        for i in first + rest:
            path = self.default_dir / data["images"][i]
            if len(found) == count:
                break
            if not path.is_file():
                continue
            with Image.open(path) as im:
                image = im.convert("RGB")
            points = {int(k) if wanted == 8 else KP_6MAP8[int(k)]: (float(x), float(y))
                      for x, y, k in data["points"][i]}
            found.append((image, [float(v) for v in data["boxes"][i][0]], points))
        return found

    def suggest(self, name, raw, annotator):
        """Draft a box and points.  Nothing is saved: the page applies it and saves as usual."""
        ann = clean_annotation(raw)
        with Image.open(self.resolve(name)) as im:
            image = im.convert("RGB")
        return annotator.suggest(image, ann["box"], ann["view"], bool(raw.get("view_fixed")),
                                 self.examples)

    # -- export ---------------------------------------------------------------------------

    def next_name(self, cls, ext, taken):
        pattern = re.compile(re.escape(cls) + r"_(\d+)\.")
        used = [int(m.group(1)) for m in map(pattern.match, taken) if m]
        name = f"{cls}_{max(used, default=0) + 1:06d}{ext}"
        taken.add(name)
        return name

    def export(self):
        with self.lock:
            data = self.load_pickle()
            index = {f: i for i, f in enumerate(data["images"])}
            skip = set(data["skip_list"])
            self.default_dir.mkdir(parents=True, exist_ok=True)
            taken = {os.path.basename(f) for f in data["images"]} | set(os.listdir(self.default_dir))
            added = updated = withdrawn = 0
            obsolete = []
            exported = []       # (annotation, filename), applied once the pickle is written

            for name in self.names():
                ann = self.annotations.get(self.key(name))
                if not ann or (ann.get("exported") and not ann.get("dirty")):
                    continue
                previous = ann.get("exported")
                i = index.get(previous)

                if ann["skipped"] and i is not None:
                    # skip_list holds positions, so drop the entry that way, not by deleting it.
                    skip.add(i)
                    exported.append((ann, previous))
                    withdrawn += 1
                    continue
                if not is_complete(ann):
                    continue

                src = self.resolve(name)
                if self.default_dir in src.parents:
                    target = src.relative_to(self.default_dir).as_posix()
                    if class_of(target) != ann["cls"]:
                        raise BadRequest(f"{name} is already in images/default, where the class "
                                         f"comes from the filename; it cannot be {ann['cls']}")
                    i = index.get(target)
                elif previous and class_of(previous) == ann["cls"]:
                    target = previous
                else:
                    target = self.next_name(ann["cls"], src.suffix.lower(), taken)
                    if previous:
                        obsolete.append(self.default_dir / previous)
                if (self.default_dir / target).resolve() != src:
                    shutil.copyfile(src, self.default_dir / target)

                if i is None:
                    i = len(data["images"])
                    for k in ("images", "boxes", "points"):
                        data[k].append(None)
                    added += 1
                else:
                    updated += 1
                data["images"][i] = target
                data["boxes"][i] = [tuple(ann["box"])]
                data["points"][i] = to_training_points(ann)
                index[target] = i
                skip.discard(i)
                exported.append((ann, target))

            backup = None
            if added or updated or withdrawn:
                data["skip_list"] = sorted(skip)
                if self.pkl_path.exists():
                    backup = self.pkl_path.with_name(
                        f"kp_data.{time.strftime('%Y%m%d-%H%M%S')}.bak.pkl")
                    shutil.copyfile(self.pkl_path, backup)
                write_atomic(self.pkl_path, pickle.dumps(data, protocol=4))
                for ann, target in exported:
                    ann["exported"], ann["dirty"] = target, False
                self.save_json()
                for path in obsolete:
                    if path.exists():
                        path.unlink()
            return {"added": added, "updated": updated, "withdrawn": withdrawn,
                    "total": len(data["images"]) - len(skip),
                    "backup": backup.name if backup else None}


class Server(ThreadingHTTPServer):
    # On Windows address reuse lets a second copy bind the same port without an error.
    allow_reuse_address = os.name != "nt"


class Handler(BaseHTTPRequestHandler):
    store = None
    annotator = None

    def log_message(self, *args):
        pass

    def send(self, body, ctype="application/json", status=200, headers=()):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in headers:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def handle_request(self, method):
        try:
            # Refuse other sites reaching this server through the user's browser.
            port = self.server.server_address[1]
            hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            origin = self.headers.get("Origin")
            if self.headers.get("Host") not in hosts or \
                    (origin and origin not in {f"http://{h}" for h in hosts}):
                return self.send({"error": "forbidden"}, status=403)
            url = urlsplit(self.path)
            name = parse_qs(url.query).get("name", [""])[0]
            self.route(method, url.path, name)
        except BadRequest as exc:
            self.send({"error": str(exc)}, status=400)
        except preannotate.SuggestError as exc:
            self.send({"error": str(exc), "fatal": exc.fatal}, status=502)
        except (ConnectionError, TimeoutError):
            pass
        except Exception as exc:
            print(f"[error] {method} {self.path}: {exc!r}")
            self.send({"error": f"{type(exc).__name__}: {exc}"}, status=500)

    def body(self, limit):
        length = int(self.headers.get("Content-Length") or 0)
        if length > limit:
            self.close_connection = True
            raise BadRequest("file is too large")
        return self.rfile.read(length)

    def json_body(self):
        try:
            return json.loads(self.body(MAX_JSON))
        except ValueError:
            raise BadRequest("invalid JSON")

    def route(self, method, path, name):
        store = self.store
        if (method, path) == ("GET", "/"):
            self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
        elif (method, path) == ("GET", "/api/state"):
            self.send({**store.state(), "model": self.annotator.model})
        elif (method, path) == ("GET", "/api/image"):
            self.send(*store.image_bytes(name))
        elif (method, path) == ("GET", "/api/boxes.json"):
            self.send(json.dumps(store.boxes(), indent=1).encode("utf-8"), headers=[
                ("Content-Disposition", 'attachment; filename="boxes.json"')])
        elif (method, path) == ("POST", "/api/annotation"):
            self.send(store.save(name, self.json_body()))
        elif (method, path) == ("POST", "/api/suggest"):
            self.send(store.suggest(name, self.json_body(), self.annotator))
        elif (method, path) == ("POST", "/api/upload"):
            self.send({"name": store.upload(name, self.body(MAX_UPLOAD))})
        elif (method, path) == ("POST", "/api/export"):
            self.send(store.export())
        else:
            self.send({"error": "not found"}, status=404)

    def do_GET(self):
        self.handle_request("GET")

    def do_POST(self):
        self.handle_request("POST")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data"),
                        help="dataset root holding kp_data.pkl and images/default")
    parser.add_argument("--images", type=Path, default=None,
                        help="folder of new images, searched recursively "
                             "(default: <data>/images/inference)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--vlm-model", default=preannotate.DEFAULT_MODEL,
                        help="Claude model used by Pre-annotate (default: %(default)s)")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    Handler.store = Store(args.images or args.data / "images" / "inference", args.data)
    Handler.annotator = preannotate.Annotator(args.vlm_model, KEYPOINTS, VIEW_KEYPOINTS)
    try:
        server = Server(("127.0.0.1", args.port), Handler)
    except OSError as exc:
        raise SystemExit(f"[error] cannot use port {args.port} ({exc}); try --port {args.port + 1}")
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Annotating {Handler.store.images_dir}\nOpen {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. Your annotations are saved.")


if __name__ == "__main__":
    main()
