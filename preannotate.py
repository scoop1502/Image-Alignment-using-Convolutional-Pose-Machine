"""
Suggest a box and keypoints for an image with a Claude vision model.  Used by annotate.py.

Two requests per image: the first finds the animal in the whole frame, the second places the
keypoints on an enlarged crop of it, because a specimen often fills only a small part of the
frame.  If the dataset already has annotated images, two of them are shown as worked examples,
so the model follows the protocol actually in use rather than only the wording of KEYPOINTS.

Only re-encoded pixels are sent: no filename, path, class or EXIF data.
Needs `pip install anthropic` (Python 3.10+) and a Claude API credential.
"""

import base64
import io
import json
import math
import threading

from PIL import Image

DEFAULT_MODEL = "claude-opus-5-5"

# The smaller of Claude's two image-size limits.  Staying inside it means no model resizes the
# image again, so the pixel coordinates that come back refer exactly to the image we sent.
MAX_EDGE, MAX_TOKENS = 1568, 1568
MAX_ENLARGE = 4
CROP_MARGIN = 0.08

# Models that accept the server-side retry on another model when a safety filter declines.
FALLBACK_MODELS = ("claude-opus-5", "claude-sonnet-5-5", "claude-fable-5")

VIEW_HELP = """\
"frontal" means the animal is seen from above or below, with both sides of the body visible.
"profile" means it is seen from the side."""

SYSTEM = """\
You annotate microscope photographs of soil invertebrates (mites, springtails, beetles and
similar) for a keypoint dataset. A person checks everything you return. All coordinates are
absolute pixels in the image they refer to, with the origin at the top left."""

BOX_PROMPT = f"""\
Find the specimen: the single animal that is the subject of this photograph, usually near the
centre. Ignore debris, plant litter and other animals.

Return the tightest box that contains the whole animal, including legs, antennae and tail, and
how it is viewed.
{VIEW_HELP}
If there is no animal, set found to false and every coordinate to 0."""

POINTS_PROMPT = """\
Place these keypoints on the animal in this {width}x{height} image. It is a {view} view.

{keypoints}

First work out which end is the head; the animal can point in any direction. "Animal's left" is
the side that would be on the left of the image if you turned it so the head pointed up.
"Widest part" is the widest part of the body itself, without legs.
{examples}
If a keypoint is outside the image, or hidden so that its position can't be judged, set visible
to false and its coordinates to 0."""


class SuggestError(Exception):
    """fatal: the same problem would affect every other image, so a batch should stop."""

    def __init__(self, message, fatal=False):
        super().__init__(message)
        self.fatal = fatal


def resized_size(width, height):
    """Largest size of the same shape that Claude accepts without resizing it."""
    def fits(w, h):
        return (math.ceil(w / 28) * 28 <= MAX_EDGE and math.ceil(h / 28) * 28 <= MAX_EDGE
                and math.ceil(w / 28) * math.ceil(h / 28) <= MAX_TOKENS)
    if fits(width, height):
        return width, height
    if height > width:
        h, w = resized_size(height, width)
        return w, h
    aspect = width / height
    lo, hi = 1, width
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if fits(mid, max(round(mid / aspect), 1)):
            lo = mid
        else:
            hi = mid
    return lo, max(round(lo / aspect), 1)


class Frame:
    """A region of an image as sent to the model, and the mapping back to the original."""

    def __init__(self, image, region=None, enlarge=1):
        x1, y1, x2, y2 = region or (0, 0, *image.size)
        self.x, self.y = x1, y1
        w, h = x2 - x1, y2 - y1
        self.size = resized_size(w * enlarge, h * enlarge)
        self.sx, self.sy = w / self.size[0], h / self.size[1]
        self.pixels = image.crop((x1, y1, x2, y2)).resize(self.size, Image.LANCZOS)

    def block(self):
        buf = io.BytesIO()
        self.pixels.save(buf, "JPEG", quality=92)
        return {"type": "image", "source": {
            "type": "base64", "media_type": "image/jpeg",
            "data": base64.standard_b64encode(buf.getvalue()).decode("ascii")}}

    def to_original(self, x, y):
        x = min(max(x, 0), self.size[0])
        y = min(max(y, 0), self.size[1])
        return [round(self.x + x * self.sx, 2), round(self.y + y * self.sy, 2)]

    def from_original(self, x, y):
        return round((x - self.x) / self.sx), round((y - self.y) / self.sy)


def crop_frame(image, box):
    w, h = image.size
    pad = CROP_MARGIN * max(box[2] - box[0], box[3] - box[1])
    region = (max(0, math.floor(box[0] - pad)), max(0, math.floor(box[1] - pad)),
              min(w, math.ceil(box[2] + pad)), min(h, math.ceil(box[3] + pad)))
    return Frame(image, region, MAX_ENLARGE)


def obj(properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


INT = {"type": "integer"}
BOX_SCHEMA = obj({"found": {"type": "boolean"},
                  "view": {"type": "string", "enum": ["frontal", "profile"]},
                  "x1": INT, "y1": INT, "x2": INT, "y2": INT})


class Annotator:
    def __init__(self, model, keypoints, view_keypoints):
        self.model = model
        self.keypoints = keypoints
        self.view_keypoints = view_keypoints
        self.client = None
        self.lock = threading.Lock()

    def connect(self):
        with self.lock:
            if self.client is None:
                try:
                    import anthropic
                except ImportError:
                    raise SuggestError("The anthropic package isn't installed. Run "
                                       "`pip install anthropic` (Python 3.10 or later), then "
                                       "restart annotate.py.", fatal=True)
                self.client = anthropic.Anthropic()
            return self.client

    def ask(self, content, schema):
        client = self.connect()
        import anthropic
        extra = {}
        if self.model.startswith(FALLBACK_MODELS):
            extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
        try:
            reply = client.beta.messages.create(
                model=self.model, max_tokens=16000, system=SYSTEM,
                output_config={"effort": "medium",
                               "format": {"type": "json_schema", "schema": schema}},
                messages=[{"role": "user", "content": content}], **extra)
        except anthropic.AuthenticationError:
            raise SuggestError("Claude rejected the API credential. Check ANTHROPIC_API_KEY or "
                               "sign in again, then restart annotate.py.", fatal=True)
        except anthropic.NotFoundError:
            raise SuggestError(f"Claude has no model called {self.model}.", fatal=True)
        except anthropic.RateLimitError:
            raise SuggestError("Claude's rate limit was reached. Wait a minute and try again.",
                               fatal=True)
        except anthropic.APIStatusError as exc:
            raise SuggestError(f"Claude returned an error: {exc.message}", fatal=True)
        except anthropic.APIConnectionError:
            raise SuggestError("Couldn't reach Claude. Check your internet connection.",
                               fatal=True)
        except (anthropic.AnthropicError, TypeError) as exc:
            # The SDK raises one of these, before sending anything, when it finds no credential.
            if "auth" not in str(exc).lower() and "credential" not in str(exc).lower():
                raise
            raise SuggestError("No Claude API credential found. Sign in with `ant auth login` or "
                               "set ANTHROPIC_API_KEY, then restart annotate.py.", fatal=True)
        if reply.stop_reason == "refusal":
            raise SuggestError("Claude declined to process this image.")
        if reply.stop_reason == "max_tokens":
            raise SuggestError("Claude's answer was cut off. Try this image again.")
        try:
            return json.loads("".join(b.text for b in reply.content if b.type == "text"))
        except ValueError:
            raise SuggestError("Claude's answer couldn't be read. Try this image again.")

    def find_box(self, image):
        frame = Frame(image)
        w, h = frame.size
        found = self.ask([frame.block(), {"type": "text", "text":
                         f"This image is {w}x{h} pixels.\n\n{BOX_PROMPT}"}], BOX_SCHEMA)
        x1, y1 = frame.to_original(found["x1"], found["y1"])
        x2, y2 = frame.to_original(found["x2"], found["y2"])
        if not found["found"] or x2 - x1 < 8 or y2 - y1 < 8:
            raise SuggestError("No animal found in this image.")
        return [x1, y1, x2, y2], found["view"]

    def place_points(self, image, box, view, examples):
        """examples: [(image, box, {id: (x, y)}), ...], all of the same view."""
        ids = self.view_keypoints[view]
        content = []
        for n, (ex_image, ex_box, ex_points) in enumerate(examples, 1):
            frame = crop_frame(ex_image, ex_box)
            answer = {str(k): dict(zip("xy", frame.from_original(*ex_points[k]))) for k in ids}
            content += [{"type": "text", "text": f"Worked example {n}:"}, frame.block(),
                        {"type": "text", "text": "Placed by a person: " + json.dumps(answer)}]
        if content:
            # Every image in a batch shares these, so they are billed at the cached rate.
            content[-1]["cache_control"] = {"type": "ephemeral"}

        frame = crop_frame(image, box)
        content += [frame.block(), {"type": "text", "text": POINTS_PROMPT.format(
            width=frame.size[0], height=frame.size[1], view=view,
            keypoints="\n".join(f"{k}: {self.keypoints[k]}" for k in ids),
            examples="\nThe worked examples show how people place these points in this dataset. "
                     "Where they\ndisagree with the descriptions above, follow the examples.\n"
                     if examples else "")}]
        answer = self.ask(content, obj({
            str(k): obj({"visible": {"type": "boolean"}, "x": INT, "y": INT}) for k in ids}))
        return {k: frame.to_original(p["x"], p["y"]) for k, p in answer.items() if p["visible"]}

    def suggest(self, image, box, view, view_fixed, examples_for):
        """box may be None; view is replaced by the model's unless view_fixed."""
        if box is None:
            box, seen = self.find_box(image)
            view = view if view_fixed else seen
        return {"box": box, "view": view,
                "points": self.place_points(image, box, view, examples_for(view))}
