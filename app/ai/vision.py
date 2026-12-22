"""Crop image classifier served from a TFLite model.

Train the model with scripts/train_crop_classifier.py on the
src/Components/Agricultural-crops photo set. Until a model file exists the
endpoint answers 503 rather than guessing.

The model is local and pinned: its SHA-256 must match the one in the settings, so a
swapped or tampered model file is refused instead of being run.
"""
import hashlib
import hmac
import io
import json
import logging
import threading
from pathlib import Path

import numpy as np
from PIL import Image

from app.core.config import get_settings

log = logging.getLogger("vision")


class ModelNotReady(RuntimeError):
    pass


def read_verified(path: str, sha256: str) -> bytes:
    """The file's bytes, only if they are exactly the ones reviewed and pinned."""
    data = Path(path).read_bytes()
    if not hmac.compare_digest(hashlib.sha256(data).hexdigest(), sha256.lower()):
        log.error("model file %s does not match its pinned SHA-256; refusing to load it", Path(path).name)
        raise ModelNotReady("The crop classifier is unavailable.")
    return data


class Classifier:
    def __init__(self, model_path: str, labels_path: str, model_sha256: str, labels_sha256: str):
        model = read_verified(model_path, model_sha256)
        meta = json.loads(read_verified(labels_path, labels_sha256))
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:  # pragma: no cover
            from tflite_runtime.interpreter import Interpreter  # type: ignore
        self.labels: list[str] = meta["labels"]
        self.version: str = meta.get("version", "unknown")
        self.size: int = int(meta.get("image_size", 224))
        self._interp = Interpreter(model_content=model)  # the verified bytes, not the path again
        self._interp.allocate_tensors()
        self._in = self._interp.get_input_details()[0]
        self._out = self._interp.get_output_details()[0]
        self._lock = threading.Lock()  # TFLite interpreters are not thread-safe

    def predict(self, image_bytes: bytes, top_k: int = 3) -> list[tuple[str, float]]:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((self.size, self.size))
        x = np.asarray(img, dtype=np.float32)[None, ...]  # model includes its own preprocessing layer
        with self._lock:
            self._interp.set_tensor(self._in["index"], x)
            self._interp.invoke()
            probs = self._interp.get_tensor(self._out["index"])[0]
        order = np.argsort(probs)[::-1][:top_k]
        return [(self.labels[i], float(probs[i])) for i in order]


_classifier: Classifier | None = None
_lock = threading.Lock()


def get_classifier() -> Classifier:
    global _classifier
    with _lock:
        if _classifier is None:
            s = get_settings()
            if not (Path(s.vision_model_path).exists() and Path(s.vision_labels_path).exists()):
                raise ModelNotReady("The crop classifier has not been trained yet.")
            _classifier = Classifier(s.vision_model_path, s.vision_labels_path,
                                     s.vision_model_sha256, s.vision_labels_sha256)
        return _classifier
