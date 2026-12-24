"""Face boxes and 106 landmarks for lip sync: InsightFace's SCRFD-10G detector and 2D-106 landmark model (the buffalo_l
ONNX files) run straight through onnxruntime on the CPU. No insightface package, no OpenCV: numpy and Pillow do the
resizing and the crops. The steps and numbers follow insightface's own `SCRFD` and `Landmark` classes and LatentSync's
`FaceDetector` (largest face that passes its size, shape and score checks).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

DET_SIZE = 512                 # LatentSync prepares the detector at 512 x 512
DET_THRESH = 0.5
NMS_THRESH = 0.4
STRIDES = (8, 16, 32)
ANCHORS = 2
LMK_SIZE = 192

# LatentSync's three alignment points from the 106 landmarks
LEFT_BROW = [43, 48, 49, 51, 50]
RIGHT_BROW = [101, 102, 103, 104, 105]
NOSE = [74, 77, 83, 86]


class NoFace(RuntimeError):
    """No usable face in the clip."""


def _resize(img: np.ndarray, width: int, height: int) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.fromarray(img).resize((int(width), int(height)), Image.BILINEAR))


def distance2bbox(points, distance):
    return np.stack([points[:, 0] - distance[:, 0], points[:, 1] - distance[:, 1],
                     points[:, 0] + distance[:, 2], points[:, 1] + distance[:, 3]], axis=-1)


def nms(dets: np.ndarray, thresh: float = NMS_THRESH) -> list[int]:
    x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(ovr <= thresh)[0] + 1]
    return keep


def _blob(img: np.ndarray, mean: float, std: float) -> np.ndarray:
    """cv2.dnn.blobFromImage(img, 1/std, size, (mean,)*3, swapRB=True) for an image that is already the right size."""
    arr = img[:, :, ::-1].astype(np.float32)
    arr = (arr - mean) / std
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None])


def decode_scrfd(outputs: list, det_scale: float, size: int = DET_SIZE, thresh: float = DET_THRESH) -> np.ndarray:
    """SCRFD's nine outputs (scores, boxes, keypoints for strides 8/16/32) -> (n, 5) boxes with scores, in the
    original picture's pixels, best first, overlaps removed."""
    fmc = len(STRIDES)
    outs = [o[0] if o.ndim == 3 else o for o in outputs]
    scores_list, boxes_list = [], []
    for idx, stride in enumerate(STRIDES):
        scores = outs[idx].reshape(-1)
        boxes = outs[idx + fmc].reshape(-1, 4) * stride
        side = size // stride
        centers = np.stack(np.mgrid[:side, :side][::-1], axis=-1).astype(np.float32)
        centers = (centers * stride).reshape(-1, 2)
        centers = np.stack([centers] * ANCHORS, axis=1).reshape(-1, 2)
        keep = np.where(scores >= thresh)[0]
        if keep.size == 0:
            continue
        scores_list.append(scores[keep])
        boxes_list.append(distance2bbox(centers, boxes)[keep])
    if not scores_list:
        return np.zeros((0, 5), dtype=np.float32)
    scores = np.concatenate(scores_list)
    boxes = np.concatenate(boxes_list) / det_scale
    order = scores.argsort()[::-1]
    dets = np.hstack([boxes, scores[:, None]]).astype(np.float32)[order]
    return dets[nms(dets)]


def pick_face(dets: np.ndarray, threshold: float = DET_THRESH):
    """LatentSync's rule: the largest box at least 50 x 80 px, not too wide or narrow, scored at least `threshold`."""
    best, best_size = None, 0
    for det in dets:
        x1, y1, x2, y2 = (int(v) for v in det[:4])
        w, h = x2 - x1, y2 - y1
        if w < 50 or h < 80:
            continue
        if w / h > 1.5 or w / h < 0.2:
            continue
        if det[4] < threshold:
            continue
        if w * h > best_size:
            best, best_size = det, w * h
    return best


def landmark_crop(img: np.ndarray, box) -> tuple[np.ndarray, np.ndarray]:
    """insightface's Landmark crop: the box centre, scaled so 1.5x its longer side fills 192 px. Returns the crop and
    the 2x3 matrix that maps picture pixels into it."""
    from PIL import Image

    w, h = box[2] - box[0], box[3] - box[1]
    cx, cy = (box[2] + box[0]) / 2.0, (box[3] + box[1]) / 2.0
    scale = LMK_SIZE / (max(w, h) * 1.5)
    tx, ty = LMK_SIZE / 2.0 - cx * scale, LMK_SIZE / 2.0 - cy * scale
    matrix = np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float64)
    inverse = (1.0 / scale, 0.0, -tx / scale, 0.0, 1.0 / scale, -ty / scale)  # output pixel -> picture pixel
    crop = Image.fromarray(img).transform((LMK_SIZE, LMK_SIZE), Image.AFFINE, inverse, resample=Image.BILINEAR,
                                          fillcolor=(0, 0, 0))
    return np.asarray(crop), matrix


def landmarks_from(pred: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """The landmark model's 212 numbers -> (106, 2) picture pixels."""
    pts = np.asarray(pred, dtype=np.float64).reshape(-1, 2)[-106:].copy()
    pts += 1
    pts *= LMK_SIZE // 2
    scale, tx, ty = matrix[0, 0], matrix[0, 2], matrix[1, 2]
    pts[:, 0] = (pts[:, 0] - tx) / scale
    pts[:, 1] = (pts[:, 1] - ty) / scale
    return pts


def align_points(lmk: np.ndarray) -> np.ndarray:
    """LatentSync's three alignment points: the two eyebrow centres and the nose centre (rounded, like upstream)."""
    lmk = np.round(lmk).astype(np.int64)
    return np.round([lmk[LEFT_BROW].mean(axis=0), lmk[RIGHT_BROW].mean(axis=0), lmk[NOSE].mean(axis=0)]).astype(np.float64)


class FaceFinder:
    """SCRFD + 2D-106 on the CPU. `find(frame)` -> the three alignment points, or None when no usable face is there."""

    def __init__(self, folder: str | Path, session_factory=None):
        folder = Path(folder)
        self.det_path = folder / "det_10g.onnx"
        self.lmk_path = folder / "2d106det.onnx"
        self._factory = session_factory
        self.det = None
        self.lmk = None

    def load(self) -> None:
        if self._factory is not None:
            self.det, self.lmk = self._factory(self.det_path), self._factory(self.lmk_path)
            return
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.log_severity_level = 3
        self.det = ort.InferenceSession(str(self.det_path), sess_options=options, providers=["CPUExecutionProvider"])
        self.lmk = ort.InferenceSession(str(self.lmk_path), sess_options=options, providers=["CPUExecutionProvider"])

    def detect(self, img: np.ndarray) -> np.ndarray:
        if self.det is None:
            self.load()
        h, w = img.shape[:2]
        if h / w > 1.0:
            new_h, new_w = DET_SIZE, int(DET_SIZE / (h / w))
        else:
            new_w, new_h = DET_SIZE, int(DET_SIZE * (h / w))
        det_scale = float(new_h) / h
        canvas = np.zeros((DET_SIZE, DET_SIZE, 3), dtype=np.uint8)
        canvas[:new_h, :new_w] = _resize(img, new_w, new_h)
        name = self.det.get_inputs()[0].name
        outputs = self.det.run(None, {name: _blob(canvas, 127.5, 128.0)})
        return decode_scrfd(list(outputs), det_scale)

    def landmarks(self, img: np.ndarray, box) -> np.ndarray:
        crop, matrix = landmark_crop(img, box)
        name = self.lmk.get_inputs()[0].name
        pred = self.lmk.run(None, {name: _blob(crop, 0.0, 1.0)})[0][0]
        return landmarks_from(pred, matrix)

    def find(self, img: np.ndarray):
        face = pick_face(self.detect(img))
        if face is None:
            return None
        return align_points(self.landmarks(img, face[:4]))
