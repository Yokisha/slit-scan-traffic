import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Gate:
    line_a: tuple
    line_b: tuple
    distance_m: float

    def __post_init__(self):
        if self.distance_m <= 0:
            raise ValueError("distance_m must be positive")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))


def line_points(line):
    (x1, y1), (x2, y2) = line
    count = int(round(np.hypot(x2 - x1, y2 - y1))) + 1
    return (np.linspace(x1, x2, count, dtype=np.float32)[None],
            np.linspace(y1, y2, count, dtype=np.float32)[None])


def video_frames(path):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"cannot open video: {path}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not fps > 0:
        capture.release()
        raise ValueError("the video does not state its frame rate")

    def frames():
        try:
            while True:
                found, frame = capture.read()
                if not found:
                    return
                yield frame
        finally:
            capture.release()

    return fps, frames()


def scan(frames, gate):
    points = [line_points(gate.line_a), line_points(gate.line_b)]
    strips = ([], [])
    for frame in frames:
        for strip, (xs, ys) in zip(strips, points):
            strip.append(cv2.remap(frame, xs, ys, cv2.INTER_LINEAR)[0])
    if not strips[0]:
        raise ValueError("the video has no frames")
    return np.stack(strips[0]), np.stack(strips[1])
