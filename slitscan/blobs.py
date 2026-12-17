from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class Blob:
    start: int
    end: int
    left: int
    right: int
    colour: tuple

    @property
    def duration(self):
        return self.end - self.start


def empty_road(strip, window):
    background = np.empty(strip.shape, dtype=np.float32)
    for start in range(0, len(strip), window):
        nearby = strip[max(0, start - window // 2):start + window + window // 2]
        background[start:start + window] = np.median(nearby, axis=0)
    return background


def road_change(strip, fps, window_s=20):
    smooth = ndimage.gaussian_filter(strip.astype(np.float32), (0.7, 1.0, 0))
    change = smooth - empty_road(smooth, max(1, int(window_s * fps)))
    change -= np.median(change, axis=1, keepdims=True)
    return np.abs(change)


def moving_mask(change, floor=14):
    noise = 1.4826 * np.median(change)
    mask = change.max(axis=2) > max(floor, 5 * noise)
    pad = 4
    padded = np.pad(mask, pad)
    closed = ndimage.binary_closing(padded, np.ones((5, 5)))
    opened = ndimage.binary_opening(closed, np.ones((2, 3)))
    return opened[pad:-pad, pad:-pad]


def half_height_times(change, times, places):
    profile = np.median(change[times, places].max(axis=2), axis=1)
    strong = np.flatnonzero(profile >= np.percentile(profile, 75) / 2)
    return times.start + int(strong[0]), times.start + int(strong[-1]) + 1


def find_blobs(strip, change, mask, min_width=5, min_frames=2):
    labels, _ = ndimage.label(mask, np.ones((3, 3)))
    blobs = []
    for number, (times, places) in enumerate(ndimage.find_objects(labels), start=1):
        touches_edge = times.start == 0 or times.stop == len(mask)
        small = (places.stop - places.start < min_width
                 or times.stop - times.start < min_frames)
        if touches_edge or small:
            continue
        inside = labels[times, places] == number
        colour = tuple(np.median(strip[times, places][inside], axis=0))
        start, end = half_height_times(change, times, places)
        blobs.append(Blob(start, end, places.start, places.stop, colour))
    return sorted(blobs, key=lambda blob: blob.start)
