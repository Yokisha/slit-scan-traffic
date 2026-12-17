from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from slitscan.blobs import find_blobs, moving_mask, road_change

IMPOSSIBLE = 1e6
TWO_WHEELER_MAX_M = 3.0
CAR_MAX_M = 6.5


@dataclass(frozen=True)
class Vehicle:
    time_s: float
    position: float
    direction: str
    speed_kmh: float | None
    length_m: float | None
    kind: str


def overlap_share(first, second):
    shared = min(first.right, second.right) - max(first.left, second.left)
    return max(0, shared) / min(first.right - first.left, second.right - second.left)


def frame_lag(first, second):
    return ((second.start - first.start) + (second.end - first.end)) / 2


def pair_cost(first, second, fps, distance_m, slowest=1.5, fastest=35):
    lag_s = abs(frame_lag(first, second)) / fps
    if overlap_share(first, second) < 0.5:
        return IMPOSSIBLE
    if not distance_m / fastest <= lag_s <= distance_m / slowest:
        return IMPOSSIBLE
    colour = np.linalg.norm(np.subtract(first.colour, second.colour)) / 100
    duration = abs(np.log(first.duration / second.duration))
    return colour + duration + lag_s / 4


def pair_blobs(blobs_a, blobs_b, fps, distance_m):
    if not blobs_a or not blobs_b:
        return {}
    costs = np.array([[pair_cost(a, b, fps, distance_m) for b in blobs_b] for a in blobs_a])
    rows, columns = linear_sum_assignment(costs)
    return {int(r): int(c) for r, c in zip(rows, columns) if costs[r, c] < IMPOSSIBLE}


def kind_from_length(length_m):
    if length_m < TWO_WHEELER_MAX_M:
        return "two-wheeler"
    return "car" if length_m < CAR_MAX_M else "large"


def measure(strip_a, strip_b, fps, distance_m):
    change_a, change_b = road_change(strip_a, fps), road_change(strip_b, fps)
    mask_a, mask_b = moving_mask(change_a), moving_mask(change_b)
    blobs_a = find_blobs(strip_a, change_a, mask_a)
    blobs_b = find_blobs(strip_b, change_b, mask_b)
    pairs = pair_blobs(blobs_a, blobs_b, fps, distance_m)
    vehicles = []
    for index, blob in enumerate(blobs_a):
        time_s, position = blob.start / fps, (blob.left + blob.right) / 2
        if index not in pairs:
            vehicles.append(Vehicle(time_s, position, "unknown", None, None, "unknown"))
            continue
        lag = frame_lag(blob, blobs_b[pairs[index]])
        speed = distance_m / (abs(lag) / fps)
        length = speed * blob.duration / fps
        vehicles.append(Vehicle(time_s, position, "A to B" if lag > 0 else "B to A",
                                speed * 3.6, length, kind_from_length(length)))
    return vehicles, blobs_a, mask_a
