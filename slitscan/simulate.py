from dataclasses import dataclass

import cv2
import numpy as np

from slitscan.gate import Gate

WIDTH, HEIGHT, FPS = 240, 360, 25
PIXELS_PER_M = 12
LANE_CENTRES = [40, 92, 148, 200]
GATE = Gate(line_a=((10, 150), (230, 150)), line_b=((10, 198), (230, 198)), distance_m=4.0)
SIZES_M = {"two-wheeler": (2.0, 0.8), "car": (4.2, 1.8), "large": (10.0, 2.5)}


@dataclass(frozen=True)
class Scene:
    gaps_s: tuple = (1.5, 5.0)
    noise: float = 3.0
    light_drift: float = 0.0
    contrast: float = 1.0
    seconds: int = 40


@dataclass(frozen=True)
class TrueVehicle:
    kind: str
    lane: int
    downwards: bool
    speed: float
    front_at_a: float
    colour: tuple

    @property
    def length(self):
        return SIZES_M[self.kind][0]

    def front_y(self, time_s):
        travelled = (time_s - self.front_at_a) * self.speed * PIXELS_PER_M
        return GATE.line_a[0][1] + (travelled if self.downwards else -travelled)


def make_traffic(scene, seed):
    random = np.random.default_rng(seed)
    vehicles = []
    for lane in range(len(LANE_CENTRES)):
        speed = random.uniform(5, 13)
        clock = random.uniform(0.5, 4)
        while True:
            kind = str(random.choice(list(SIZES_M), p=[0.5, 0.4, 0.1]))
            leaves = clock + SIZES_M[kind][0] / speed
            if leaves > scene.seconds - 0.5:
                break
            shade = random.choice([random.uniform(0, 45), random.uniform(150, 250)])
            colour = np.clip(shade + random.uniform(-30, 30, 3), 0, 255)
            colour = 95 + (colour - 95) * scene.contrast
            vehicles.append(TrueVehicle(kind, lane, lane < 2, speed, clock, tuple(colour)))
            clock = leaves + random.uniform(*scene.gaps_s)
    return vehicles


def render(scene, vehicles, seed):
    random = np.random.default_rng(seed + 10_000)
    road = np.full((HEIGHT, WIDTH, 3), 95, dtype=np.float32)
    road += random.normal(0, 4, (HEIGHT, WIDTH, 1))
    for number in range(scene.seconds * FPS):
        frame = road.copy()
        for vehicle in vehicles:
            front = vehicle.front_y(number / FPS)
            back = front - vehicle.length * PIXELS_PER_M * (1 if vehicle.downwards else -1)
            half = SIZES_M[vehicle.kind][1] * PIXELS_PER_M / 2
            top, bottom = sorted((front, back))
            if bottom < 0 or top > HEIGHT:
                continue
            centre = LANE_CENTRES[vehicle.lane]
            cv2.rectangle(frame, (round(centre - half), round(top)),
                          (round(centre + half), round(bottom)), vehicle.colour, -1)
        frame += scene.light_drift * np.sin(2 * np.pi * number / (FPS * 30))
        frame += random.normal(0, scene.noise, frame.shape)
        yield np.clip(frame, 0, 255).astype(np.uint8)
