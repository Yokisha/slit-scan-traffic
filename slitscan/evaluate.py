import csv
from pathlib import Path

import numpy as np

from slitscan.gate import scan
from slitscan.simulate import FPS, GATE, LANE_CENTRES, Scene, make_traffic, render
from slitscan.vehicles import measure

ROOT = Path(__file__).resolve().parent.parent
SCENES = {
    "normal": Scene(),
    "dense traffic": Scene(gaps_s=(0.3, 1.0)),
    "strong camera noise": Scene(noise=15),
    "changing light": Scene(light_drift=25),
    "vehicles close to road colour": Scene(contrast=0.3),
}
SEEDS = range(200, 205)


def match_truth(truth, found):
    free = list(found)
    pairs = []
    for true in truth:
        lane = LANE_CENTRES[true.lane] - GATE.line_a[0][0]
        near = [v for v in free if abs(v.position - lane) < 20
                and abs(v.time_s - true.front_at_a) < 0.3]
        if near:
            best = min(near, key=lambda v: abs(v.time_s - true.front_at_a))
            free.remove(best)
            pairs.append((true, best))
    return pairs, len(free)


def evaluate_scene(scene):
    total = missed = extra = right_kind = 0
    speed_errors = []
    for seed in SEEDS:
        truth = make_traffic(scene, seed)
        found, _, _ = measure(*scan(render(scene, truth, seed), GATE), FPS, GATE.distance_m)
        pairs, unexplained = match_truth(truth, found)
        total += len(truth)
        missed += len(truth) - len(pairs)
        extra += unexplained
        right_kind += sum(true.kind == seen.kind for true, seen in pairs)
        speed_errors += [abs(true.speed * 3.6 - seen.speed_kmh) for true, seen in pairs
                         if seen.speed_kmh is not None]
    return {
        "true_vehicles": total,
        "missed": missed,
        "false_counts": extra,
        "correct_type_share": round(right_kind / total, 3),
        "speeds_measured": len(speed_errors),
        "mean_speed_error_kmh": round(float(np.mean(speed_errors)), 2) if speed_errors else "",
    }


def update_readme(rows):
    readme = ROOT / "README.md"
    start, end = "<!-- results -->", "<!-- end results -->"
    before, rest = readme.read_text().split(start)
    _, after = rest.split(end)
    lines = ["| Simulated scene | Vehicles | Missed | False counts | Correct type | "
             "Mean speed error |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['scene']} | {r['true_vehicles']} | {r['missed']} | {r['false_counts']} | "
              f"{r['correct_type_share']:.1%} | {r['mean_speed_error_kmh']} km/h |" for r in rows]
    readme.write_text(before + start + "\n" + "\n".join(lines) + "\n" + end + after)


def main():
    rows = [{"scene": name, **evaluate_scene(scene)} for name, scene in SCENES.items()]
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "simulated_scenes.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    update_readme(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
