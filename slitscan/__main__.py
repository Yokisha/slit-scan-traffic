import argparse
from pathlib import Path

from slitscan.gate import Gate, scan, video_frames
from slitscan.report import write_report
from slitscan.vehicles import measure


def main():
    parser = argparse.ArgumentParser(prog="slitscan", description="Count vehicles in a video.")
    parser.add_argument("video", type=Path)
    parser.add_argument("gate", type=Path, help="JSON file with line_a, line_b and distance_m")
    parser.add_argument("--output", type=Path, default=Path("output"))
    options = parser.parse_args()
    gate = Gate.load(options.gate)
    fps, frames = video_frames(options.video)
    strip_a, strip_b = scan(frames, gate)
    vehicles, blobs, mask = measure(strip_a, strip_b, fps, gate.distance_m)
    for name, value in write_report(options.output, vehicles, strip_a, blobs, mask, fps).items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
