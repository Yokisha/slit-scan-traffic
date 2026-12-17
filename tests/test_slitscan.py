import cv2
import numpy as np
import pytest

from slitscan.blobs import Blob
from slitscan.gate import Gate, scan, video_frames
from slitscan.report import summarise, traffic_status, write_report
from slitscan.simulate import FPS, GATE, HEIGHT, WIDTH, Scene, TrueVehicle, render
from slitscan.vehicles import kind_from_length, measure, pair_blobs

QUIET = Scene(seconds=10)


def run(vehicles):
    return measure(*scan(render(QUIET, vehicles, 1), GATE), FPS, GATE.distance_m)


def test_empty_road_has_no_vehicles():
    assert run([])[0] == []


@pytest.mark.parametrize("lane, downwards, direction", [(0, True, "A to B"), (3, False, "B to A")])
def test_one_car_is_measured(lane, downwards, direction):
    found, _, _ = run([TrueVehicle("car", lane, downwards, 10, 4, (220, 220, 220))])
    assert len(found) == 1
    assert found[0].direction == direction
    assert found[0].kind == "car"
    assert found[0].speed_kmh == pytest.approx(36, rel=0.1)


def test_side_by_side_vehicles_are_counted_separately():
    found, _, _ = run([TrueVehicle("car", lane, True, 9, 4, (220, 220, 220)) for lane in (0, 1)])
    assert len(found) == 2


def test_blobs_in_different_lanes_are_not_paired():
    left, right = Blob(10, 20, 0, 20, (0, 0, 0)), Blob(20, 30, 50, 70, (0, 0, 0))
    assert pair_blobs([left], [right], 25, 4) == {}


def test_thresholds():
    assert [kind_from_length(m) for m in (2, 4, 10)] == ["two-wheeler", "car", "large"]
    assert [traffic_status(o) for o in (0.05, 0.15, 0.5)] == ["clear", "busy", "congested"]


def test_invalid_inputs_are_rejected(tmp_path):
    with pytest.raises(ValueError):
        Gate(((0, 0), (1, 1)), ((0, 2), (1, 3)), 0)
    with pytest.raises(ValueError):
        video_frames(tmp_path / "missing.mp4")


def test_video_file_to_report(tmp_path):
    path = tmp_path / "road.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    for frame in render(QUIET, [TrueVehicle("car", 1, True, 10, 4, (220, 220, 220))], 1):
        writer.write(frame)
    writer.release()
    fps, frames = video_frames(path)
    strip_a, strip_b = scan(frames, GATE)
    vehicles, blobs, mask = measure(strip_a, strip_b, fps, GATE.distance_m)
    summary = write_report(tmp_path / "out", vehicles, strip_a, blobs, mask, fps)
    assert summary["Vehicles"] == 1
    assert (tmp_path / "out" / "report.html").exists()
    assert len((tmp_path / "out" / "vehicles.csv").read_text().splitlines()) == 2


def test_summary_without_vehicles():
    assert summarise([], np.zeros((100, 10), bool), 25)["Median speed (km/h)"] == "unknown"
