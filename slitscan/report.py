import base64
import csv
from collections import Counter
from dataclasses import asdict, fields
from html import escape
from statistics import median

import cv2

from slitscan.vehicles import Vehicle


def traffic_status(occupancy, busy=0.10, congested=0.25):
    if occupancy < busy:
        return "clear"
    return "busy" if occupancy < congested else "congested"


def summarise(vehicles, mask, fps):
    minutes = len(mask) / fps / 60
    speeds = [v.speed_kmh for v in vehicles if v.speed_kmh is not None]
    occupancy = float(mask.mean())
    return {
        "Vehicles": len(vehicles),
        "Vehicles per minute": round(len(vehicles) / minutes, 1),
        "Median speed (km/h)": round(median(speeds), 1) if speeds else "unknown",
        "Line occupancy": f"{occupancy:.1%}",
        "Status": traffic_status(occupancy),
        "By type": ", ".join(f"{kind}: {count}" for kind, count in
                             sorted(Counter(v.kind for v in vehicles).items())) or "none",
        "By direction": ", ".join(f"{way}: {count}" for way, count in
                                  sorted(Counter(v.direction for v in vehicles).items())) or "none",
    }


def draw_strip(strip, blobs):
    picture = strip.transpose(1, 0, 2).copy()
    for blob in blobs:
        cv2.rectangle(picture, (blob.start, blob.left), (blob.end, blob.right), (0, 114, 244), 1)
    return picture


def write_report(folder, vehicles, strip, blobs, mask, fps):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "vehicles.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, [field.name for field in fields(Vehicle)])
        writer.writeheader()
        writer.writerows(asdict(vehicle) for vehicle in vehicles)
    summary = summarise(vehicles, mask, fps)
    _, encoded = cv2.imencode(".png", draw_strip(strip, blobs))
    (folder / "slit_scan.png").write_bytes(encoded.tobytes())
    rows = "".join(f"<tr><th>{escape(name)}</th><td>{escape(str(value))}</td></tr>"
                   for name, value in summary.items())
    image = base64.b64encode(encoded).decode()
    (folder / "report.html").write_text(
        "<!DOCTYPE html><html lang='en'><meta charset='utf-8'><title>Traffic report</title>"
        "<style>body{font:16px system-ui;margin:2rem auto;max-width:60rem;padding:0 1rem}"
        "th{text-align:left;padding:.4rem 2rem .4rem 0}"
        ".scan{overflow-x:auto}</style>"
        f"<h1>Traffic report</h1><table>{rows}</table>"
        "<h2>Line A over time</h2><p>Time runs from left to right. Each box is one counted "
        "vehicle.</p>"
        f"<div class='scan'><img alt='Slit-scan of line A with counted vehicles' "
        f"src='data:image/png;base64,{image}'></div></html>"
    )
    return summary
