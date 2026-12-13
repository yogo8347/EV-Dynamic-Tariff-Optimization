"""Download the UrbanEV files used by this project (CC0) into data/raw and verify their sizes.

Usage: python scripts/download_data.py        (re-run it after a network drop: complete files are skipped)
"""
import sys
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
BASE = "https://raw.githubusercontent.com/IntelligentSystemsLab/UrbanEV/main/data/"
# file -> expected size in bytes (from the GitHub contents API, December 2026)
FILES = {"inf.csv": 74446, "occupancy.csv": 5513676, "duration.csv": 17802378, "volume.csv": 16503910,
         "e_price.csv": 12046239, "s_price.csv": 14966150, "weather_airport.csv": 165880,
         "weather_central.csv": 181328, "weather_header.txt": 494, "adj.csv": 152420}


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    bad = []
    for name, size in FILES.items():
        path = RAW / name
        if path.exists() and path.stat().st_size == size:
            print(f"ok      {name}"); continue
        print(f"fetch   {name} ({size/1e6:.1f} MB)")
        urllib.request.urlretrieve(BASE + name, path)
        if path.stat().st_size != size:
            bad.append(name); print(f"  SIZE MISMATCH {name}: {path.stat().st_size} != {size}")
    sys.exit(f"incomplete: {bad}" if bad else 0)


if __name__ == "__main__":
    main()
