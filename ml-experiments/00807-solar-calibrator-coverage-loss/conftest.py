"""Put the experiment folders that experiment 807 imports on `sys.path` for its tests."""

import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
FOLDERS = (
    "00666-one-year-backtest-of-simple-wind-and-solar-networks",
    "00742-solar-backtest-with-interpolated-cloudiness",
    "00745-ens-interpolation-fast-path-for-shipping-models",
    "00775-solar-effective-capacity-part-1",
    "00782-solar-seasonal-bias-calendar-input-and-monthly-refits",
    "00788-solar-autumn-bias-decomposition",
    "00791-solar-network-trained-on-cams-and-era5-autumn-bias",
    "00792-solar-network-extra-ens-weather-inputs",
    "00795-solar-network-trained-on-cams-and-era5-forecast-with-ens",
    "00796-solar-a2-band-recalibration",
)
# Tests never write the real data folder: every writer refuses without a scratch folder.
if "E00807_DATA_DIR" not in os.environ:
    _scratch = tempfile.mkdtemp(prefix="e00807-test-")
    os.environ["E00807_DATA_DIR"] = _scratch
    atexit.register(shutil.rmtree, _scratch, ignore_errors=True)
for _folder in (*(EXPERIMENTS / f for f in FOLDERS), HERE):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))
for _name, _value in (
    ("NGED_S3_BUCKET_URL", "https://example.com"),
    ("NGED_S3_BUCKET_ACCESS_KEY", "dummy"),
    ("NGED_S3_BUCKET_SECRET", "dummy"),
):
    os.environ.setdefault(_name, _value)
