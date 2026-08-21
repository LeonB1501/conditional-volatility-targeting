"""Download and parse the Kenneth R. French Data Library and Cboe VIX history.

Neither source is redistributed here: files are fetched on demand into a git-ignored folder.
The library revises history between releases, so `write_vintage` records the release and hash
behind each set of results.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

FRENCH_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp"
VIX_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"

FRENCH_FILES = {
    "market": "F-F_Research_Data_Factors_daily_CSV.zip",
    "size": "Portfolios_Formed_on_ME_Daily_CSV.zip",
    "value": "6_Portfolios_2x3_daily_CSV.zip",
    "profitability": "6_Portfolios_ME_OP_2x3_daily_CSV.zip",
    "investment": "6_Portfolios_ME_INV_2x3_daily_CSV.zip",
    "momentum": "6_Portfolios_ME_Prior_12_2_Daily_CSV.zip",
}
VIX_FILE = "VIX_History.csv"
_MISSING = (-99.99, -999.0)
_ROW = re.compile(r"^\s*\d{8}\s*,")


def fetch(data_dir: Path, refresh: bool = False) -> None:
    """Download any missing source file into `data_dir`."""
    data_dir.mkdir(parents=True, exist_ok=True)
    urls = {name: f"{FRENCH_URL}/{name}" for name in FRENCH_FILES.values()}
    urls[VIX_FILE] = VIX_URL
    for name, url in urls.items():
        target = data_dir / name
        if target.exists() and not refresh:
            continue
        print(f"downloading {url}")
        request = Request(url, headers={"User-Agent": "Mozilla/5.0 (research script)"})
        try:
            with urlopen(request, timeout=180) as response:
                payload = response.read()
        except OSError as error:
            raise RuntimeError(f"could not download {url}: {error}") from error
        partial = target.with_suffix(".part")
        partial.write_bytes(payload)
        partial.replace(target)


def parse_french(text: str) -> pd.DataFrame:
    """Parse the first daily table of a French-library CSV into decimal returns.

    Files append further tables (equal-weighted returns, firm counts) below the first one;
    parsing stops at the first row that is not a dated observation.
    """
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if _ROW.match(line)), None)
    if not start:
        raise ValueError("no daily observations with a header row found")
    columns = [name.strip() for name in lines[start - 1].split(",")][1:]
    rows = []
    for line in lines[start:]:
        if not _ROW.match(line):
            break
        rows.append([field.strip() for field in line.split(",")])
    frame = pd.DataFrame(rows, columns=["date", *columns])
    frame["date"] = pd.to_datetime(frame["date"], format="%Y%m%d")
    return frame.set_index("date").astype(float).replace(_MISSING, np.nan) / 100.0


def _read_zip(path: Path) -> str:
    with ZipFile(path) as archive:
        return archive.read(archive.namelist()[0]).decode("latin-1")


def load_assets(data_dir: Path) -> dict[str, pd.Series]:
    """Daily excess returns for the US market and five large-cap long-short factors.

    Follows the paper: factors use only the 'Big' portfolios (stocks above the NYSE median),
    and size is the spread between the two largest market-cap quintiles. The paper does not
    state the sign of the size spread; second-largest minus largest matches its Sharpe ratio.
    """
    raw = {key: parse_french(_read_zip(data_dir / name)) for key, name in FRENCH_FILES.items()}
    assets = {
        "US market": raw["market"]["Mkt-RF"],
        "Size": raw["size"]["Qnt 4"] - raw["size"]["Hi 20"],
        "Value": raw["value"]["BIG HiBM"] - raw["value"]["BIG LoBM"],
        "Profitability": raw["profitability"]["BIG HiOP"] - raw["profitability"]["BIG LoOP"],
        "Investment": raw["investment"]["BIG LoINV"] - raw["investment"]["BIG HiINV"],
        "Momentum": raw["momentum"]["BIG HiPRIOR"] - raw["momentum"]["BIG LoPRIOR"],
    }
    return {name: series.dropna().rename("ret") for name, series in assets.items()}


def load_vix(data_dir: Path) -> pd.Series:
    """Daily VIX close in annualized volatility points."""
    frame = pd.read_csv(data_dir / VIX_FILE)
    dates = pd.to_datetime(frame["DATE"], format="%m/%d/%Y")
    return pd.Series(frame["CLOSE"].to_numpy(float), index=dates, name="vix")


def write_vintage(data_dir: Path, path: Path) -> None:
    """Record the library release and SHA-256 of each source file used."""
    files = {}
    for name in [*FRENCH_FILES.values(), VIX_FILE]:
        entry = {"sha256": hashlib.sha256((data_dir / name).read_bytes()).hexdigest()}
        if name.endswith(".zip"):
            release = re.search(r"using the (\d{6}) CRSP", _read_zip(data_dir / name)[:400])
            entry["crsp_release"] = release.group(1) if release else None
        files[name] = entry
    path.write_text(json.dumps(files, indent=2) + "\n", encoding="utf-8", newline="\n")
