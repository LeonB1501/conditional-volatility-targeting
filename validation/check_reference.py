"""Validate src/condvol/strategy.py against the QuantCodeEval T18 reference.

Downloads the benchmark task at a pinned revision into a git-ignored cache, then
  1. compares daily strategy returns with the original implementation on its 12 data files,
  2. runs the benchmark's 18 property checkers against this repository's strategy module,
  3. demonstrates the portfolio start-date bug described in the README.

The checkers are third-party code and are executed locally. Usage:
    python validation/check_reference.py
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from condvol import strategy

REVISION = "9bdacc4898aeec08813764290b12d356e0a011d1"
HUB = "https://huggingface.co"
REPO = "datasets/quantcodeeval/task_data"
CACHE = Path(__file__).parent / ".cache" / REVISION[:8]
TASK = CACHE / "tasks" / "T18"


def _get(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": "Mozilla/5.0 (research script)"})
    with urlopen(request, timeout=120) as response:
        return response.read()


def fetch_task() -> None:
    """Download the T18 task and the fuzzing harness its A10 checker imports."""
    if (CACHE / ".complete").exists():
        return
    for folder in ("tasks/T18", "quantcodeeval"):
        listing = _get(f"{HUB}/api/{REPO}/tree/{REVISION}/{folder}?recursive=true")
        for item in json.loads(listing):
            if item["type"] != "file" or item["path"].endswith("paper_text.md"):
                continue
            target = CACHE / item["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(_get(f"{HUB}/{REPO}/resolve/{REVISION}/{item['path']}"))
    (CACHE / ".complete").touch()


def load_reference():
    spec = importlib.util.spec_from_file_location("golden_ref", TASK / "golden_ref.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    fetch_task()
    reference = load_reference()

    original, worst, uncharged = {}, 0.0, 0
    for tag, filename, column in reference.ASSETS:
        returns = reference._load_asset(TASK / "data", filename, column)
        theirs = reference.run_strategy(returns)["scaled_ret"].to_numpy()
        ours = strategy.run_strategy(returns)["scaled_ret"].to_numpy()
        gap = np.abs(theirs - ours)
        # The reference only charges costs on the first trading day of a month, so it misses
        # the entry trade when the 10-year warm-up ends mid-month. This repository charges it.
        entry = np.flatnonzero(ours)[0]
        uncharged += int(gap[entry] > 1e-12)
        worst = max(worst, float(np.delete(gap, entry).max()))
        original[tag] = pd.Series(theirs, index=pd.DatetimeIndex(returns["date"]))
    print(
        f"1. largest daily return difference over {len(original)} assets, entry day aside: "
        f"{worst:.1e} (reference misses the entry cost for {uncharged})"
    )
    if worst > 1e-12:
        raise SystemExit("strategy.py no longer matches the reference")

    run = subprocess.run(
        [
            *(sys.executable, str(TASK / "checkers" / "run_all.py"), "--json"),
            *("--target", strategy.__file__, "--data-dir", str(TASK / "data")),
        ],
        env={**os.environ, "PYTHONPATH": str(CACHE), "PYTHONUTF8": "1"},
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if run.returncode != 0:
        raise SystemExit(f"checker run failed:\n{run.stderr}")
    report = json.loads(run.stdout)
    print(f"2. benchmark checkers passed: {report['pass']} of {report['total']}")
    for result in report["results"]:
        if result["verdict"] != "PASS":
            print(f"   {result['property_id']}: {result['verdict']} {result.get('detail', '')}")

    panel = pd.concat(original, axis=1, sort=True)
    # The reference looks for the first non-zero return per asset, but NaN != 0 is True, so
    # dates before an asset exists count as live and the intended start is never enforced.
    shipped = max(panel[c][panel[c] != 0].index.min() for c in panel)
    intended = max(panel[c][panel[c].fillna(0) != 0].index.min() for c in panel)
    print("3. reference portfolio (12 assets, equal weight):")
    for label, start in (("as shipped", shipped), ("as documented", intended)):
        stats = reference._annualized_metrics(panel.loc[start:].mean(axis=1))
        print(
            f"   {label:<13} start {start.date()}  Sharpe {stats['sharpe_ratio']:.3f}"
            f"  max drawdown {stats['max_drawdown']:.1%}"
        )


if __name__ == "__main__":
    main()
