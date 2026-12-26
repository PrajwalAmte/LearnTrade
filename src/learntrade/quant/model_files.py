"""
Saving and loading models.

A saved scikit-learn or LightGBM object can fail to load, or quietly behave differently, under another
version of those libraries. So each file starts with the versions it was made with. If they no longer
match, loading raises ``ModelCompatibilityError``, which counts as "not trained yet": the page then asks
for an update, which retrains in minutes.
"""

from __future__ import annotations

import pickle
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, NamedTuple

_FORMAT = "learntrade-model"
_RETRAIN = "Retrain it (Update data, or `learntrade train`)."


class Files(NamedTuple):
    model: Path
    calibrator: Path        # turns this model's scores into probabilities
    report: Path            # how it did in testing


def paths(folder: Path, market: str, horizon: str, model_id: str) -> Files:
    """Where one trained model is kept."""
    stem = f"{market}_{horizon}_{model_id}"
    return Files(folder / f"{stem}.pkl", folder / f"{stem}_calibrator.pkl", folder / f"{stem}_report.json")


class ModelCompatibilityError(RuntimeError):
    pass


def library_versions() -> dict[str, str]:
    """Read from the installed packages' records: importing LightGBM just to ask its version starts
    its own threads, which can hold up the program's exit."""
    found = {"python": platform.python_version()}
    for name in ("numpy", "scikit-learn", "lightgbm"):
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            continue
    return {name: ".".join(v.split(".")[:2]) for name, v in found.items()}


def dump(path: str, payload: dict[str, Any]) -> None:
    with open(path, "wb") as f:
        pickle.dump({"format": _FORMAT, "versions": library_versions()}, f)
        pickle.dump(payload, f)


def load(path: str) -> dict[str, Any]:
    name = Path(path).name
    with open(path, "rb") as f:
        header = pickle.load(f)
        if not (isinstance(header, dict) and header.get("format") == _FORMAT):
            raise ModelCompatibilityError(f"{name} was saved by an old LearnTrade. " + _RETRAIN)
        now = library_versions()
        changed = [f"{lib} {then} -> {now[lib]}" for lib, then in header["versions"].items()
                   if then and now.get(lib) and then != now[lib]]
        if changed:
            raise ModelCompatibilityError(
                f"{name} was saved with different library versions ({', '.join(changed)}). " + _RETRAIN)
        return pickle.load(f)

