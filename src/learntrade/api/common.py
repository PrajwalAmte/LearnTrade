"""What every route needs: the data folder, the data file, and a "not now" while an update runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import HTTPException

from learntrade.api import jobs
from learntrade.core import config
from learntrade.data.store import PITStore


def data_dir() -> Path:
    return config.get_config().workspace.data_dir


def not_busy() -> None:
    if jobs.is_busy():
        raise HTTPException(503, "LearnTrade is busy updating data. Try again in a minute.")


def open_store() -> PITStore:
    not_busy()
    try:
        return PITStore(data_dir(), lock_wait=5)
    except Exception as exc:                    # another program has the file open
        raise HTTPException(503, "Your data is in use by another LearnTrade window or an AI tool. "
                                 "Try again in a moment.") from exc


def start_job(title: str, steps: list[jobs.Step]) -> dict[str, Any]:
    if jobs.is_busy():
        raise HTTPException(409, "Another task is already running. Please wait.")
    return jobs.start(title, steps).public()
