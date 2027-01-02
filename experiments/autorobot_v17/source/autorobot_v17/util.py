"""Small IO, hashing, atomic write and progress helpers."""
from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: str | Path, text: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text)
    tmp.replace(p)


def write_json(path: str | Path, obj: Any) -> None:
    def clean(x):
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, np.ndarray):
            return clean(x.tolist())
        if isinstance(x, (np.floating, float)):
            v = float(x)
            return v if math.isfinite(v) else None
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.bool_,)):
            return bool(x)
        if isinstance(x, Path):
            return str(x)
        return x
    atomic_write_text(path, json.dumps(clean(obj), indent=2, allow_nan=False) + "\n")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def append_jsonl(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    from .util import write_json as _wj  # noqa
    def clean(x):
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, np.ndarray):
            return clean(x.tolist())
        if isinstance(x, (np.floating, float)):
            v = float(x)
            return v if math.isfinite(v) else None
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.bool_,)):
            return bool(x)
        if isinstance(x, Path):
            return str(x)
        return x
    line = json.dumps(clean(obj), allow_nan=False) + "\n"
    with p.open("a") as f:
        f.write(line)


def append_csv_row(path: str | Path, header: list[str], row: dict) -> None:
    """Write header if missing, then append one CSV row (simple sanitization)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    with p.open("a") as f:
        if new:
            f.write(",".join(header) + "\n")
        vals = []
        for k in header:
            v = row.get(k, "")
            if isinstance(v, bool):
                s = "true" if v else "false"
            elif v is None:
                s = ""
            elif isinstance(v, float):
                s = f"{v:.9g}" if math.isfinite(v) else ""
            else:
                s = str(v)
            if any(c in s for c in [",", '"', "\n"]):
                s = '"' + s.replace('"', '""') + '"'
            vals.append(s)
        f.write(",".join(vals) + "\n")
