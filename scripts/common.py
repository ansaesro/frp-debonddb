"""Shared helpers for FRP-DebondDB (standard library + numpy/pandas only)."""
from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CUR = ROOT / "data" / "curated"
OUT = ROOT / "data" / "processed"


def read_psv(path: Path) -> list[list[str]]:
    """Read a verbatim pipe-separated transcription (no quoting, UTF-8)."""
    text = path.read_text(encoding="utf8").rstrip("\n")
    return [line.split("|") for line in text.split("\n")]


def sha256_text(path: Path) -> str:
    """SHA-256 of the transcription without its final newline.

    This is the hash that was compared with the table as served by the
    repository/journal on the extraction date.
    """
    return hashlib.sha256(path.read_text(encoding="utf8").rstrip("\n").encode("utf8")).hexdigest()


def num(x) -> float | None:
    """'32,000' -> 32000 ; '200 2' (value + footnote mark) -> 200 ; '-' -> None."""
    if x is None:
        return None
    s = str(x).strip().replace("\u2212", "-")
    if s in ("", "-", "\u2013", "\u2014"):
        return None
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    m = re.match(r"^-?\d+(?:\.\d+)?", s)
    return float(m.group(0)) if m else None


def label_key(s: str) -> str:
    """Normalise study labels (full-width punctuation, spaces, case)."""
    s = s.replace("\uff08", "(").replace("\uff09", ")").replace("\u3002", ".")
    return re.sub(r"\s+", "", s).lower()


def slug(s: str) -> str:
    s = s.replace("\uff08", "(").replace("\uff09", ")").replace("\u3002", ".")
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def bars_area(s: str) -> float | None:
    """'3\u00f814' -> area in mm2 of three 14 mm bars."""
    m = re.match(r"(\d+)\u00f8(\d+)", s or "")
    return round(int(m.group(1)) * math.pi * int(m.group(2)) ** 2 / 4, 1) if m else None


def specimen_key(s: str) -> str:
    """Normalise specimen names so the same beam can be matched across sources."""
    s = s.replace("\u00d7", "x").strip()
    s = re.sub(r"^([AB])l(?=$|-)", r"\g<1>1", s)  # 'Al', 'Bl-I' printed for 'A1', 'B1-I'
    s = s.lower().replace("beam ", "b")
    s = re.sub(r"\s*m$", "", s) if re.search(r"\d\s*m$", s) and "u" in s else s
    return re.sub(r"[^a-z0-9.]", "", s).replace(".", "")
