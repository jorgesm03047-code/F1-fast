"""Local image cache for official Formula 1 car renders and driver headshots."""

from __future__ import annotations

from pathlib import Path

import requests

from app.backend import CACHE_DIR

MEDIA_DIR = CACHE_DIR / "media"

TEAM_SLUG_MAP: dict[str, str] = {
    "red bull": "red-bull-racing",
    "ferrari": "ferrari",
    "mercedes": "mercedes",
    "mclaren": "mclaren",
    "aston martin": "aston-martin",
    "alpine": "alpine",
    "williams": "williams",
    "rb": "rb",
    "racing bulls": "rb",
    "alphatauri": "rb",
    "sauber": "kick-sauber",
    "kick sauber": "kick-sauber",
    "alfa romeo": "kick-sauber",
    "haas": "haas",
}


def team_to_slug(team_name: str) -> str:
    low = team_name.lower()
    for key, slug in TEAM_SLUG_MAP.items():
        if key in low:
            return slug
    return "red-bull-racing"


def fetch_team_car_image(team_name: str, year: int = 2024) -> Path | None:
    """Download (if not cached) and return the local path to the official F1 car PNG."""
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    slug = team_to_slug(team_name)
    y = min(max(year, 2022), 2024)
    dst = MEDIA_DIR / f"car_{y}_{slug}.png"
    if dst.exists() and dst.stat().st_size > 1000:
        return dst

    url = f"https://media.formula1.com/d_team_car_fallback_image.png/content/dam/fom-website/teams/{y}/{slug}.png"
    try:
        resp = requests.get(url, timeout=6)
        if resp.status_code == 200 and len(resp.content) > 1000:
            dst.write_bytes(resp.content)
            return dst
    except Exception:
        pass
    return None


def fetch_driver_headshot(driver_abbr: str, headshot_url: str) -> Path | None:
    """Download (if not cached) and return the local path to the official driver headshot PNG."""
    if not headshot_url or not headshot_url.startswith("http"):
        return None
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    dst = MEDIA_DIR / f"drv_{driver_abbr.upper()}.png"
    if dst.exists() and dst.stat().st_size > 500:
        return dst
    try:
        resp = requests.get(headshot_url, timeout=6)
        if resp.status_code == 200 and len(resp.content) > 500:
            dst.write_bytes(resp.content)
            return dst
    except Exception:
        pass
    return None
