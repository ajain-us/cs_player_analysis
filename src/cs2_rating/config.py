"""Global configuration, paths, CS2 weapon/economy tables, and map metadata."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

TICK_RATE = 64

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = Path(__file__).resolve().parent
BUNDLED_MODEL_PATH = PACKAGE_ROOT / "weights" / "wpa_model.pt"


def load_local_env() -> None:
    """Populate os.environ from project .env without overriding existing environment variables."""
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip()
        val = v.strip().strip('"').strip("'")
        existing = os.environ.get(key, "").strip()
        if key and (not existing or existing == "your-faceit-api-key"):
            os.environ[key] = val


load_local_env()

DATA_DIR = Path(os.environ.get("CS2_RATING_DATA_DIR") or (PROJECT_ROOT / "data"))
RAW_DEMOS_DIR = DATA_DIR / "raw_demos"
PARSED_DIR = DATA_DIR / "parsed"
ARCHIVE_DIR = DATA_DIR / "hf_archive"
PRO_ARCHIVE_DIR = DATA_DIR / "pro_archive"
MODELS_DIR = DATA_DIR / "models"
DB_PATH = DATA_DIR / "cs2_rating.duckdb"
DEFAULT_MODEL_PATH = MODELS_DIR / "wpa_model.pt"

HF_ARCHIVE_REPO = "Vasy7777/cs2-demo-archive"
PRO_ARCHIVE_REPO = "cs2povarchive/cs2-demos"
ALDI_ARCHIVE_REPO = "aldigobbler/cs2demos"


def ensure_data_dirs() -> None:
    """Create standard workspace data directories if missing."""
    for d in (DATA_DIR, RAW_DEMOS_DIR, PARSED_DIR, ARCHIVE_DIR, PRO_ARCHIVE_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def resolve_model_path(preferred: str | Path | None = DEFAULT_MODEL_PATH) -> Path | None:
    """Resolve explicit checkpoint path, falling back from DATA_DIR/models to bundled package weights."""
    if preferred is None:
        return None
    p = Path(preferred)
    if p.exists():
        return p
    if p.resolve() == DEFAULT_MODEL_PATH.resolve() and BUNDLED_MODEL_PATH.exists():
        return BUNDLED_MODEL_PATH
    return None


# Standard CS2 weapon buy costs (used for economy & resource retention analysis)
WEAPON_COSTS: dict[str, int] = {
    # Pistols
    "glock": 200,
    "hkp2000": 200,
    "usp_silencer": 200,
    "p250": 300,
    "elite": 300,
    "fiveseven": 500,
    "tec9": 500,
    "cz75a": 500,
    "deagle": 700,
    "revolver": 600,
    # SMGs
    "mac10": 1050,
    "mp9": 1250,
    "mp7": 1500,
    "mp5sd": 1500,
    "ump45": 1200,
    "p90": 2350,
    "bizon": 1400,
    # Heavy
    "nova": 1050,
    "xm1014": 2000,
    "sawedoff": 1100,
    "mag7": 1300,
    "m249": 5200,
    "negev": 1700,
    # Rifles
    "galilar": 1800,
    "famas": 1950,
    "ak47": 2700,
    "m4a1": 2900,
    "m4a1_silencer": 2900,
    "sg556": 3000,
    "aug": 3300,
    # Snipers
    "ssg08": 1700,
    "awp": 4750,
    "g3sg1": 5000,
    "scar20": 5000,
    # Utility
    "flashbang": 200,
    "smokegrenade": 300,
    "hegrenade": 300,
    "molotov": 400,
    "incgrenade": 500,
    "decoy": 50,
}

WEAPON_CATEGORIES: dict[str, str] = {
    "glock": "pistol",
    "hkp2000": "pistol",
    "usp_silencer": "pistol",
    "p250": "pistol",
    "elite": "pistol",
    "fiveseven": "pistol",
    "tec9": "pistol",
    "cz75a": "pistol",
    "deagle": "pistol",
    "revolver": "pistol",
    "mac10": "smg",
    "mp9": "smg",
    "mp7": "smg",
    "mp5sd": "smg",
    "ump45": "smg",
    "p90": "smg",
    "bizon": "smg",
    "nova": "heavy",
    "xm1014": "heavy",
    "sawedoff": "heavy",
    "mag7": "heavy",
    "m249": "heavy",
    "negev": "heavy",
    "galilar": "rifle",
    "famas": "rifle",
    "ak47": "rifle",
    "m4a1": "rifle",
    "m4a1_silencer": "rifle",
    "sg556": "rifle",
    "aug": "rifle",
    "ssg08": "sniper",
    "awp": "awp",
    "g3sg1": "sniper",
    "scar20": "sniper",
    "flashbang": "utility",
    "smokegrenade": "utility",
    "hegrenade": "utility",
    "molotov": "utility",
    "incgrenade": "utility",
    "decoy": "utility",
    "c4": "c4",
    "knife": "knife",
    "knife_t": "knife",
    "bayonet": "knife",
    "taser": "utility",
}


def normalize_weapon_name(name: str | None) -> str:
    """Normalize CS2 weapon entity/event names (strip weapon_ prefix, lowercase)."""
    if not name:
        return "unknown"
    w = str(name).strip().lower()
    if w.startswith("weapon_"):
        w = w[7:]
    aliases = {
        "m4a1_s": "m4a1_silencer",
        "m4a4": "m4a1",
        "usp-s": "usp_silencer",
        "usp_s": "usp_silencer",
        "p2000": "hkp2000",
        "ak-47": "ak47",
        "cz75-auto": "cz75a",
        "desert eagle": "deagle",
        "galil ar": "galilar",
        "sg 553": "sg556",
        "ssg 08": "ssg08",
        "mac-10": "mac10",
        "ump-45": "ump45",
        "mp5-sd": "mp5sd",
        "dual berettas": "elite",
        "five-seven": "fiveseven",
        "tec-9": "tec9",
        "incendiary grenade": "incgrenade",
        "high explosive grenade": "hegrenade",
        "smoke grenade": "smokegrenade",
    }
    w = aliases.get(w, w)
    if "knife" in w or "karambit" in w or "bayonet" in w or "butterfly" in w:
        return "knife"
    return w


def classify_weapon(name: str | None) -> str:
    """Return broad category: pistol, smg, heavy, rifle, awp, sniper, utility, knife, c4, unknown."""
    norm = normalize_weapon_name(name)
    return WEAPON_CATEGORIES.get(norm, "unknown")


# Button bitmask constants from cs2-demo-to-dataset / CCSPlayer_MovementServices
BUTTON_BITS: dict[str, int] = {
    "IN_ATTACK": 1 << 0,
    "IN_JUMP": 1 << 1,
    "IN_DUCK": 1 << 2,
    "IN_FORWARD": 1 << 3,
    "IN_BACK": 1 << 4,
    "IN_USE": 1 << 5,
    "IN_MOVELEFT": 1 << 9,
    "IN_MOVERIGHT": 1 << 10,
    "IN_ATTACK2": 1 << 11,
    "IN_RELOAD": 1 << 13,
    "IN_SPEED": 1 << 17,
}


@dataclass(frozen=True)
class MapOverview:
    """2D overview transform and approximate key regions for a CS2 map."""

    name: str
    pos_x: float
    pos_y: float
    scale: float
    a_site: tuple[float, float]
    b_site: tuple[float, float]
    mid_center: tuple[float, float]


MAP_OVERVIEWS: dict[str, MapOverview] = {
    "de_mirage": MapOverview(
        name="de_mirage",
        pos_x=-3230.0,
        pos_y=1713.0,
        scale=5.0,
        a_site=(-450.0, -1950.0),
        b_site=(-2050.0, 500.0),
        mid_center=(-1050.0, -650.0),
    ),
    "de_inferno": MapOverview(
        name="de_inferno",
        pos_x=-2087.0,
        pos_y=3870.0,
        scale=4.9,
        a_site=(2000.0, 350.0),
        b_site=(450.0, 2600.0),
        mid_center=(600.0, 450.0),
    ),
    "de_dust2": MapOverview(
        name="de_dust2",
        pos_x=-2476.0,
        pos_y=3239.0,
        scale=4.4,
        a_site=(1100.0, 2500.0),
        b_site=(-1450.0, 2600.0),
        mid_center=(-350.0, 1450.0),
    ),
    "de_ancient": MapOverview(
        name="de_ancient",
        pos_x=-2953.0,
        pos_y=2164.0,
        scale=5.0,
        a_site=(-550.0, 1100.0),
        b_site=(1200.0, -100.0),
        mid_center=(-150.0, -250.0),
    ),
    "de_anubis": MapOverview(
        name="de_anubis",
        pos_x=-2796.0,
        pos_y=3328.0,
        scale=5.22,
        a_site=(-1000.0, 1250.0),
        b_site=(950.0, 1400.0),
        mid_center=(0.0, 350.0),
    ),
    "de_nuke": MapOverview(
        name="de_nuke",
        pos_x=-3453.0,
        pos_y=2887.0,
        scale=7.0,
        a_site=(650.0, -1000.0),
        b_site=(650.0, -1000.0),  # Multi-level; Z separates A (> -350) vs B (< -350)
        mid_center=(-250.0, -900.0),
    ),
    "de_vertigo": MapOverview(
        name="de_vertigo",
        pos_x=-3168.0,
        pos_y=1762.0,
        scale=4.0,
        a_site=(-1050.0, 550.0),
        b_site=(-1950.0, -300.0),
        mid_center=(-1350.0, -100.0),
    ),
    "de_overpass": MapOverview(
        name="de_overpass",
        pos_x=-4831.0,
        pos_y=1781.0,
        scale=5.2,
        a_site=(-2250.0, 850.0),
        b_site=(-1250.0, 150.0),
        mid_center=(-1950.0, -450.0),
    ),
    "de_train": MapOverview(
        name="de_train",
        pos_x=-2308.0,
        pos_y=2078.0,
        scale=4.082077,
        a_site=(326.0, 30.0),
        b_site=(-133.0, -1099.0),
        mid_center=(100.0, -350.0),
    ),
    "de_cache": MapOverview(
        name="de_cache",
        pos_x=-2000.0,
        pos_y=3250.0,
        scale=5.5,
        a_site=(-170.0, 1785.0),
        b_site=(-57.0, -1200.0),
        mid_center=(100.0, 300.0),
    ),
}
