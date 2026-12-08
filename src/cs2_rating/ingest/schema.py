"""Normalized match data schema compatible with cs2-demo-to-dataset and Vasy7777/cs2-demo-archive."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from ..config import TICK_RATE


@dataclass
class RoundInfo:
    """Normalized round lifecycle boundaries and outcome."""

    round_num: int
    start_tick: int
    freeze_end_tick: int
    end_tick: int
    winner: str  # "CT" or "T"
    reason: str
    bomb_planted: bool = False
    bomb_site: str | None = None
    plant_tick: int | None = None
    defused: bool = False
    exploded: bool = False


@dataclass
class MatchData:
    """Unified in-memory representation of a parsed CS2 match."""

    match_id: str
    map_name: str
    source: str
    tick_rate: int = TICK_RATE
    player_states: pd.DataFrame = field(default_factory=pd.DataFrame)
    player_inputs: pd.DataFrame = field(default_factory=pd.DataFrame)
    kills: pd.DataFrame = field(default_factory=pd.DataFrame)
    damage: pd.DataFrame = field(default_factory=pd.DataFrame)
    round_events: pd.DataFrame = field(default_factory=pd.DataFrame)
    bomb_events: pd.DataFrame = field(default_factory=pd.DataFrame)
    # Extended tables (available from direct .dem parsing; optional for HF archive)
    blind_events: pd.DataFrame = field(default_factory=pd.DataFrame)
    weapon_fire: pd.DataFrame = field(default_factory=pd.DataFrame)
    grenade_events: pd.DataFrame = field(default_factory=pd.DataFrame)
    round_starts: pd.DataFrame = field(default_factory=pd.DataFrame)
    freeze_ends: pd.DataFrame = field(default_factory=pd.DataFrame)
    bomb_defuses: pd.DataFrame = field(default_factory=pd.DataFrame)
    metadata: dict[str, Any] = field(default_factory=dict)

    def players_table(self) -> pd.DataFrame:
        """Return unique (steamid, name) pairs present in this match."""
        if self.player_states.empty:
            return pd.DataFrame(columns=["steamid", "name"])
        cols = [c for c in ("steamid", "name") if c in self.player_states.columns]
        if not cols:
            return pd.DataFrame(columns=["steamid", "name"])
        df = self.player_states[cols].dropna(subset=["steamid"]).drop_duplicates(subset=["steamid"]).copy()
        df["steamid"] = df["steamid"].astype(str)
        return df.reset_index(drop=True)


def _read_optional_parquet(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame()


def _normalize_steamid_cols(df: pd.DataFrame, cols: tuple[str, ...]) -> pd.DataFrame:
    if df.empty:
        return df
    for c in cols:
        if c in df.columns:
            # Convert numeric/nullable steamids cleanly without trailing .0
            df[c] = df[c].apply(
                lambda v: str(int(v)) if isinstance(v, (int, float)) and pd.notna(v) else (str(v) if pd.notna(v) else None)
            )
    return df


def infer_map_from_coords(player_states: pd.DataFrame) -> str:
    """Best-effort map name inference when header metadata omits map_name (e.g. HF archive)."""
    if player_states.empty or not {"X", "Y", "Z"}.issubset(player_states.columns):
        return "unknown"
    x_min, x_max = float(player_states["X"].min()), float(player_states["X"].max())
    y_min, y_max = float(player_states["Y"].min()), float(player_states["Y"].max())
    z_min, z_max = float(player_states["Z"].min()), float(player_states["Z"].max())

    # Heuristic bounding checks for common CS2 active-duty maps
    if z_max - z_min > 700 and z_min < -500:
        if x_min < -2500 and y_max < 1500:
            return "de_vertigo"
        return "de_nuke"
    if x_min < -2200 and y_min < -1900 and y_max < 1600:
        return "de_mirage"
    if x_max > 2200 and y_max > 2600:
        return "de_inferno"
    if x_min < -2000 and y_max > 2700 and x_max < 2100:
        return "de_dust2"
    if x_min < -2000 and x_max > 1200 and y_min < -1000:
        return "de_ancient"
    if x_min > -1800 and y_max > 2000:
        return "de_anubis"
    return "unknown"


def load_match_from_dir(match_dir: Path, source: str | None = None) -> MatchData:
    """Load a match directory containing structured/*.parquet and optional metadata.json."""
    match_dir = Path(match_dir)
    structured_dir = match_dir / "structured" if (match_dir / "structured").is_dir() else match_dir

    meta_path = match_dir / "metadata.json"
    metadata: dict[str, Any] = {}
    if meta_path.exists():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    player_states = _read_optional_parquet(structured_dir / "player_states.parquet")
    player_inputs = _read_optional_parquet(structured_dir / "player_inputs.parquet")
    kills = _read_optional_parquet(structured_dir / "kill_events.parquet")
    damage = _read_optional_parquet(structured_dir / "damage_events.parquet")
    round_events = _read_optional_parquet(structured_dir / "round_events.parquet")
    bomb_events = _read_optional_parquet(structured_dir / "bomb_events.parquet")

    blind_events = _read_optional_parquet(structured_dir / "blind_events.parquet")
    weapon_fire = _read_optional_parquet(structured_dir / "weapon_fire.parquet")
    grenade_events = _read_optional_parquet(structured_dir / "grenade_events.parquet")
    round_starts = _read_optional_parquet(structured_dir / "round_starts.parquet")
    freeze_ends = _read_optional_parquet(structured_dir / "freeze_ends.parquet")
    bomb_defuses = _read_optional_parquet(structured_dir / "bomb_defuses.parquet")

    player_states = _normalize_steamid_cols(player_states, ("steamid",))
    player_inputs = _normalize_steamid_cols(player_inputs, ("steamid",))
    kills = _normalize_steamid_cols(kills, ("attacker_steamid", "user_steamid", "victim_steamid", "assister_steamid"))
    damage = _normalize_steamid_cols(damage, ("attacker_steamid", "user_steamid", "victim_steamid"))
    bomb_events = _normalize_steamid_cols(bomb_events, ("user_steamid",))
    blind_events = _normalize_steamid_cols(blind_events, ("attacker_steamid", "user_steamid"))
    weapon_fire = _normalize_steamid_cols(weapon_fire, ("user_steamid",))
    grenade_events = _normalize_steamid_cols(grenade_events, ("user_steamid",))
    bomb_defuses = _normalize_steamid_cols(bomb_defuses, ("user_steamid",))

    map_name = str(metadata.get("map_name") or "").strip().lower()
    if not map_name or map_name == "unknown":
        map_name = infer_map_from_coords(player_states)

    detected_source = source or metadata.get("source") or ("hf_archive" if "strategy" in metadata else "parsed_dir")

    return MatchData(
        match_id=str(metadata.get("match_id") or match_dir.name),
        map_name=map_name,
        source=str(detected_source),
        tick_rate=int(metadata.get("tick_rate", TICK_RATE)),
        player_states=player_states,
        player_inputs=player_inputs,
        kills=kills,
        damage=damage,
        round_events=round_events,
        bomb_events=bomb_events,
        blind_events=blind_events,
        weapon_fire=weapon_fire,
        grenade_events=grenade_events,
        round_starts=round_starts,
        freeze_ends=freeze_ends,
        bomb_defuses=bomb_defuses,
        metadata=metadata,
    )
