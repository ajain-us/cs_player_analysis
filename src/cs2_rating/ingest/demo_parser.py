"""Resilient demoparser2 extractor producing cs2-demo-to-dataset compatible Parquet + extended coaching events."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
from demoparser2 import DemoParser

from ..config import PARSED_DIR, TICK_RATE
from .schema import MatchData, load_match_from_dir

PLAYER_STATE_FIELDS: list[str] = [
    "X",
    "Y",
    "Z",
    "pitch",
    "yaw",
    "velocity_X",
    "velocity_Y",
    "velocity_Z",
    "health",
    "armor_value",
    "is_alive",
    "is_scoped",
    "is_walking",
    "is_ducking",
    "is_airborne",
    "in_buy_zone",
    "in_bomb_zone",
    "flash_duration",
    "is_defusing",
    "has_defuser",
    "has_helmet",
    "active_weapon_name",
    "active_weapon_ammo",
    "total_ammo_left",
    "current_equip_value",
    "cash_spent_this_round",
    "balance",
    "kills_total",
    "deaths_total",
    "assists_total",
    "mvps",
    "score",
    "team_name",
    "team_num",
]

PLAYER_INPUT_FIELDS: list[str] = [
    "X",
    "Y",
    "Z",
    "pitch",
    "yaw",
    "buttons",
    "is_airborne",
    "is_ducking",
    "is_walking",
    "FORWARD",
    "BACK",
    "LEFT",
    "RIGHT",
    "FIRE",
    "FIRE2",
    "JUMP",
    "DUCK",
    "RELOAD",
    "USE",
    "SPEED",
]


def _is_entity_not_found(exc: Exception) -> bool:
    cls_name = exc.__class__.__name__
    if "EntityNotFound" in cls_name:
        return True
    return "EntityNotFound" in str(exc)


def _event_df(value: Any) -> pd.DataFrame:
    if isinstance(value, pd.DataFrame):
        return value
    if hasattr(value, "to_pandas"):
        return value.to_pandas()
    return pd.DataFrame(value)


def _merge_tick_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    if not frames:
        return pd.DataFrame()
    merged = frames[0].copy()
    for frame in frames[1:]:
        keys = [c for c in ("tick", "steamid") if c in merged.columns and c in frame.columns]
        if not keys:
            keys = [c for c in ("tick",) if c in merged.columns and c in frame.columns]
        if not keys:
            continue
        slim = frame.drop(columns=[c for c in frame.columns if c in merged.columns and c not in keys])
        if slim.columns.tolist() == keys:
            continue
        merged = merged.merge(slim, on=keys, how="outer")
    if "tick" in merged.columns:
        sort_cols = ["tick"] + (["steamid"] if "steamid" in merged.columns else [])
        merged = merged.sort_values(sort_cols).reset_index(drop=True)
    return merged


def _parse_ticks_resilient(parser: DemoParser, fields: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Parse tick fields, falling back to binary-split field isolation when a prop is missing."""
    try:
        return _event_df(parser.parse_ticks(fields)), []
    except Exception as exc:
        if not _is_entity_not_found(exc):
            raise

    frames: list[pd.DataFrame] = []
    skipped: list[str] = []

    def collect(chunk: list[str]) -> None:
        if not chunk:
            return
        try:
            frames.append(_event_df(parser.parse_ticks(chunk)))
            return
        except Exception as exc:
            if not _is_entity_not_found(exc):
                raise
            if len(chunk) == 1:
                skipped.append(chunk[0])
                return
            mid = len(chunk) // 2
            collect(chunk[:mid])
            collect(chunk[mid:])

    collect(fields)
    if not frames:
        return pd.DataFrame(), skipped
    df = _merge_tick_frames(frames)
    for col in skipped:
        if col not in df.columns:
            df[col] = pd.NA
    return df, skipped


def _parse_event_resilient(parser: DemoParser, event_name: str) -> pd.DataFrame:
    try:
        return _event_df(parser.parse_event(event_name))
    except Exception:
        return pd.DataFrame()


def _parse_grenade_events(parser: DemoParser) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for ev_name, gtype in (
        ("smokegrenade_detonate", "smoke"),
        ("hegrenade_detonate", "he"),
        ("flashbang_detonate", "flash"),
        ("inferno_startburn", "molotov"),
        ("decoy_started", "decoy"),
    ):
        df = _parse_event_resilient(parser, ev_name)
        if not df.empty:
            df = df.copy()
            df["grenade_type"] = gtype
            df["event_name"] = ev_name
            frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["tick", "user_steamid", "user_name", "x", "y", "z", "grenade_type", "event_name"])
    out = pd.concat(frames, ignore_index=True)
    if "tick" in out.columns:
        out = out.sort_values("tick").reset_index(drop=True)
    return out


def _parse_bomb_defuse_events(parser: DemoParser) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for ev_name in ("bomb_beginplant", "bomb_abortplant", "bomb_begindefuse", "bomb_abortdefuse", "bomb_defused", "bomb_exploded"):
        df = _parse_event_resilient(parser, ev_name)
        if not df.empty:
            df = df.copy()
            df["event_name"] = ev_name
            frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["tick", "user_steamid", "user_name", "site", "event_name"])
    out = pd.concat(frames, ignore_index=True)
    if "tick" in out.columns:
        out = out.sort_values("tick").reset_index(drop=True)
    return out


def parse_demo_file(
    demo_path: str | Path,
    output_root: str | Path = PARSED_DIR,
    force: bool = False,
    include_inputs: bool = True,
) -> MatchData:
    """Parse a single CS2 .dem file into structured Parquet tables and return MatchData."""
    demo_path = Path(demo_path)
    if not demo_path.exists():
        raise FileNotFoundError(f"Demo file not found: {demo_path}")

    lower_name = demo_path.name.lower()
    if lower_name.endswith(".dem.zst") or lower_name.endswith(".dem.gz"):
        from .faceit import decompress_demo_stream

        target_dem = demo_path.with_name(demo_path.name.rsplit(".", 1)[0])
        if not target_dem.exists():
            decompress_demo_stream(demo_path, target_dem)
        demo_path = target_dem

    match_id = demo_path.stem
    match_dir = Path(output_root) / match_id
    structured_dir = match_dir / "structured"

    if not force and (structured_dir / "player_states.parquet").exists() and (match_dir / "metadata.json").exists():
        return load_match_from_dir(match_dir, source="dem")

    t0 = time.perf_counter()
    parser = DemoParser(str(demo_path))

    try:
        header = dict(parser.parse_header())
    except Exception:
        header = {}

    map_name = str(header.get("map_name") or "unknown").strip().lower()
    player_states, skipped_state = _parse_ticks_resilient(parser, PLAYER_STATE_FIELDS)
    if include_inputs:
        player_inputs, skipped_input = _parse_ticks_resilient(parser, PLAYER_INPUT_FIELDS)
    else:
        player_inputs, skipped_input = pd.DataFrame(), []

    kills = _parse_event_resilient(parser, "player_death")
    damage = _parse_event_resilient(parser, "player_hurt")
    round_events = _parse_event_resilient(parser, "round_end")
    round_starts = _parse_event_resilient(parser, "round_start")
    freeze_ends = _parse_event_resilient(parser, "round_freeze_end")
    bomb_events = _parse_event_resilient(parser, "bomb_planted")
    blind_events = _parse_event_resilient(parser, "player_blind")
    weapon_fire = _parse_event_resilient(parser, "weapon_fire")
    grenade_events = _parse_grenade_events(parser)
    bomb_defuses = _parse_bomb_defuse_events(parser)

    structured_dir.mkdir(parents=True, exist_ok=True)
    player_states.to_parquet(structured_dir / "player_states.parquet", index=False)
    player_inputs.to_parquet(structured_dir / "player_inputs.parquet", index=False)
    kills.to_parquet(structured_dir / "kill_events.parquet", index=False)
    damage.to_parquet(structured_dir / "damage_events.parquet", index=False)
    round_events.to_parquet(structured_dir / "round_events.parquet", index=False)
    bomb_events.to_parquet(structured_dir / "bomb_events.parquet", index=False)
    blind_events.to_parquet(structured_dir / "blind_events.parquet", index=False)
    weapon_fire.to_parquet(structured_dir / "weapon_fire.parquet", index=False)
    grenade_events.to_parquet(structured_dir / "grenade_events.parquet", index=False)
    round_starts.to_parquet(structured_dir / "round_starts.parquet", index=False)
    freeze_ends.to_parquet(structured_dir / "freeze_ends.parquet", index=False)
    bomb_defuses.to_parquet(structured_dir / "bomb_defuses.parquet", index=False)

    players = []
    if not player_states.empty and {"name", "steamid"}.issubset(player_states.columns):
        p_df = player_states[["name", "steamid"]].dropna(subset=["steamid"]).drop_duplicates(subset=["steamid"])
        players = [{"name": str(r["name"]), "steamid": str(r["steamid"])} for _, r in p_df.iterrows()]

    metadata = {
        "match_id": match_id,
        "demo_file": demo_path.name,
        "demo_path": str(demo_path.resolve()),
        "map_name": map_name,
        "server_name": header.get("server_name", ""),
        "tick_rate": TICK_RATE,
        "source": "dem",
        "parse_seconds": round(time.perf_counter() - t0, 2),
        "num_players": len(players),
        "players": players,
        "skipped_state_fields": skipped_state,
        "skipped_input_fields": skipped_input,
    }
    (match_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return load_match_from_dir(match_dir, source="dem")


def _parse_worker(args: tuple[str, str, bool, bool]) -> None:
    dem_str, out_str, force, include_inputs = args
    parse_demo_file(dem_str, output_root=out_str, force=force, include_inputs=include_inputs)


def parse_demo_directory(
    demo_dir: str | Path,
    output_root: str | Path = PARSED_DIR,
    force: bool = False,
    include_inputs: bool = True,
    max_workers: int | None = None,
) -> list[MatchData]:
    """Batch parse all .dem (and auto-decompressed .dem.zst / .dem.gz) files under a directory in parallel."""
    from .faceit import decompress_demo_stream

    demo_dir = Path(demo_dir)
    for archive_pattern in ("*.dem.zst", "*.dem.gz"):
        for arch in sorted(demo_dir.rglob(archive_pattern)):
            target_dem = arch.with_name(arch.name.rsplit(".", 1)[0])
            if not target_dem.exists():
                decompress_demo_stream(arch, target_dem)

    dem_files = sorted(demo_dir.rglob("*.dem"))
    if not dem_files:
        return []

    workers = max_workers if max_workers is not None else min(4, max(1, (os.cpu_count() or 2) // 2), len(dem_files))
    if workers > 1 and len(dem_files) > 1:
        tasks = [(str(d), str(output_root), force, include_inputs) for d in dem_files]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_parse_worker, tasks))
        return [load_match_from_dir(Path(output_root) / d.stem, source="dem") for d in dem_files]

    matches: list[MatchData] = []
    for dem in dem_files:
        matches.append(parse_demo_file(dem, output_root=output_root, force=force, include_inputs=include_inputs))
    return matches
