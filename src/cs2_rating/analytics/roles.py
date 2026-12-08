"""CT and T role classification, map-zone control, and spatial heatmap profiling."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import MAP_OVERVIEWS, TICK_RATE, classify_weapon, normalize_weapon_name
from ..ingest.schema import MatchData, RoundInfo
from .resources import extract_side_from_group
from .rounds import assign_round_numbers


def _infer_site_anchors(match: MatchData, ps: pd.DataFrame) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Return (a_site, b_site, mid_center) using map overview or data-driven fallback."""
    ov = MAP_OVERVIEWS.get(match.map_name)
    if ov is not None:
        return ov.a_site, ov.b_site, ov.mid_center

    # Fallback: split map bounds dynamically
    if ps.empty:
        return (0.0, 0.0), (1000.0, 1000.0), (500.0, 500.0)
    cx = float(ps["X"].median())
    cy = float(ps["Y"].median())
    rx = max(500.0, float(ps["X"].quantile(0.9) - ps["X"].quantile(0.1)) * 0.35)
    ry = max(500.0, float(ps["Y"].quantile(0.9) - ps["Y"].quantile(0.1)) * 0.35)
    return (cx - rx, cy + ry * 0.4), (cx + rx, cy + ry * 0.4), (cx, cy)


def _assign_zone(x: float, y: float, a_site: tuple[float, float], b_site: tuple[float, float], mid: tuple[float, float]) -> str:
    da = np.hypot(x - a_site[0], y - a_site[1])
    db = np.hypot(x - b_site[0], y - b_site[1])
    dm = np.hypot(x - mid[0], y - mid[1])
    best = min((da, "A_SITE"), (db, "B_SITE"), (dm, "MID"), key=lambda t: t[0])
    if best[0] > 1400.0:
        return "SPAWN_OR_ROTATE"
    return best[1]


def classify_player_roles(match: MatchData, rounds: list[RoundInfo]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Classify per-round tactical roles (CT & T) and compute spatial heatmaps.

    Returns:
        (round_roles_df, player_role_summary_df, spatial_heatmaps_dict)
    """
    if match.player_states.empty or not rounds:
        return pd.DataFrame(), pd.DataFrame(), {}

    ps = assign_round_numbers(match.player_states, rounds)
    if ps.empty:
        return pd.DataFrame(), pd.DataFrame(), {}

    kills = assign_round_numbers(match.kills, rounds) if not match.kills.empty else pd.DataFrame()
    grenades = assign_round_numbers(match.grenade_events, rounds) if not match.grenade_events.empty else pd.DataFrame()
    round_lookup = {r.round_num: r for r in rounds}
    a_site, b_site, mid = _infer_site_anchors(match, ps)

    # Global coordinate bounds for normalized 2D heatmap grid (32x32)
    ov = MAP_OVERVIEWS.get(match.map_name)
    if ov is not None:
        x_min, y_max = ov.pos_x, ov.pos_y
        span = ov.scale * 1024.0
        x_max, y_min = x_min + span, y_max - span
    else:
        x_min, x_max = float(ps["X"].min()) - 200.0, float(ps["X"].max()) + 200.0
        y_min, y_max = float(ps["Y"].min()) - 200.0, float(ps["Y"].max()) + 200.0
        span = max(x_max - x_min, y_max - y_min, 1000.0)

    round_role_rows: list[dict] = []
    heatmaps: dict[str, dict] = {}

    # Sample at ~4Hz (every 16 ticks) for fast spatial proximity & heatmap computation
    for r_num, r_df in ps.groupby("round_num"):
        r_info = round_lookup.get(int(r_num))
        if r_info is None:
            continue

        live = r_df[r_df["tick"] >= r_info.freeze_end_tick].copy()
        if "is_alive" in live.columns:
            live = live[live["is_alive"].astype(bool)]
        if live.empty:
            continue

        # Subsample every 16 ticks for pairwise spatial calculations
        unique_ticks = np.sort(live["tick"].unique())
        sampled_ticks = unique_ticks[::16] if len(unique_ticks) > 32 else unique_ticks
        samp = live[live["tick"].isin(sampled_ticks)].copy()

        # Round opening kill info
        r_kills = kills[kills["round_num"] == r_num].sort_values("tick") if not kills.empty else pd.DataFrame()
        open_killer = str(r_kills["attacker_steamid"].iloc[0]) if not r_kills.empty and "attacker_steamid" in r_kills.columns else None
        open_victim = str(r_kills["user_steamid"].iloc[0]) if not r_kills.empty and "user_steamid" in r_kills.columns else None

        # Precompute pairwise nearest-teammate distance per sampled tick
        nearest_mate_map: dict[str, list[float]] = {}
        for _, t_df in samp.groupby("tick"):
            for side_val, s_df in t_df.groupby("team_num" if "team_num" in t_df.columns else "team_name"):
                coords = s_df[["X", "Y"]].to_numpy(dtype=np.float64)
                sids = s_df["steamid"].astype(str).tolist()
                if len(sids) <= 1:
                    for s in sids:
                        nearest_mate_map.setdefault(s, []).append(2000.0)
                    continue
                dists = np.hypot(coords[:, None, 0] - coords[None, :, 0], coords[:, None, 1] - coords[None, :, 1])
                np.fill_diagonal(dists, np.inf)
                mins = dists.min(axis=1)
                for s, d in zip(sids, mins):
                    nearest_mate_map.setdefault(s, []).append(float(d))

        r_gren = grenades[grenades["round_num"] == r_num] if not grenades.empty else pd.DataFrame()

        for steamid, p_df in live.groupby("steamid"):
            sid = str(steamid)
            p_df = p_df.sort_values("tick")
            name = str(p_df["name"].iloc[0]) if "name" in p_df.columns else sid
            side = extract_side_from_group(p_df)
            if side == "UNKNOWN":
                continue

            # Weapon usage
            awp_share = 0.0
            if "active_weapon_name" in p_df.columns:
                cats = [classify_weapon(normalize_weapon_name(w)) for w in p_df["active_weapon_name"].dropna().tolist()]
                if cats:
                    awp_share = sum(1 for c in cats if c == "awp") / len(cats)

            # Early-round window: first 25s after freeze_end
            early_cutoff = r_info.freeze_end_tick + 25 * TICK_RATE
            early = p_df[p_df["tick"] <= early_cutoff]
            if early.empty:
                early = p_df

            spawn_x, spawn_y = float(p_df["X"].iloc[0]), float(p_df["Y"].iloc[0])
            early_x, early_y = float(early["X"].median()), float(early["Y"].median())
            early_dist_from_spawn = float(np.hypot(early_x - spawn_x, early_y - spawn_y))

            # Total distance traveled (sampled)
            p_samp = samp[samp["steamid"].astype(str) == sid].sort_values("tick")
            if len(p_samp) >= 2:
                dx = np.diff(p_samp["X"].to_numpy(dtype=np.float64))
                dy = np.diff(p_samp["Y"].to_numpy(dtype=np.float64))
                total_distance = float(np.hypot(dx, dy).sum())
            else:
                total_distance = 0.0

            avg_nearest_mate = float(np.mean(nearest_mate_map.get(sid, [900.0])))
            early_zone = _assign_zone(early_x, early_y, a_site, b_site, mid)

            # Utility & flash activity
            flashes_thrown = 0
            nades_thrown = 0
            if not r_gren.empty and "user_steamid" in r_gren.columns:
                pg = r_gren[r_gren["user_steamid"].astype(str) == sid]
                nades_thrown = len(pg)
                if "grenade_type" in pg.columns:
                    flashes_thrown = int((pg["grenade_type"] == "flash").sum())

            flash_assists = 0
            if not r_kills.empty and "assister_steamid" in r_kills.columns and "assistedflash" in r_kills.columns:
                fa = r_kills[(r_kills["assister_steamid"].astype(str) == sid) & (r_kills["assistedflash"].fillna(False).astype(bool))]
                flash_assists = len(fa)

            is_opening_duel = (sid == open_killer) or (sid == open_victim)
            is_planter = False
            if r_info.bomb_planted and not match.bomb_events.empty and "user_steamid" in match.bomb_events.columns:
                b_r = match.bomb_events[
                    (match.bomb_events["tick"] >= r_info.start_tick)
                    & (match.bomb_events["tick"] <= r_info.end_tick)
                    & (match.bomb_events["user_steamid"].astype(str) == sid)
                ]
                is_planter = not b_r.empty

            # Role classification logic
            if side == "T":
                if awp_share >= 0.30:
                    role = "T_AWPER"
                elif is_opening_duel and avg_nearest_mate < 1300:
                    role = "T_ENTRY"
                elif avg_nearest_mate >= 1250 and not is_planter:
                    role = "T_LURKER"
                elif flash_assists > 0 or flashes_thrown >= 1 or (nades_thrown >= 2 and not is_opening_duel):
                    role = "T_SUPPORT"
                elif early_dist_from_spawn > 1400 and avg_nearest_mate < 800:
                    role = "T_PACK_TRADER"
                else:
                    role = "T_PACK_TRADER" if avg_nearest_mate < 1100 else "T_LURKER"
            else:
                if awp_share >= 0.30:
                    role = "CT_AWPER"
                elif early_dist_from_spawn > 1650 and is_opening_duel:
                    role = "CT_AGGRESSIVE_INFO"
                elif early_zone == "MID" or total_distance > 4200:
                    role = "CT_ROTATOR"
                elif early_zone == "A_SITE":
                    role = "CT_ANCHOR_A"
                elif early_zone == "B_SITE":
                    role = "CT_ANCHOR_B"
                else:
                    role = "CT_ROTATOR" if total_distance > 3000 else "CT_ANCHOR_A"

            round_role_rows.append(
                {
                    "match_id": match.match_id,
                    "round_num": int(r_num),
                    "steamid": sid,
                    "name": name,
                    "side": side,
                    "role": role,
                    "early_zone": early_zone,
                    "awp_share": round(awp_share, 3),
                    "avg_nearest_teammate_dist": round(avg_nearest_mate, 1),
                    "early_dist_from_spawn": round(early_dist_from_spawn, 1),
                    "total_distance": round(total_distance, 1),
                    "is_opening_duel": is_opening_duel,
                    "is_planter": is_planter,
                }
            )

            # Accumulate heatmap points (normalized [0, 1]) per player + side
            if not p_samp.empty:
                key = f"{sid}_{side}"
                if key not in heatmaps:
                    heatmaps[key] = {
                        "steamid": sid,
                        "name": name,
                        "side": side,
                        "map_name": match.map_name,
                        "grid": np.zeros((32, 32), dtype=np.int32),
                        "points": [],
                    }
                xs = np.clip(((p_samp["X"].to_numpy(dtype=np.float64) - x_min) / span), 0.0, 0.9999)
                ys = np.clip(((y_max - p_samp["Y"].to_numpy(dtype=np.float64)) / span), 0.0, 0.9999)
                gx = (xs * 32).astype(np.int32)
                gy = (ys * 32).astype(np.int32)
                np.add.at(heatmaps[key]["grid"], (gy, gx), 1)
                # Store a lightweight subsample of normalized points for canvas rendering
                for px, py in zip(xs[::2], ys[::2]):
                    if len(heatmaps[key]["points"]) < 400:
                        heatmaps[key]["points"].append([round(float(px), 4), round(float(py), 4)])

    roles_df = pd.DataFrame(round_role_rows)
    if roles_df.empty:
        return roles_df, pd.DataFrame(), {}

    # Summarize primary CT & T role per player
    summary_rows: list[dict] = []
    for (sid, side), grp in roles_df.groupby(["steamid", "side"]):
        counts = grp["role"].value_counts()
        primary_role = str(counts.index[0])
        zone_counts = grp["early_zone"].value_counts()
        primary_zone = str(zone_counts.index[0])
        summary_rows.append(
            {
                "match_id": match.match_id,
                "steamid": sid,
                "name": str(grp["name"].iloc[0]),
                "side": side,
                "rounds_played": len(grp),
                "primary_role": primary_role,
                "role_consistency_pct": round(float(counts.iloc[0] / len(grp) * 100.0), 1),
                "primary_zone": primary_zone,
                "avg_isolation_dist": round(float(grp["avg_nearest_teammate_dist"].mean()), 1),
                "avg_distance_per_round": round(float(grp["total_distance"].mean()), 1),
                "role_distribution": {str(k): int(v) for k, v in counts.items()},
            }
        )

    # Convert numpy grids to plain lists for JSON serialization
    serializable_heatmaps = {}
    for k, v in heatmaps.items():
        serializable_heatmaps[k] = {
            "steamid": v["steamid"],
            "name": v["name"],
            "side": v["side"],
            "map_name": v["map_name"],
            "grid": v["grid"].tolist(),
            "points": v["points"],
        }

    return roles_df, pd.DataFrame(summary_rows), serializable_heatmaps
