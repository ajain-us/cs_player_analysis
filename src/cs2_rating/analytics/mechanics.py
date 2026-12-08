"""Mechanical skill metrics: counter-strafing, crosshair smoothness, headshot rate, and shot discipline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import BUTTON_BITS, TICK_RATE, classify_weapon, normalize_weapon_name
from ..ingest.schema import MatchData, RoundInfo
from .rounds import assign_round_numbers, compute_effective_damage


def _wrap_angle_diff(series: pd.Series) -> np.ndarray:
    arr = series.diff().fillna(0.0).to_numpy(dtype=np.float64)
    arr = np.where(arr > 180.0, arr - 360.0, arr)
    arr = np.where(arr < -180.0, arr + 360.0, arr)
    return arr


def _extract_shot_events(match: MatchData, rounds: list[RoundInfo]) -> pd.DataFrame:
    """Return shot ticks per player from weapon_fire, or rising-edge FIRE input ticks as fallback."""
    if not match.weapon_fire.empty and {"tick", "user_steamid"}.issubset(match.weapon_fire.columns):
        wf = assign_round_numbers(match.weapon_fire, rounds)
        if not wf.empty:
            out = wf.rename(columns={"user_steamid": "steamid"}).copy()
            out["steamid"] = out["steamid"].astype(str)
            if "weapon" not in out.columns:
                out["weapon"] = "unknown"
            return out[["tick", "round_num", "steamid", "weapon"]]

    if match.player_inputs.empty:
        return pd.DataFrame(columns=["tick", "round_num", "steamid", "weapon"])

    pi = assign_round_numbers(match.player_inputs, rounds)
    if pi.empty:
        return pd.DataFrame(columns=["tick", "round_num", "steamid", "weapon"])

    shot_rows: list[pd.DataFrame] = []
    for sid, grp in pi.groupby("steamid"):
        grp = grp.sort_values("tick")
        if "FIRE" in grp.columns:
            fire_arr = grp["FIRE"].fillna(False).astype(bool).to_numpy()
        elif "buttons" in grp.columns:
            btn = grp["buttons"].fillna(0).to_numpy(dtype=np.int64)
            fire_arr = (btn & BUTTON_BITS["IN_ATTACK"]) != 0
        else:
            continue

        # Rising edge of FIRE press
        rising = fire_arr & ~np.r_[False, fire_arr[:-1]]
        sub = grp.loc[rising, ["tick", "round_num"]].copy()
        if not sub.empty:
            sub["steamid"] = str(sid)
            sub["weapon"] = "unknown"
            shot_rows.append(sub)

    if not shot_rows:
        return pd.DataFrame(columns=["tick", "round_num", "steamid", "weapon"])
    return pd.concat(shot_rows, ignore_index=True)


def compute_mechanics_metrics(match: MatchData, rounds: list[RoundInfo]) -> pd.DataFrame:
    """Compute per-player mechanical skill metrics across the match."""
    if match.player_states.empty or not rounds:
        return pd.DataFrame()

    ps = assign_round_numbers(match.player_states, rounds)
    if ps.empty:
        return pd.DataFrame()

    shots = _extract_shot_events(match, rounds)
    kills = assign_round_numbers(match.kills, rounds) if not match.kills.empty else pd.DataFrame()
    damage = compute_effective_damage(match.damage, rounds) if not match.damage.empty else pd.DataFrame()

    round_lookup = {r.round_num: r for r in rounds}
    rows: list[dict] = []

    for steamid, p_df in ps.groupby("steamid"):
        sid = str(steamid)
        p_df = p_df.sort_values("tick")
        name = str(p_df["name"].iloc[0]) if "name" in p_df.columns else sid

        # Filter to live ticks after freeze end
        live_parts = []
        for r_num, r_grp in p_df.groupby("round_num"):
            ri = round_lookup.get(int(r_num))
            if ri is None:
                continue
            sub = r_grp[r_grp["tick"] >= ri.freeze_end_tick]
            if "is_alive" in sub.columns:
                sub = sub[sub["is_alive"].astype(bool)]
            if not sub.empty:
                live_parts.append(sub)

        if not live_parts:
            continue
        live = pd.concat(live_parts, ignore_index=True)

        # Horizontal speed per tick
        vx = live["velocity_X"].fillna(0.0).to_numpy(dtype=np.float64) if "velocity_X" in live.columns else np.zeros(len(live))
        vy = live["velocity_Y"].fillna(0.0).to_numpy(dtype=np.float64) if "velocity_Y" in live.columns else np.zeros(len(live))
        speed = np.hypot(vx, vy)
        live["horiz_speed"] = speed

        # Angle smoothness / crosshair stability
        dpitch = _wrap_angle_diff(live["pitch"]) if "pitch" in live.columns else np.zeros(len(live))
        dyaw = _wrap_angle_diff(live["yaw"]) if "yaw" in live.columns else np.zeros(len(live))
        ang_vel = np.hypot(dpitch, dyaw)
        # Ignore round transitions where diff is huge (>45 deg/tick)
        ang_vel_clean = ang_vel[ang_vel < 45.0]
        crosshair_jitter = float(np.std(ang_vel_clean)) if len(ang_vel_clean) > 0 else 0.0
        # Crosshair height discipline: smaller |pitch| during non-vertical traversal implies head-level pre-aim
        mean_abs_pitch = float(np.abs(live["pitch"].dropna()).mean()) if "pitch" in live.columns else 10.0

        # Counter-strafing quality at shot ticks
        p_shots = shots[shots["steamid"] == sid] if not shots.empty else pd.DataFrame()
        total_shots = len(p_shots)
        counter_strafe_pct = 0.0
        avg_shot_speed = 0.0
        airborne_shot_pct = 0.0
        merged_shots = pd.DataFrame()

        if total_shots > 0:
            merged_shots = p_shots.merge(
                live[["tick", "horiz_speed", "active_weapon_name"] + (["is_airborne"] if "is_airborne" in live.columns else [])],
                on="tick",
                how="inner",
            )
            # Exclude knife/utility swings from counter-strafe calculation
            if not merged_shots.empty:
                w_col = merged_shots["active_weapon_name"] if "active_weapon_name" in merged_shots.columns else merged_shots["weapon"]
                cats = [classify_weapon(normalize_weapon_name(w)) for w in w_col.tolist()]
                gun_mask = np.array([c in ("rifle", "pistol", "awp", "sniper", "smg", "heavy") for c in cats])
                precision_mask = np.array([c in ("rifle", "pistol", "awp", "sniper") for c in cats])

                gun_shots = merged_shots[gun_mask]
                prec_shots = merged_shots[precision_mask] if precision_mask.any() else gun_shots

                if not prec_shots.empty:
                    # CS2 accurate velocity threshold (~85 units/s for rifles/pistols)
                    counter_strafe_pct = float((prec_shots["horiz_speed"] <= 85.0).mean() * 100.0)
                    avg_shot_speed = float(prec_shots["horiz_speed"].mean())
                if not gun_shots.empty and "is_airborne" in gun_shots.columns:
                    airborne_shot_pct = float(gun_shots["is_airborne"].fillna(False).astype(bool).mean() * 100.0)

        # Kills & headshots
        p_kills = kills[kills["attacker_steamid"].astype(str) == sid] if not kills.empty and "attacker_steamid" in kills.columns else pd.DataFrame()
        n_kills = len(p_kills)
        n_hs = int(p_kills["headshot"].fillna(False).astype(bool).sum()) if not p_kills.empty and "headshot" in p_kills.columns else 0
        hs_pct = (n_hs / n_kills * 100.0) if n_kills > 0 else 0.0

        # Damage / hit accuracy proxy
        p_dmg = damage[damage["attacker_steamid"].astype(str) == sid] if not damage.empty and "attacker_steamid" in damage.columns else pd.DataFrame()
        gun_hits = 0
        if not p_dmg.empty:
            if "weapon" in p_dmg.columns:
                gun_hits = int(
                    sum(1 for w in p_dmg["weapon"].tolist() if classify_weapon(normalize_weapon_name(w)) not in ("utility", "knife"))
                )
            else:
                gun_hits = len(p_dmg)

        hit_rate_pct = min(100.0, (gun_hits / max(total_shots, 1) * 100.0)) if total_shots > 0 else 0.0

        # Time-to-kill / burst efficiency: median time from first damage to kill on same victim in a round
        ttd_samples: list[float] = []
        if not p_kills.empty and not p_dmg.empty and {"user_steamid", "tick", "round_num"}.issubset(p_kills.columns):
            for _, kr in p_kills.iterrows():
                vic = str(kr["user_steamid"])
                rn = kr["round_num"]
                ktick = int(kr["tick"])
                prior_hits = p_dmg[
                    (p_dmg["round_num"] == rn)
                    & (p_dmg["user_steamid"].astype(str) == vic)
                    & (p_dmg["tick"] <= ktick)
                    & (p_dmg["tick"] >= ktick - 5 * TICK_RATE)
                ]
                if not prior_hits.empty:
                    first_hit = int(prior_hits["tick"].min())
                    ttd_samples.append((ktick - first_hit) / TICK_RATE * 1000.0)
        median_ttk_ms = float(np.median(ttd_samples)) if ttd_samples else 280.0

        # Per-weapon breakdown for this player
        weapon_map: dict[str, dict] = {}
        def _wrec(wname: str) -> dict:
            if wname not in weapon_map:
                weapon_map[wname] = {"weapon": wname, "kills": 0, "headshots": 0, "damage": 0.0, "shots": 0, "hits": 0, "cs_shots": 0}
            return weapon_map[wname]

        if total_shots > 0 and "merged_shots" in locals() and not merged_shots.empty:
            w_col_s = merged_shots["active_weapon_name"] if "active_weapon_name" in merged_shots.columns else merged_shots["weapon"]
            for w_raw, spd in zip(w_col_s.tolist(), merged_shots["horiz_speed"].tolist()):
                wn = normalize_weapon_name(w_raw)
                if classify_weapon(wn) in ("knife", "utility", "c4", "unknown"):
                    continue
                rec = _wrec(wn)
                rec["shots"] += 1
                if spd <= 85.0:
                    rec["cs_shots"] += 1

        if not p_kills.empty and "weapon" in p_kills.columns:
            hs_flags = p_kills["headshot"].fillna(False).astype(bool).tolist() if "headshot" in p_kills.columns else [False] * len(p_kills)
            for w_raw, is_hs in zip(p_kills["weapon"].tolist(), hs_flags):
                wn = normalize_weapon_name(w_raw)
                rec = _wrec(wn)
                rec["kills"] += 1
                if is_hs:
                    rec["headshots"] += 1

        if not p_dmg.empty and "weapon" in p_dmg.columns:
            dcol = "actual_dmg_health" if "actual_dmg_health" in p_dmg.columns else "dmg_health"
            for w_raw, dval in zip(p_dmg["weapon"].tolist(), p_dmg[dcol].fillna(0).tolist()):
                wn = normalize_weapon_name(w_raw)
                rec = _wrec(wn)
                rec["damage"] += float(dval or 0.0)
                if classify_weapon(wn) not in ("utility", "knife", "c4"):
                    rec["hits"] += 1

        weapon_stats = sorted(
            [
                {
                    "weapon": v["weapon"],
                    "kills": int(v["kills"]),
                    "headshots": int(v["headshots"]),
                    "damage": round(float(v["damage"]), 1),
                    "shots": int(v["shots"]),
                    "hits": int(v["hits"]),
                    "cs_shots": int(v["cs_shots"]),
                }
                for v in weapon_map.values()
                if v["kills"] > 0 or v["damage"] > 0 or v["shots"] >= 3
            ],
            key=lambda x: (x["kills"], x["damage"]),
            reverse=True,
        )

        rows.append(
            {
                "match_id": match.match_id,
                "steamid": sid,
                "name": name,
                "total_shots": int(total_shots),
                "gun_hits": int(gun_hits),
                "hit_rate_pct": round(hit_rate_pct, 1),
                "kills": int(n_kills),
                "headshots": int(n_hs),
                "headshot_pct": round(hs_pct, 1),
                "counter_strafe_pct": round(counter_strafe_pct, 1),
                "avg_shot_speed": round(avg_shot_speed, 1),
                "airborne_shot_pct": round(airborne_shot_pct, 1),
                "crosshair_jitter": round(crosshair_jitter, 3),
                "mean_abs_pitch": round(mean_abs_pitch, 2),
                "median_ttk_ms": round(median_ttk_ms, 1),
                "weapon_stats": weapon_stats,
            }
        )

    return pd.DataFrame(rows)
