"""Round segmentation and tick-to-round assignment utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import TICK_RATE
from ..ingest.schema import MatchData, RoundInfo


def _normalize_winner(raw: object) -> str:
    s = str(raw or "").strip().upper()
    if s in ("CT", "3", "COUNTERTERRORIST", "COUNTER-TERRORIST"):
        return "CT"
    if s in ("T", "2", "TERRORIST"):
        return "T"
    return "CT"


def _detect_freeze_end(
    player_states: pd.DataFrame,
    start_tick: int,
    end_tick: int,
    candidate_freeze_tick: int | None,
    tick_rate: int = TICK_RATE,
) -> int:
    """Resolve a valid freeze_end_tick inside [start_tick, end_tick]."""
    if candidate_freeze_tick is not None and start_tick <= candidate_freeze_tick < end_tick:
        return int(candidate_freeze_tick)

    if not player_states.empty and {"tick", "velocity_X", "velocity_Y"}.issubset(player_states.columns):
        sub = player_states[(player_states["tick"] >= start_tick) & (player_states["tick"] < end_tick)]
        if not sub.empty:
            speed_sq = sub["velocity_X"].fillna(0.0) ** 2 + sub["velocity_Y"].fillna(0.0) ** 2
            moving = sub[speed_sq > 25.0]
            if not moving.empty:
                first_move = int(moving["tick"].min())
                # Freeze end is typically just before first movement
                return max(start_tick, min(first_move, end_tick - 1))

    return min(start_tick + 15 * tick_rate, max(start_tick, end_tick - 1))


def extract_rounds(match: MatchData) -> list[RoundInfo]:
    """Build clean RoundInfo list from round_events, metadata, bomb_events, and player_states."""
    tick_min = int(match.player_states["tick"].min()) if not match.player_states.empty else 0
    tick_max = int(match.player_states["tick"].max()) if not match.player_states.empty else 0

    raw_rounds: list[dict] = []
    meta_rounds = match.metadata.get("rounds") if isinstance(match.metadata, dict) else None

    if isinstance(meta_rounds, list) and len(meta_rounds) > 0:
        for idx, r in enumerate(meta_rounds, start=1):
            raw_rounds.append(
                {
                    "round_num": int(r.get("round", idx)),
                    "start_tick": int(r.get("start_tick", tick_min)),
                    "freeze_end_tick": r.get("freeze_end_tick"),
                    "end_tick": int(r.get("end_tick", tick_max)),
                    "winner": _normalize_winner(r.get("winner")),
                    "reason": str(r.get("reason") or "unknown"),
                }
            )
    elif not match.round_events.empty and "tick" in match.round_events.columns:
        re_df = match.round_events.sort_values("tick").reset_index(drop=True)
        # Drop warmup/match-init stubs where winner is missing or tick <= 1
        if "winner" in re_df.columns:
            re_df = re_df[re_df["winner"].notna()].copy()
        if "round" in re_df.columns:
            re_df = re_df[re_df["round"].fillna(0).astype(int) > 0].copy()
        re_df = re_df[re_df["tick"] > 1].reset_index(drop=True)

        # Detect FACEIT / scrim knife-round + mp_restartgame reset via round_starts(round == 1)
        min_live_start = tick_min
        if not match.round_starts.empty and {"tick", "round"}.issubset(match.round_starts.columns):
            rs_r1 = match.round_starts[match.round_starts["round"].fillna(0).astype(int) == 1]
            if not rs_r1.empty:
                last_r1_tick = int(rs_r1["tick"].max())
                if (re_df["tick"] > last_r1_tick).any():
                    re_df = re_df[re_df["tick"] > last_r1_tick].reset_index(drop=True)
                    min_live_start = last_r1_tick

        rs_ticks = (
            sorted(int(t) for t in match.round_starts["tick"].dropna().tolist() if int(t) >= min_live_start)
            if not match.round_starts.empty and "tick" in match.round_starts.columns
            else []
        )
        fe_ticks = (
            sorted(int(t) for t in match.freeze_ends["tick"].dropna().tolist() if int(t) >= min_live_start)
            if not match.freeze_ends.empty and "tick" in match.freeze_ends.columns
            else []
        )

        prev_end = min_live_start
        for idx, row in re_df.iterrows():
            end_tick = int(row["tick"])
            r_num = int(row["round"]) if "round" in re_df.columns and pd.notna(row["round"]) else idx + 1
            rs_candidates = [t for t in rs_ticks if prev_end <= t < end_tick]
            start_tick = rs_candidates[-1] if rs_candidates else prev_end
            fe_candidates = [t for t in fe_ticks if start_tick <= t < end_tick]
            fe_tick = fe_candidates[0] if fe_candidates else None
            raw_rounds.append(
                {
                    "round_num": r_num,
                    "start_tick": start_tick,
                    "freeze_end_tick": fe_tick,
                    "end_tick": end_tick,
                    "winner": _normalize_winner(row.get("winner")),
                    "reason": str(row.get("reason") or "unknown"),
                }
            )
            prev_end = end_tick + 1

    # Filter out warmup / empty zero-length stubs and fix freeze_end_tick
    rounds: list[RoundInfo] = []
    bomb_df = match.bomb_events if not match.bomb_events.empty and "tick" in match.bomb_events.columns else pd.DataFrame()
    defuse_df = match.bomb_defuses if not match.bomb_defuses.empty and "tick" in match.bomb_defuses.columns else pd.DataFrame()

    raw_rounds.sort(key=lambda x: x["end_tick"])
    for seq_idx, r in enumerate(raw_rounds, start=1):
        start_t = int(r["start_tick"])
        end_t = int(r["end_tick"])
        if end_t <= start_t:
            continue
        fe_t = _detect_freeze_end(match.player_states, start_t, end_t, r.get("freeze_end_tick"), match.tick_rate)

        planted = False
        bomb_site = None
        plant_tick = None
        if not bomb_df.empty:
            plants = bomb_df[(bomb_df["tick"] >= start_t) & (bomb_df["tick"] <= end_t)]
            if not plants.empty:
                planted = True
                plant_tick = int(plants["tick"].iloc[0])
                if "site" in plants.columns and pd.notna(plants["site"].iloc[0]):
                    bomb_site = str(plants["site"].iloc[0])

        reason = r["reason"].lower()
        defused = "defus" in reason
        exploded = "explo" in reason or "target_bombed" in reason
        if not defuse_df.empty and "event_name" in defuse_df.columns:
            sub_d = defuse_df[(defuse_df["tick"] >= start_t) & (defuse_df["tick"] <= end_t + 64)]
            if (sub_d["event_name"] == "bomb_defused").any():
                defused = True
            if (sub_d["event_name"] == "bomb_exploded").any():
                exploded = True

        rounds.append(
            RoundInfo(
                round_num=seq_idx,
                start_tick=start_t,
                freeze_end_tick=fe_t,
                end_tick=end_t,
                winner=r["winner"],
                reason=r["reason"],
                bomb_planted=planted,
                bomb_site=bomb_site,
                plant_tick=plant_tick,
                defused=defused,
                exploded=exploded,
            )
        )

    return rounds


def assign_round_numbers(df: pd.DataFrame, rounds: list[RoundInfo], tick_col: str = "tick") -> pd.DataFrame:
    """Attach `round_num` to any DataFrame containing a tick column using vectorized search."""
    if df.empty or tick_col not in df.columns or not rounds:
        out = df.copy()
        if not out.empty and "round_num" not in out.columns:
            out["round_num"] = pd.Series(dtype="Int64")
        return out

    starts = np.array([r.start_tick for r in rounds], dtype=np.int64)
    ends = np.array([r.end_tick for r in rounds], dtype=np.int64)
    rnums = np.array([r.round_num for r in rounds], dtype=np.int64)

    ticks = df[tick_col].to_numpy(dtype=np.int64)
    idx = np.searchsorted(ends, ticks, side="left")
    valid = (idx < len(rounds)) & (ticks >= starts[np.minimum(idx, len(rounds) - 1)])

    assigned = np.full(len(df), -1, dtype=np.int64)
    assigned[valid] = rnums[idx[valid]]

    out = df.copy()
    out["round_num"] = assigned
    return out[out["round_num"] > 0].copy()


def compute_effective_damage(damage_df: pd.DataFrame, rounds: list[RoundInfo]) -> pd.DataFrame:
    """Attach `round_num` and non-overkill `actual_dmg_health` (excluding self-damage)."""
    if damage_df.empty or not rounds:
        return pd.DataFrame()
    dmg = assign_round_numbers(damage_df, rounds)
    if dmg.empty:
        return dmg

    dmg = dmg.sort_values("tick").reset_index(drop=True)
    if "dmg_health" not in dmg.columns:
        dmg["actual_dmg_health"] = 0.0
        return dmg

    has_vic = "user_steamid" in dmg.columns
    has_att = "attacker_steamid" in dmg.columns
    has_hp = "health" in dmg.columns

    vic_hp: dict[tuple[int, str], float] = {}
    actual_vals = np.zeros(len(dmg), dtype=np.float64)

    for i, row in enumerate(dmg.itertuples(index=False)):
        rn = int(getattr(row, "round_num"))
        raw_d = float(getattr(row, "dmg_health") or 0.0)
        vic = str(getattr(row, "user_steamid")) if has_vic else ""
        att = str(getattr(row, "attacker_steamid")) if has_att else ""

        if has_vic and has_att and att == vic:
            # Exclude self-damage from ADR/damage ROI
            actual_vals[i] = 0.0
            if has_hp and pd.notna(getattr(row, "health")):
                vic_hp[(rn, vic)] = max(0.0, float(getattr(row, "health")))
            continue

        if has_vic and has_hp and pd.notna(getattr(row, "health")):
            rem_hp = max(0.0, float(getattr(row, "health")))
            prev_hp = vic_hp.get((rn, vic), 100.0)
            actual = min(raw_d, prev_hp) if rem_hp == 0.0 else raw_d
            vic_hp[(rn, vic)] = rem_hp
        else:
            actual = min(raw_d, 100.0)
        actual_vals[i] = max(0.0, actual)

    dmg["actual_dmg_health"] = actual_vals
    return dmg
