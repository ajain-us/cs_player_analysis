"""Feature extraction for temporal CS2 Round Win-Probability (WPA) neural network training and inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..analytics.resources import _normalize_side
from ..analytics.rounds import assign_round_numbers, extract_rounds
from ..config import MAP_OVERVIEWS, TICK_RATE, classify_weapon, normalize_weapon_name
from ..ingest.schema import MatchData, RoundInfo

STATE_FEATURE_NAMES: list[str] = [
    "time_elapsed_norm",
    "bomb_planted",
    "bomb_time_remaining_norm",
    "ct_alive_norm",
    "t_alive_norm",
    "alive_diff_norm",
    "ct_hp_norm",
    "t_hp_norm",
    "hp_diff_norm",
    "ct_equip_norm",
    "t_equip_norm",
    "ct_has_awp",
    "t_has_awp",
    "ct_defusers_norm",
    "ct_armor_norm",
    "t_armor_norm",
    "ct_site_prox",
    "t_site_prox",
    "ct_retake_prox",
    "t_bomb_guard_prox",
]


@dataclass
class RoundSequenceSample:
    """One round's causal feature sequence (T, F) and binary label (1.0=CT win, 0.0=T win)."""

    match_id: str
    round_num: int
    ticks: np.ndarray  # (T,) int64
    features: np.ndarray  # (T, F) float32
    ct_win: float


def compute_state_vector_at_tick(
    tick_df: pd.DataFrame,
    tick: int,
    r_info: RoundInfo,
    site_centers: tuple[tuple[float, float], tuple[float, float]],
    tick_rate: int = TICK_RATE,
    plant_xy: tuple[float, float] | None = None,
) -> np.ndarray:
    """Compute the 20-dim normalized CT-perspective global state vector at a given tick."""
    elapsed_sec = max(0.0, (tick - r_info.freeze_end_tick) / float(tick_rate))
    time_elapsed_norm = min(1.5, elapsed_sec / 115.0)

    planted = 1.0 if (r_info.bomb_planted and r_info.plant_tick is not None and tick >= r_info.plant_tick) else 0.0
    if planted > 0.5 and r_info.plant_tick is not None:
        since_plant = max(0.0, (tick - r_info.plant_tick) / float(tick_rate))
        bomb_rem = max(0.0, (40.0 - since_plant) / 40.0)
    else:
        bomb_rem = 0.0

    ct_alive = t_alive = 0
    ct_hp = t_hp = 0.0
    ct_eq = t_eq = 0.0
    ct_armor = t_armor = 0.0
    ct_awp = t_awp = 0.0
    ct_def = 0.0
    ct_dists: list[float] = []
    t_dists: list[float] = []
    ct_bomb_dists: list[float] = []
    t_bomb_dists: list[float] = []

    a_site, b_site = site_centers

    if not tick_df.empty:
        for _, row in tick_df.iterrows():
            if "is_alive" in tick_df.columns and not bool(row.get("is_alive", False)):
                continue
            side = _normalize_side(row.get("team_name"), row.get("team_num"))
            hp = max(0.0, float(row.get("health", 0) or 0))
            if hp <= 0.0:
                continue
            eq = max(0.0, float(row.get("current_equip_value", 0) or 0))
            arm = max(0.0, float(row.get("armor_value", 0) or 0))
            w_cat = classify_weapon(normalize_weapon_name(row.get("active_weapon_name")))

            x = float(row.get("X", 0.0) or 0.0)
            y = float(row.get("Y", 0.0) or 0.0)
            min_site_d = min(np.hypot(x - a_site[0], y - a_site[1]), np.hypot(x - b_site[0], y - b_site[1]))
            prox = max(0.0, 1.0 - min_site_d / 3500.0)
            if planted > 0.5:
                bomb_d = np.hypot(x - plant_xy[0], y - plant_xy[1]) if plant_xy is not None else min_site_d
                bomb_prox = max(0.0, 1.0 - bomb_d / 3500.0)
            else:
                bomb_prox = 0.0

            if side == "CT":
                ct_alive += 1
                ct_hp += hp
                ct_eq += eq
                ct_armor += arm
                if w_cat == "awp":
                    ct_awp = 1.0
                if bool(row.get("has_defuser", False)):
                    ct_def += 1.0
                ct_dists.append(prox)
                ct_bomb_dists.append(bomb_prox)
            elif side == "T":
                t_alive += 1
                t_hp += hp
                t_eq += eq
                t_armor += arm
                if w_cat == "awp":
                    t_awp = 1.0
                t_dists.append(prox)
                t_bomb_dists.append(bomb_prox)

    ct_prox = float(np.mean(ct_dists)) if ct_dists else 0.0
    t_prox = float(np.mean(t_dists)) if t_dists else 0.0
    ct_retake_prox = float(np.mean(ct_bomb_dists)) if (planted > 0.5 and ct_bomb_dists) else 0.0
    t_guard_prox = float(np.mean(t_bomb_dists)) if (planted > 0.5 and t_bomb_dists) else 0.0

    return np.array(
        [
            time_elapsed_norm,
            planted,
            bomb_rem,
            ct_alive / 5.0,
            t_alive / 5.0,
            (ct_alive - t_alive) / 5.0,
            ct_hp / 500.0,
            t_hp / 500.0,
            (ct_hp - t_hp) / 500.0,
            ct_eq / 25000.0,
            t_eq / 25000.0,
            ct_awp,
            t_awp,
            ct_def / 5.0,
            ct_armor / 500.0,
            t_armor / 500.0,
            ct_prox,
            t_prox,
            ct_retake_prox,
            t_guard_prox,
        ],
        dtype=np.float32,
    )


def _get_site_centers(match: MatchData, ps: pd.DataFrame) -> tuple[tuple[float, float], tuple[float, float]]:
    ov = MAP_OVERVIEWS.get(match.map_name)
    if ov is not None:
        return ov.a_site, ov.b_site
    if ps.empty or not {"X", "Y"}.issubset(ps.columns):
        return (0.0, 0.0), (1000.0, 1000.0)
    cx, cy = float(ps["X"].median()), float(ps["Y"].median())
    return (cx - 800.0, cy + 400.0), (cx + 800.0, cy + 400.0)


def _resolve_plant_xy(
    r_info: RoundInfo,
    r_ps: pd.DataFrame,
    bomb_events: pd.DataFrame,
) -> tuple[float, float] | None:
    if not r_info.bomb_planted or r_info.plant_tick is None or r_ps.empty or not {"X", "Y", "tick"}.issubset(r_ps.columns):
        return None
    planter_sid = None
    if not bomb_events.empty and {"tick", "user_steamid"}.issubset(bomb_events.columns):
        b_sub = bomb_events[(bomb_events["tick"] >= r_info.start_tick) & (bomb_events["tick"] <= r_info.end_tick)]
        if not b_sub.empty and pd.notna(b_sub["user_steamid"].iloc[0]):
            planter_sid = str(b_sub["user_steamid"].iloc[0])
    if planter_sid is None or "steamid" not in r_ps.columns:
        return None
    p_rows = r_ps[r_ps["steamid"].astype(str) == planter_sid]
    if p_rows.empty:
        return None
    nearest_idx = (p_rows["tick"].astype(np.int64) - int(r_info.plant_tick)).abs().idxmin()
    row = p_rows.loc[nearest_idx]
    if abs(int(row["tick"]) - int(r_info.plant_tick)) > 256:
        return None
    return float(row["X"] or 0.0), float(row["Y"] or 0.0)


def _vectorize_round_features(
    sub_ps: pd.DataFrame,
    chosen_arr: np.ndarray,
    r_info: RoundInfo,
    site_centers: tuple[tuple[float, float], tuple[float, float]],
    tick_rate: int,
    plant_xy: tuple[float, float] | None,
) -> np.ndarray:
    """Vectorized 20-dim feature matrix (T, 20) matching compute_state_vector_at_tick."""
    n_ticks = len(chosen_arr)
    out = np.zeros((n_ticks, len(STATE_FEATURE_NAMES)), dtype=np.float32)

    elapsed_sec = np.maximum(0.0, (chosen_arr.astype(np.float64) - float(r_info.freeze_end_tick)) / float(tick_rate))
    out[:, 0] = np.minimum(1.5, elapsed_sec / 115.0).astype(np.float32)

    if r_info.bomb_planted and r_info.plant_tick is not None:
        planted = (chosen_arr >= int(r_info.plant_tick)).astype(np.float32)
        since_plant = np.maximum(0.0, (chosen_arr.astype(np.float64) - float(r_info.plant_tick)) / float(tick_rate))
        bomb_rem = np.where(planted > 0.5, np.maximum(0.0, (40.0 - since_plant) / 40.0), 0.0).astype(np.float32)
    else:
        planted = np.zeros(n_ticks, dtype=np.float32)
        bomb_rem = np.zeros(n_ticks, dtype=np.float32)

    out[:, 1] = planted
    out[:, 2] = bomb_rem

    if sub_ps.empty:
        return out

    hp = pd.to_numeric(sub_ps["health"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64) if "health" in sub_ps.columns else np.zeros(len(sub_ps))
    alive = hp > 0.0
    if "is_alive" in sub_ps.columns:
        alive = alive & sub_ps["is_alive"].fillna(False).to_numpy(dtype=bool)
    if not np.any(alive):
        return out

    df_a = sub_ps.loc[alive]
    ticks_a = df_a["tick"].to_numpy(dtype=np.int64)
    t_idx = np.searchsorted(chosen_arr, ticks_a)
    valid_t = (t_idx >= 0) & (t_idx < n_ticks) & (chosen_arr[np.minimum(t_idx, n_ticks - 1)] == ticks_a)
    if not np.any(valid_t):
        return out
    if not np.all(valid_t):
        df_a = df_a.iloc[valid_t]
        t_idx = t_idx[valid_t]

    if "team_name" in df_a.columns:
        tn = df_a["team_name"].fillna("").astype(str).str.strip().str.upper()
    else:
        tn = pd.Series("", index=df_a.index)
    is_ct = tn.isin(("CT", "COUNTERTERRORIST", "COUNTER-TERRORIST")).to_numpy(dtype=bool, copy=True)
    is_t = tn.isin(("T", "TERRORIST")).to_numpy(dtype=bool, copy=True)
    if "team_num" in df_a.columns:
        tnum = pd.to_numeric(df_a["team_num"], errors="coerce")
        unknown = ~(is_ct | is_t)
        is_ct = is_ct | (unknown & (tnum == 3).to_numpy(dtype=bool))
        is_t = is_t | (unknown & (tnum == 2).to_numpy(dtype=bool))

    hp_a = np.maximum(0.0, pd.to_numeric(df_a["health"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64))
    eq_a = np.maximum(0.0, pd.to_numeric(df_a["current_equip_value"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)) if "current_equip_value" in df_a.columns else np.zeros(len(df_a))
    arm_a = np.maximum(0.0, pd.to_numeric(df_a["armor_value"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)) if "armor_value" in df_a.columns else np.zeros(len(df_a))
    def_a = df_a["has_defuser"].fillna(False).to_numpy(dtype=np.float64) if "has_defuser" in df_a.columns else np.zeros(len(df_a))

    if "active_weapon_name" in df_a.columns:
        uniq_w = df_a["active_weapon_name"].dropna().unique().tolist()
        awp_map = {w: (classify_weapon(normalize_weapon_name(w)) == "awp") for w in uniq_w}
        awp_a = df_a["active_weapon_name"].map(awp_map).fillna(False).to_numpy(dtype=np.float64)
    else:
        awp_a = np.zeros(len(df_a), dtype=np.float64)

    x_a = pd.to_numeric(df_a["X"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64) if "X" in df_a.columns else np.zeros(len(df_a))
    y_a = pd.to_numeric(df_a["Y"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64) if "Y" in df_a.columns else np.zeros(len(df_a))

    a_site, b_site = site_centers
    min_site_d = np.minimum(
        np.hypot(x_a - a_site[0], y_a - a_site[1]),
        np.hypot(x_a - b_site[0], y_a - b_site[1]),
    )
    prox_a = np.maximum(0.0, 1.0 - min_site_d / 3500.0)
    if plant_xy is not None:
        bomb_d = np.hypot(x_a - plant_xy[0], y_a - plant_xy[1])
        bomb_prox_a = np.maximum(0.0, 1.0 - bomb_d / 3500.0)
    else:
        bomb_prox_a = prox_a

    ct_f = is_ct.astype(np.float64)
    t_f = is_t.astype(np.float64)

    ct_alive = np.bincount(t_idx, weights=ct_f, minlength=n_ticks)
    t_alive = np.bincount(t_idx, weights=t_f, minlength=n_ticks)
    ct_hp = np.bincount(t_idx, weights=hp_a * ct_f, minlength=n_ticks)
    t_hp = np.bincount(t_idx, weights=hp_a * t_f, minlength=n_ticks)
    ct_eq = np.bincount(t_idx, weights=eq_a * ct_f, minlength=n_ticks)
    t_eq = np.bincount(t_idx, weights=eq_a * t_f, minlength=n_ticks)
    ct_awp = (np.bincount(t_idx, weights=awp_a * ct_f, minlength=n_ticks) > 0.0).astype(np.float32)
    t_awp = (np.bincount(t_idx, weights=awp_a * t_f, minlength=n_ticks) > 0.0).astype(np.float32)
    ct_def = np.bincount(t_idx, weights=def_a * ct_f, minlength=n_ticks)
    ct_arm = np.bincount(t_idx, weights=arm_a * ct_f, minlength=n_ticks)
    t_arm = np.bincount(t_idx, weights=arm_a * t_f, minlength=n_ticks)
    ct_prox = np.where(ct_alive > 0, np.bincount(t_idx, weights=prox_a * ct_f, minlength=n_ticks) / np.maximum(ct_alive, 1.0), 0.0)
    t_prox = np.where(t_alive > 0, np.bincount(t_idx, weights=prox_a * t_f, minlength=n_ticks) / np.maximum(t_alive, 1.0), 0.0)

    is_planted_mask = planted > 0.5
    ct_retake = np.where(is_planted_mask & (ct_alive > 0), np.bincount(t_idx, weights=bomb_prox_a * ct_f, minlength=n_ticks) / np.maximum(ct_alive, 1.0), 0.0)
    t_guard = np.where(is_planted_mask & (t_alive > 0), np.bincount(t_idx, weights=bomb_prox_a * t_f, minlength=n_ticks) / np.maximum(t_alive, 1.0), 0.0)

    out[:, 3] = (ct_alive / 5.0).astype(np.float32)
    out[:, 4] = (t_alive / 5.0).astype(np.float32)
    out[:, 5] = ((ct_alive - t_alive) / 5.0).astype(np.float32)
    out[:, 6] = (ct_hp / 500.0).astype(np.float32)
    out[:, 7] = (t_hp / 500.0).astype(np.float32)
    out[:, 8] = ((ct_hp - t_hp) / 500.0).astype(np.float32)
    out[:, 9] = (ct_eq / 25000.0).astype(np.float32)
    out[:, 10] = (t_eq / 25000.0).astype(np.float32)
    out[:, 11] = ct_awp
    out[:, 12] = t_awp
    out[:, 13] = (ct_def / 5.0).astype(np.float32)
    out[:, 14] = (ct_arm / 500.0).astype(np.float32)
    out[:, 15] = (t_arm / 500.0).astype(np.float32)
    out[:, 16] = ct_prox.astype(np.float32)
    out[:, 17] = t_prox.astype(np.float32)
    out[:, 18] = ct_retake.astype(np.float32)
    out[:, 19] = t_guard.astype(np.float32)
    return out


def extract_round_sequences(
    match: MatchData,
    rounds: list[RoundInfo] | None = None,
    sample_interval_sec: float = 2.0,
) -> list[RoundSequenceSample]:
    """Extract causal feature sequences per round for NN training and WPA evaluation."""
    if match.player_states.empty:
        return []
    if rounds is None:
        rounds = extract_rounds(match)
    if not rounds:
        return []

    ps = assign_round_numbers(match.player_states, rounds)
    if ps.empty:
        return []

    kills = assign_round_numbers(match.kills, rounds) if not match.kills.empty else pd.DataFrame()
    site_centers = _get_site_centers(match, ps)
    step_ticks = max(16, int(sample_interval_sec * match.tick_rate))

    samples: list[RoundSequenceSample] = []
    round_lookup = {r.round_num: r for r in rounds}

    for r_num, r_ps in ps.groupby("round_num"):
        r_info = round_lookup.get(int(r_num))
        if r_info is None:
            continue

        available_ticks = np.sort(r_ps["tick"].unique())
        if len(available_ticks) == 0:
            continue

        # Base grid ticks after freeze end + critical pre/post-kill & plant ticks
        post_fe = available_ticks[available_ticks >= r_info.freeze_end_tick]
        if len(post_fe) == 0:
            post_fe = available_ticks

        grid_ticks = set(int(t) for t in post_fe[::step_ticks])
        grid_ticks.add(int(post_fe[0]))
        grid_ticks.add(int(post_fe[-1]))

        if not kills.empty and "tick" in kills.columns:
            rk = kills[kills["round_num"] == r_num]
            for kt in rk["tick"].tolist():
                kt_i = int(kt)
                for offset in (-4, 4):
                    idx = int(np.searchsorted(available_ticks, kt_i + offset))
                    idx = min(max(idx, 0), len(available_ticks) - 1)
                    grid_ticks.add(int(available_ticks[idx]))

        if r_info.bomb_planted and r_info.plant_tick is not None:
            for offset in (-4, 4):
                idx = int(np.searchsorted(available_ticks, r_info.plant_tick + offset))
                idx = min(max(idx, 0), len(available_ticks) - 1)
                grid_ticks.add(int(available_ticks[idx]))

        chosen_arr = np.array(sorted(grid_ticks), dtype=np.int64)
        sub_ps = r_ps[r_ps["tick"].isin(chosen_arr)]
        plant_xy = _resolve_plant_xy(r_info, r_ps, match.bomb_events)
        features = _vectorize_round_features(
            sub_ps=sub_ps,
            chosen_arr=chosen_arr,
            r_info=r_info,
            site_centers=site_centers,
            tick_rate=match.tick_rate,
            plant_xy=plant_xy,
        )
        if len(features) == 0:
            continue

        samples.append(
            RoundSequenceSample(
                match_id=match.match_id,
                round_num=int(r_num),
                ticks=chosen_arr,
                features=features,
                ct_win=1.0 if r_info.winner == "CT" else 0.0,
            )
        )

    return samples


def save_training_dataset(samples: list[RoundSequenceSample], output_path: str | Path) -> Path:
    """Persist extracted round sequences to compressed NPZ for fast PyTorch training."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not samples:
        np.savez_compressed(
            output_path,
            flat_x=np.zeros((0, len(STATE_FEATURE_NAMES)), dtype=np.float32),
            lengths=np.zeros(0, dtype=np.int64),
            labels=np.zeros(0, dtype=np.float32),
            match_ids=np.array([], dtype=str),
            round_nums=np.zeros(0, dtype=np.int64),
        )
        return output_path

    flat_x = np.concatenate([s.features for s in samples], axis=0).astype(np.float32)
    lengths = np.array([len(s.features) for s in samples], dtype=np.int64)
    labels = np.array([s.ct_win for s in samples], dtype=np.float32)
    match_ids = np.array([s.match_id for s in samples], dtype=str)
    round_nums = np.array([s.round_num for s in samples], dtype=np.int64)
    np.savez_compressed(output_path, flat_x=flat_x, lengths=lengths, labels=labels, match_ids=match_ids, round_nums=round_nums)
    return output_path


def load_training_dataset(npz_path: str | Path) -> list[RoundSequenceSample]:
    """Load persisted round sequences from NPZ for instant retraining/benchmarking."""
    data = np.load(Path(npz_path), allow_pickle=False)
    flat_x = data["flat_x"].astype(np.float32)
    lengths = data["lengths"].astype(np.int64)
    labels = data["labels"].astype(np.float32)
    match_ids = data["match_ids"].tolist() if "match_ids" in data.files else ["archive"] * len(lengths)
    round_nums = data["round_nums"].tolist() if "round_nums" in data.files else list(range(1, len(lengths) + 1))

    samples: list[RoundSequenceSample] = []
    offset = 0
    for idx, seq_len in enumerate(lengths.tolist()):
        seq_x = flat_x[offset : offset + seq_len]
        offset += seq_len
        samples.append(
            RoundSequenceSample(
                match_id=str(match_ids[idx]),
                round_num=int(round_nums[idx]),
                ticks=np.arange(seq_len, dtype=np.int64),
                features=seq_x,
                ct_win=float(labels[idx]),
            )
        )
    return samples
