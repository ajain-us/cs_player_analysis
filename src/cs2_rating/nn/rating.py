"""Hybrid Rating Engine combining NN Round Win-Probability-Added (WPA) with 5 interpretable pillars."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from ..analytics.resources import extract_side_from_group
from ..analytics.rounds import assign_round_numbers
from ..config import DEFAULT_MODEL_PATH, normalize_weapon_name, resolve_model_path
from ..ingest.schema import MatchData, RoundInfo
from .dataset import STATE_FEATURE_NAMES, RoundSequenceSample, extract_round_sequences
from .model import CS2WinProbNet


def _logistic_prior_ct_probs(features: np.ndarray) -> np.ndarray:
    """Calibrated fallback CT win-probability prior when no trained NN checkpoint is present."""
    # Indices from STATE_FEATURE_NAMES:
    # 1=bomb_planted, 2=bomb_rem, 5=alive_diff, 8=hp_diff, 9=ct_equip, 10=t_equip, 13=ct_defusers
    alive_diff = features[:, 5]
    hp_diff = features[:, 8]
    equip_diff = features[:, 9] - features[:, 10]
    planted = features[:, 1]
    bomb_rem = features[:, 2]
    defusers = features[:, 13]

    z = (
        0.10
        + 3.2 * alive_diff
        + 1.5 * hp_diff
        + 1.1 * equip_diff
        - 0.85 * planted
        + 0.35 * defusers * planted
        + 0.25 * (1.0 - bomb_rem) * planted
    )
    return 1.0 / (1.0 + np.exp(-np.clip(z, -10.0, 10.0)))


def _clamp_score(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return float(max(lo, min(hi, val)))


class HybridRatingEngine:
    """Evaluates per-round NN Win-Probability-Added (WPA) and computes hybrid 0-100 & HLTV-scale ratings."""

    def __init__(self, checkpoint_path: str | Path | None = DEFAULT_MODEL_PATH, device: str = "cpu") -> None:
        self.model: CS2WinProbNet | None = None
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.model_loaded = False
        resolved_ckpt = resolve_model_path(checkpoint_path)

        if resolved_ckpt is not None and resolved_ckpt.exists():
            ckpt = torch.load(resolved_ckpt, map_location=self.device, weights_only=False)
            ckpt_dim = int(ckpt.get("input_dim", len(STATE_FEATURE_NAMES)))
            if ckpt_dim == len(STATE_FEATURE_NAMES):
                self.model = CS2WinProbNet(
                    input_dim=ckpt_dim,
                    hidden_dim=int(ckpt.get("hidden_dim", 96)),
                    num_layers=int(ckpt.get("num_layers", 2)),
                ).to(self.device)
                self.model.load_state_dict(ckpt["model_state_dict"])
                self.model.eval()
                self.model_loaded = True

    def predict_round_probs(self, seq: RoundSequenceSample) -> np.ndarray:
        """Predict P(CT wins | state_{<=t}) with exact terminal elimination clamping."""
        if self.model is not None and self.model_loaded:
            x = torch.from_numpy(seq.features).to(self.device)
            probs = self.model.predict_sequence(x).cpu().numpy()
        else:
            probs = _logistic_prior_ct_probs(seq.features)

        # Enforce exact CS2 terminal elimination rules (ct_alive=features[:,3]*5, t_alive=features[:,4]*5, bomb=features[:,1])
        ct_dead = seq.features[:, 3] <= 0.01
        t_dead_no_bomb = (seq.features[:, 4] <= 0.01) & (seq.features[:, 1] < 0.5)
        probs = np.where(ct_dead, 0.0, probs)
        probs = np.where(t_dead_no_bomb, 1.0, probs)
        return np.clip(probs, 0.0, 1.0)

    def compute_round_wpa(
        self,
        match: MatchData,
        rounds: list[RoundInfo],
        round_combat_df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, dict[int, list[dict[str, float]]], list[dict[str, Any]]]:
        """Attribute Round Win-Probability-Added (WPA) and per-duel swings to each player per round.

        Returns:
            (player_round_wpa_df, win_prob_curves_by_round, duel_events_list)
        """
        sequences = extract_round_sequences(match, rounds=rounds)
        if not sequences or match.player_states.empty:
            return pd.DataFrame(), {}, []

        ps = assign_round_numbers(match.player_states, rounds)
        kills = assign_round_numbers(match.kills, rounds) if not match.kills.empty else pd.DataFrame()
        round_lookup = {r.round_num: r for r in rounds}
        traded_lookup: dict[tuple[int, str], bool] = {}
        opening_lookup: dict[tuple[int, str], tuple[bool, bool]] = {}
        if not round_combat_df.empty:
            for _, r in round_combat_df.iterrows():
                key = (int(r["round_num"]), str(r["steamid"]))
                traded_lookup[key] = bool(r.get("traded_death", False))
                opening_lookup[key] = (bool(r.get("opening_kill", False)), bool(r.get("opening_death", False)))

        wpa_rows: list[dict[str, Any]] = []
        curves: dict[int, list[dict[str, float]]] = {}
        duel_events: list[dict[str, Any]] = []

        for seq in sequences:
            r_info = round_lookup.get(seq.round_num)
            if r_info is None:
                continue

            ct_probs = self.predict_round_probs(seq)
            curves[seq.round_num] = [
                {
                    "tick": int(t),
                    "sec": round(max(0.0, (int(t) - r_info.freeze_end_tick) / float(match.tick_rate)), 2),
                    "ct_win_prob": round(float(p) * 100.0, 2),
                }
                for t, p in zip(seq.ticks, ct_probs)
            ]

            r_ps = ps[ps["round_num"] == seq.round_num]
            player_sides: dict[str, tuple[str, str]] = {}
            for sid, grp in r_ps.groupby("steamid"):
                side = extract_side_from_group(grp)
                if side != "UNKNOWN":
                    name = str(grp["name"].iloc[0]) if "name" in grp.columns else str(sid)
                    player_sides[str(sid)] = (side, name)

            player_wpa = {sid: 0.0 for sid in player_sides}
            kill_swing = {sid: 0.0 for sid in player_sides}
            death_swing = {sid: 0.0 for sid in player_sides}
            obj_swing = {sid: 0.0 for sid in player_sides}
            underdog_won = {sid: 0 for sid in player_sides}
            adv_lost = {sid: 0 for sid in player_sides}

            p_start_ct = float(ct_probs[0])
            outcome_ct = 1.0 if r_info.winner == "CT" else 0.0

            def _prob_at(target_tick: int) -> float:
                idx = int(np.searchsorted(seq.ticks, target_tick))
                idx = min(max(idx, 0), len(ct_probs) - 1)
                return float(ct_probs[idx])

            # Attribute kill/duel swings
            r_kills = kills[kills["round_num"] == seq.round_num].sort_values("tick") if not kills.empty else pd.DataFrame()
            if not r_kills.empty and {"attacker_steamid", "user_steamid", "tick"}.issubset(r_kills.columns):
                for k_idx, (_, kr) in enumerate(r_kills.iterrows()):
                    kt = int(kr["tick"])
                    att = str(kr["attacker_steamid"]) if pd.notna(kr["attacker_steamid"]) else ""
                    vic = str(kr["user_steamid"]) if pd.notna(kr["user_steamid"]) else ""
                    ass = str(kr["assister_steamid"]) if "assister_steamid" in r_kills.columns and pd.notna(kr["assister_steamid"]) else ""
                    weapon = normalize_weapon_name(kr.get("weapon"))
                    is_hs = bool(kr.get("headshot", False)) if pd.notna(kr.get("headshot")) else False

                    p_before_ct = _prob_at(kt - 4)
                    p_after_ct = _prob_at(kt + 4)
                    delta_ct = p_after_ct - p_before_ct
                    sec = round(max(0.0, (kt - r_info.freeze_end_tick) / float(match.tick_rate)), 1)

                    if att in player_wpa:
                        att_side, att_name = player_sides[att]
                        att_before = p_before_ct if att_side == "CT" else (1.0 - p_before_ct)
                        att_after = p_after_ct if att_side == "CT" else (1.0 - p_after_ct)
                        att_swing = max(0.0, delta_ct if att_side == "CT" else -delta_ct)

                        if ass in player_wpa and player_sides[ass][0] == att_side and ass != att:
                            k_credit = 0.65 * att_swing
                            a_credit = 0.20 * att_swing
                            player_wpa[att] += k_credit
                            kill_swing[att] += k_credit
                            player_wpa[ass] += a_credit
                            kill_swing[ass] += a_credit
                        else:
                            k_credit = 0.80 * att_swing
                            player_wpa[att] += k_credit
                            kill_swing[att] += k_credit

                        if att_before < 0.40 and att_swing > 0.05:
                            underdog_won[att] += 1

                        tag = "Opening Duel" if k_idx == 0 else ("Underdog Duel" if att_before < 0.40 else "Duel Win")
                        duel_events.append(
                            {
                                "match_id": match.match_id,
                                "map_name": match.map_name,
                                "round_num": seq.round_num,
                                "sec": sec,
                                "steamid": att,
                                "name": att_name,
                                "opponent": player_sides[vic][1] if vic in player_sides else vic,
                                "side": att_side,
                                "outcome": "WIN",
                                "weapon": weapon,
                                "headshot": is_hs,
                                "before_prob_pct": round(att_before * 100.0, 1),
                                "after_prob_pct": round(att_after * 100.0, 1),
                                "duel_swing_pct": round(k_credit * 100.0, 2),
                                "context_tag": tag,
                            }
                        )

                    if vic in player_wpa:
                        vic_side, vic_name = player_sides[vic]
                        vic_before = p_before_ct if vic_side == "CT" else (1.0 - p_before_ct)
                        vic_after = p_after_ct if vic_side == "CT" else (1.0 - p_after_ct)
                        vic_swing = min(0.0, delta_ct if vic_side == "CT" else -delta_ct)
                        is_traded = traded_lookup.get((seq.round_num, vic), False)
                        mitigation = 0.60 if is_traded else 0.90
                        d_credit = mitigation * vic_swing
                        player_wpa[vic] += d_credit
                        death_swing[vic] += d_credit

                        if vic_before > 0.60 and vic_swing < -0.05:
                            adv_lost[vic] += 1

                        d_tag = "Traded Death" if is_traded else ("Thrown Advantage" if vic_before > 0.60 else ("Opening Death" if k_idx == 0 else "Untraded Death"))
                        duel_events.append(
                            {
                                "match_id": match.match_id,
                                "map_name": match.map_name,
                                "round_num": seq.round_num,
                                "sec": sec,
                                "steamid": vic,
                                "name": vic_name,
                                "opponent": player_sides[att][1] if att in player_sides else att,
                                "side": vic_side,
                                "outcome": "LOSS",
                                "weapon": weapon,
                                "headshot": is_hs,
                                "before_prob_pct": round(vic_before * 100.0, 1),
                                "after_prob_pct": round(vic_after * 100.0, 1),
                                "duel_swing_pct": round(d_credit * 100.0, 2),
                                "context_tag": d_tag,
                            }
                        )

            # Attribute bomb plant swing to planter
            if r_info.bomb_planted and r_info.plant_tick is not None and not match.bomb_events.empty:
                b_sub = match.bomb_events[
                    (match.bomb_events["tick"] >= r_info.start_tick) & (match.bomb_events["tick"] <= r_info.end_tick)
                ]
                if not b_sub.empty and "user_steamid" in b_sub.columns:
                    planter = str(b_sub["user_steamid"].iloc[0])
                    if planter in player_wpa and player_sides[planter][0] == "T":
                        delta_plant_t = -(_prob_at(r_info.plant_tick + 4) - _prob_at(r_info.plant_tick - 4))
                        p_credit = max(0.0, delta_plant_t * 0.6)
                        player_wpa[planter] += p_credit
                        obj_swing[planter] += p_credit

            # Distribute small team round-outcome residual relative to pre-round expectation
            ct_players = [s for s, (sd, _) in player_sides.items() if sd == "CT"]
            t_players = [s for s, (sd, _) in player_sides.items() if sd == "T"]
            ct_team_swing = outcome_ct - p_start_ct
            t_team_swing = -ct_team_swing
            for s in ct_players:
                player_wpa[s] += 0.15 * ct_team_swing / max(len(ct_players), 1)
            for s in t_players:
                player_wpa[s] += 0.15 * t_team_swing / max(len(t_players), 1)

            for sid, (side, name) in player_sides.items():
                wpa_pct = player_wpa[sid] * 100.0
                k_sw = kill_swing[sid] * 100.0
                d_sw = death_swing[sid] * 100.0
                duel_sw = k_sw + d_sw
                o_sw = obj_swing[sid] * 100.0
                wpa_rows.append(
                    {
                        "match_id": match.match_id,
                        "round_num": seq.round_num,
                        "steamid": sid,
                        "name": name,
                        "side": side,
                        "start_win_prob_pct": round((p_start_ct if side == "CT" else 1.0 - p_start_ct) * 100.0, 2),
                        "wpa_delta_pct": round(wpa_pct, 2),
                        "duel_swing_pct": round(duel_sw, 2),
                        "kill_swing_pct": round(k_sw, 2),
                        "death_swing_pct": round(d_sw, 2),
                        "objective_swing_pct": round(o_sw, 2),
                        "underdog_duels_won": underdog_won[sid],
                        "advantage_deaths": adv_lost[sid],
                    }
                )

        return pd.DataFrame(wpa_rows), curves, duel_events

    @staticmethod
    def score_player_pillars(
        combat_row: dict[str, Any],
        mech_row: dict[str, Any],
        util_row: dict[str, Any],
        econ_row: dict[str, Any],
        avg_wpa_pct: float,
    ) -> dict[str, Any]:
        """Compute 5 interpretable pillar scores (0-100), overall 0-100 rating, and HLTV-scale hybrid rating."""
        # 1. Impact & NN WPA (0-100)
        wpa_score = _clamp_score(50.0 + avg_wpa_pct * 3.2)
        open_win = float(combat_row.get("opening_duel_win_pct", 50.0))
        multi_rate = float(combat_row.get("multi_kill_rounds", 0)) / max(float(combat_row.get("rounds_played", 1)), 1.0)
        impact_pillar = _clamp_score(0.55 * wpa_score + 0.25 * open_win + 0.20 * min(100.0, multi_rate * 350.0))

        # 2. Mechanics (0-100)
        cs_pct = float(mech_row.get("counter_strafe_pct", 65.0))
        hs_pct = float(mech_row.get("headshot_pct", 40.0))
        hit_pct = float(mech_row.get("hit_rate_pct", 22.0))
        ttk_ms = float(mech_row.get("median_ttk_ms", 280.0))
        ttk_score = _clamp_score(100.0 - max(0.0, ttk_ms - 120.0) * 0.16)
        mech_pillar = _clamp_score(0.35 * cs_pct + 0.25 * min(100.0, hs_pct * 1.4) + 0.20 * min(100.0, hit_pct * 2.5) + 0.20 * ttk_score)

        # 3. Combat & Trading (0-100)
        kast = float(combat_row.get("kast_pct", 65.0))
        adr = float(combat_row.get("adr", 70.0))
        untraded = float(combat_row.get("untraded_death_pct", 55.0))
        combat_pillar = _clamp_score(0.40 * kast + 0.35 * min(100.0, adr * 0.85) + 0.25 * _clamp_score(100.0 - untraded * 0.8))

        # 4. Utility (0-100)
        util_dpr = float(util_row.get("utility_dmg_per_round", 4.0))
        flash_assists = float(util_row.get("flash_assists", 0.0)) / max(float(util_row.get("rounds_played", 1)), 1.0)
        wasted_pct = float(util_row.get("wasted_util_pct", 25.0))
        util_pillar = _clamp_score(
            0.40 * min(100.0, util_dpr * 7.5)
            + 0.35 * min(100.0, flash_assists * 450.0 + 30.0)
            + 0.25 * _clamp_score(100.0 - wasted_pct * 1.2)
        )

        # 5. Economy & Resources (0-100)
        dmg_1k = float(econ_row.get("dmg_per_1k_equip", 18.0))
        eco_errs = float(econ_row.get("eco_discipline_errors", 0))
        survival_save_rate = float(econ_row.get("survival_rate_pct", 30.0))
        econ_pillar = _clamp_score(
            0.55 * min(100.0, dmg_1k * 2.6)
            + 0.25 * min(100.0, survival_save_rate * 1.8)
            + 0.20 * _clamp_score(100.0 - eco_errs * 25.0)
        )

        overall_100 = round(
            0.30 * impact_pillar
            + 0.22 * mech_pillar
            + 0.20 * combat_pillar
            + 0.14 * util_pillar
            + 0.14 * econ_pillar,
            1,
        )

        stat_rating = float(combat_row.get("stat_rating", 1.0))
        nn_boost = avg_wpa_pct * 0.015
        hltv_hybrid = round(max(0.25, min(2.20, 0.72 * stat_rating + 0.28 * (overall_100 / 52.0) + nn_boost)), 2)

        return {
            "overall_rating_100": overall_100,
            "hltv_hybrid_rating": hltv_hybrid,
            "pillars": {
                "impact_wpa": round(impact_pillar, 1),
                "mechanics": round(mech_pillar, 1),
                "combat_trading": round(combat_pillar, 1),
                "utility": round(util_pillar, 1),
                "economy_resources": round(econ_pillar, 1),
            },
        }
