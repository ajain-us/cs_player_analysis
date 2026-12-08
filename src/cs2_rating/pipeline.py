"""End-to-end match analysis pipeline unifying ingestion, analytics, roles, resources, NN WPA, and coaching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from .analytics.coaching import build_coaching_report
from .analytics.combat import compute_combat_metrics
from .analytics.mechanics import compute_mechanics_metrics
from .analytics.resources import compute_round_resources
from .analytics.roles import classify_player_roles
from .analytics.rounds import extract_rounds
from .analytics.utility import compute_utility_metrics
from .ingest.schema import MatchData, RoundInfo
from .nn.rating import HybridRatingEngine


@dataclass
class MatchAnalysisResult:
    """Complete structured output of analyzing a single CS2 match."""

    match_id: str
    map_name: str
    source: str
    rounds: list[RoundInfo]
    player_summaries: list[dict[str, Any]]
    round_details: pd.DataFrame
    team_economy: pd.DataFrame
    role_summary: pd.DataFrame
    heatmaps: dict[str, dict]
    win_prob_curves: dict[int, list[dict[str, float]]]
    nn_model_active: bool


def analyze_match(match: MatchData, engine: HybridRatingEngine | None = None) -> MatchAnalysisResult:
    """Run all analytics, resource, role, mechanics, utility, and NN WPA modules on a MatchData object."""
    if engine is None:
        engine = HybridRatingEngine()

    rounds = extract_rounds(match)
    resources_df, team_econ_df = compute_round_resources(match, rounds)
    round_roles_df, role_summary_df, heatmaps = classify_player_roles(match, rounds)
    mechanics_df = compute_mechanics_metrics(match, rounds)
    round_combat_df, combat_summary_df = compute_combat_metrics(match, rounds)
    utility_df = compute_utility_metrics(match, rounds, resources_df=resources_df)
    round_wpa_df, win_prob_curves, duel_events = engine.compute_round_wpa(match, rounds, round_combat_df)

    # Merge per-round player table: resources + combat + roles + wpa
    round_details = resources_df.copy() if not resources_df.empty else pd.DataFrame()
    if not round_details.empty:
        if not round_combat_df.empty:
            combat_cols = [
                c
                for c in (
                    "round_num",
                    "steamid",
                    "deaths",
                    "assists",
                    "kast",
                    "opening_kill",
                    "opening_death",
                    "trade_kill",
                    "traded_death",
                    "untraded_death",
                    "clutch_attempt_vs",
                    "clutch_won",
                )
                if c in round_combat_df.columns
            ]
            round_details = round_details.merge(round_combat_df[combat_cols], on=["round_num", "steamid"], how="left")

        if not round_roles_df.empty:
            role_cols = [
                c
                for c in (
                    "round_num",
                    "steamid",
                    "role",
                    "early_zone",
                    "avg_nearest_teammate_dist",
                    "total_distance",
                )
                if c in round_roles_df.columns
            ]
            round_details = round_details.merge(round_roles_df[role_cols], on=["round_num", "steamid"], how="left")

        if not round_wpa_df.empty:
            wpa_cols = [
                c
                for c in (
                    "round_num",
                    "steamid",
                    "start_win_prob_pct",
                    "wpa_delta_pct",
                    "duel_swing_pct",
                    "kill_swing_pct",
                    "death_swing_pct",
                    "objective_swing_pct",
                    "underdog_duels_won",
                    "advantage_deaths",
                )
                if c in round_wpa_df.columns
            ]
            round_details = round_details.merge(round_wpa_df[wpa_cols], on=["round_num", "steamid"], how="left")

    # Assemble per-player comprehensive match summary + hybrid rating + coaching
    player_summaries: list[dict[str, Any]] = []
    if not combat_summary_df.empty:
        for _, crow in combat_summary_df.iterrows():
            sid = str(crow["steamid"])
            c_dict = crow.to_dict()

            m_sub = mechanics_df[mechanics_df["steamid"] == sid] if not mechanics_df.empty else pd.DataFrame()
            m_dict = m_sub.iloc[0].to_dict() if not m_sub.empty else {}

            u_sub = utility_df[utility_df["steamid"] == sid] if not utility_df.empty else pd.DataFrame()
            u_dict = u_sub.iloc[0].to_dict() if not u_sub.empty else {}

            r_res = resources_df[resources_df["steamid"] == sid] if not resources_df.empty else pd.DataFrame()
            econ_dict = {
                "avg_equip_value": round(float(r_res["equip_value"].mean()), 1) if not r_res.empty else 0.0,
                "avg_cash_spent": round(float(r_res["cash_spent"].mean()), 1) if not r_res.empty else 0.0,
                "avg_saved_value": round(float(r_res["saved_value"].mean()), 1) if not r_res.empty else 0.0,
                "dmg_per_1k_equip": round(float(r_res["dmg_per_1k_equip"].mean()), 2) if not r_res.empty else 0.0,
                "kills_per_1k_equip": round(float(r_res["kills_per_1k_equip"].mean()), 3) if not r_res.empty else 0.0,
                "survival_rate_pct": round(float(r_res["survived"].mean() * 100.0), 1) if not r_res.empty else 0.0,
                "eco_discipline_errors": int(r_res["eco_discipline_error"].sum()) if not r_res.empty else 0,
            }

            # CT & T roles
            p_roles = role_summary_df[role_summary_df["steamid"] == sid] if not role_summary_df.empty else pd.DataFrame()
            ct_role_row = p_roles[p_roles["side"] == "CT"] if not p_roles.empty else pd.DataFrame()
            t_role_row = p_roles[p_roles["side"] == "T"] if not p_roles.empty else pd.DataFrame()
            roles_dict = {
                "primary_ct_role": str(ct_role_row["primary_role"].iloc[0]) if not ct_role_row.empty else "UNKNOWN",
                "ct_role_consistency_pct": float(ct_role_row["role_consistency_pct"].iloc[0]) if not ct_role_row.empty else 0.0,
                "ct_primary_zone": str(ct_role_row["primary_zone"].iloc[0]) if not ct_role_row.empty else "UNKNOWN",
                "ct_distribution": ct_role_row["role_distribution"].iloc[0] if not ct_role_row.empty else {},
                "primary_t_role": str(t_role_row["primary_role"].iloc[0]) if not t_role_row.empty else "UNKNOWN",
                "t_role_consistency_pct": float(t_role_row["role_consistency_pct"].iloc[0]) if not t_role_row.empty else 0.0,
                "t_primary_zone": str(t_role_row["primary_zone"].iloc[0]) if not t_role_row.empty else "UNKNOWN",
                "t_distribution": t_role_row["role_distribution"].iloc[0] if not t_role_row.empty else {},
            }

            p_wpa = round_wpa_df[round_wpa_df["steamid"] == sid] if not round_wpa_df.empty else pd.DataFrame()
            avg_wpa = float(p_wpa["wpa_delta_pct"].mean()) if not p_wpa.empty else 0.0
            total_wpa = float(p_wpa["wpa_delta_pct"].sum()) if not p_wpa.empty else 0.0
            avg_duel_sw = float(p_wpa["duel_swing_pct"].mean()) if (not p_wpa.empty and "duel_swing_pct" in p_wpa.columns) else 0.0
            total_duel_sw = float(p_wpa["duel_swing_pct"].sum()) if (not p_wpa.empty and "duel_swing_pct" in p_wpa.columns) else 0.0
            kill_sw = float(p_wpa["kill_swing_pct"].sum()) if (not p_wpa.empty and "kill_swing_pct" in p_wpa.columns) else 0.0
            death_sw = float(p_wpa["death_swing_pct"].sum()) if (not p_wpa.empty and "death_swing_pct" in p_wpa.columns) else 0.0
            obj_sw = float(p_wpa["objective_swing_pct"].sum()) if (not p_wpa.empty and "objective_swing_pct" in p_wpa.columns) else 0.0
            underdog_wins = int(p_wpa["underdog_duels_won"].sum()) if (not p_wpa.empty and "underdog_duels_won" in p_wpa.columns) else 0
            adv_deaths = int(p_wpa["advantage_deaths"].sum()) if (not p_wpa.empty and "advantage_deaths" in p_wpa.columns) else 0

            p_duels = [d for d in duel_events if d.get("steamid") == sid]
            swings_dict = {
                "total_round_swing_pct": round(total_wpa, 1),
                "avg_round_swing_pct": round(avg_wpa, 2),
                "total_duel_swing_pct": round(total_duel_sw, 1),
                "avg_duel_swing_pct": round(avg_duel_sw, 2),
                "kill_swing_pct": round(kill_sw, 1),
                "death_swing_pct": round(death_sw, 1),
                "objective_swing_pct": round(obj_sw, 1),
                "underdog_duels_won": underdog_wins,
                "advantage_deaths": adv_deaths,
                "duel_events": p_duels,
            }

            scores = engine.score_player_pillars(c_dict, m_dict, u_dict, econ_dict, avg_wpa_pct=avg_wpa)

            p_round_recs = (
                round_details[round_details["steamid"] == sid].fillna(0).to_dict("records")
                if not round_details.empty
                else []
            )

            summary_obj = {
                "match_id": match.match_id,
                "map_name": match.map_name,
                "steamid": sid,
                "name": str(c_dict.get("name", sid)),
                "rounds_played": int(c_dict.get("rounds_played", 0)),
                "overall_rating_100": scores["overall_rating_100"],
                "hltv_hybrid_rating": scores["hltv_hybrid_rating"],
                "avg_wpa_pct": round(avg_wpa, 2),
                "total_wpa_pct": round(total_wpa, 1),
                "pillars": scores["pillars"],
                "combat": c_dict,
                "mechanics": m_dict,
                "utility": u_dict,
                "economy": econ_dict,
                "roles": roles_dict,
                "swings": swings_dict,
            }
            summary_obj["coaching"] = build_coaching_report(summary_obj, round_details=p_round_recs)
            player_summaries.append(summary_obj)

    player_summaries.sort(key=lambda p: p["overall_rating_100"], reverse=True)

    return MatchAnalysisResult(
        match_id=match.match_id,
        map_name=match.map_name,
        source=match.source,
        rounds=rounds,
        player_summaries=player_summaries,
        round_details=round_details,
        team_economy=team_econ_df,
        role_summary=role_summary_df,
        heatmaps=heatmaps,
        win_prob_curves=win_prob_curves,
        nn_model_active=engine.model_loaded,
    )
