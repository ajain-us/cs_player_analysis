"""DuckDB + Parquet analytical storage for multi-demo player career ratings and coaching."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from ..analytics.coaching import build_coaching_report
from ..config import DB_PATH
from ..nn.rating import HybridRatingEngine
from ..pipeline import MatchAnalysisResult


class RatingStore:
    """Stores analyzed match results in DuckDB and exposes multi-demo player career queries."""

    def __init__(self, db_path: str | Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(str(self.db_path))

    def _init_schema(self) -> None:
        with self._connect() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS matches (
                    match_id VARCHAR PRIMARY KEY,
                    map_name VARCHAR,
                    source VARCHAR,
                    num_rounds INTEGER,
                    ct_score INTEGER,
                    t_score INTEGER,
                    nn_model_active BOOLEAN,
                    rounds_json VARCHAR,
                    team_econ_json VARCHAR,
                    win_prob_curves_json VARCHAR,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS player_matches (
                    match_id VARCHAR,
                    steamid VARCHAR,
                    name VARCHAR,
                    map_name VARCHAR,
                    rounds_played INTEGER,
                    overall_rating_100 DOUBLE,
                    hltv_hybrid_rating DOUBLE,
                    avg_wpa_pct DOUBLE,
                    total_wpa_pct DOUBLE,
                    primary_ct_role VARCHAR,
                    primary_t_role VARCHAR,
                    summary_json VARCHAR,
                    PRIMARY KEY (match_id, steamid)
                );
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS player_rounds (
                    match_id VARCHAR,
                    round_num INTEGER,
                    steamid VARCHAR,
                    name VARCHAR,
                    side VARCHAR,
                    won_round BOOLEAN,
                    buy_tier VARCHAR,
                    equip_value DOUBLE,
                    cash_spent DOUBLE,
                    saved_value DOUBLE,
                    survived BOOLEAN,
                    primary_weapon VARCHAR,
                    damage_dealt DOUBLE,
                    kills INTEGER,
                    deaths INTEGER,
                    assists INTEGER,
                    kast BOOLEAN,
                    opening_kill BOOLEAN,
                    opening_death BOOLEAN,
                    trade_kill BOOLEAN,
                    traded_death BOOLEAN,
                    untraded_death BOOLEAN,
                    role VARCHAR,
                    early_zone VARCHAR,
                    start_win_prob_pct DOUBLE,
                    wpa_delta_pct DOUBLE,
                    duel_swing_pct DOUBLE,
                    kill_swing_pct DOUBLE,
                    death_swing_pct DOUBLE,
                    wasted_util_flag BOOLEAN,
                    eco_discipline_error BOOLEAN,
                    PRIMARY KEY (match_id, round_num, steamid)
                );
                """
            )
            for col_def in (
                "duel_swing_pct DOUBLE",
                "kill_swing_pct DOUBLE",
                "death_swing_pct DOUBLE",
            ):
                con.execute(f"ALTER TABLE player_rounds ADD COLUMN IF NOT EXISTS {col_def};")
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS player_heatmaps (
                    match_id VARCHAR,
                    steamid VARCHAR,
                    side VARCHAR,
                    map_name VARCHAR,
                    heatmap_json VARCHAR,
                    PRIMARY KEY (match_id, steamid, side)
                );
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS faceit_match_stats (
                    steamid VARCHAR,
                    match_id VARCHAR,
                    player_id VARCHAR,
                    nickname VARCHAR,
                    finished_at BIGINT,
                    date VARCHAR,
                    map_name VARCHAR,
                    score VARCHAR,
                    rounds INTEGER,
                    won BOOLEAN,
                    kills INTEGER,
                    deaths INTEGER,
                    assists INTEGER,
                    headshots INTEGER,
                    headshots_pct DOUBLE,
                    damage DOUBLE,
                    adr DOUBLE,
                    kd_ratio DOUBLE,
                    mvps INTEGER,
                    k2 INTEGER,
                    k3 INTEGER,
                    k4 INTEGER,
                    k5 INTEGER,
                    first_kills INTEGER,
                    entry_count INTEGER,
                    entry_wins INTEGER,
                    utility_damage DOUBLE,
                    enemies_flashed INTEGER,
                    flashes_thrown INTEGER,
                    flash_successes INTEGER,
                    c1v1_att INTEGER,
                    c1v1_win INTEGER,
                    c1v2_att INTEGER,
                    c1v2_win INTEGER,
                    clutch_kills INTEGER,
                    sniper_kills INTEGER,
                    pistol_kills INTEGER,
                    faceit_elo INTEGER,
                    skill_level INTEGER,
                    PRIMARY KEY (steamid, match_id)
                );
                """
            )

    def save_analysis(self, res: MatchAnalysisResult) -> None:
        """Upsert a complete MatchAnalysisResult into DuckDB."""
        ct_score = sum(1 for r in res.rounds if r.winner == "CT")
        t_score = sum(1 for r in res.rounds if r.winner == "T")
        rounds_payload = [
            {
                "round_num": r.round_num,
                "start_tick": r.start_tick,
                "freeze_end_tick": r.freeze_end_tick,
                "end_tick": r.end_tick,
                "winner": r.winner,
                "reason": r.reason,
                "bomb_planted": r.bomb_planted,
                "bomb_site": r.bomb_site,
            }
            for r in res.rounds
        ]
        team_econ_payload = res.team_economy.to_dict("records") if not res.team_economy.empty else []
        curves_payload = {str(k): v for k, v in res.win_prob_curves.items()}

        with self._connect() as con:
            con.execute("DELETE FROM player_matches WHERE match_id = ?", [res.match_id])
            con.execute("DELETE FROM player_rounds WHERE match_id = ?", [res.match_id])
            con.execute("DELETE FROM player_heatmaps WHERE match_id = ?", [res.match_id])
            con.execute("DELETE FROM matches WHERE match_id = ?", [res.match_id])

            con.execute(
                """
                INSERT INTO matches (match_id, map_name, source, num_rounds, ct_score, t_score, nn_model_active, rounds_json, team_econ_json, win_prob_curves_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    res.match_id,
                    res.map_name,
                    res.source,
                    len(res.rounds),
                    ct_score,
                    t_score,
                    bool(res.nn_model_active),
                    json.dumps(rounds_payload),
                    json.dumps(team_econ_payload),
                    json.dumps(curves_payload),
                ],
            )

            for p in res.player_summaries:
                con.execute(
                    """
                    INSERT INTO player_matches (
                        match_id, steamid, name, map_name, rounds_played,
                        overall_rating_100, hltv_hybrid_rating, avg_wpa_pct, total_wpa_pct,
                        primary_ct_role, primary_t_role, summary_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        res.match_id,
                        p["steamid"],
                        p["name"],
                        res.map_name,
                        p["rounds_played"],
                        p["overall_rating_100"],
                        p["hltv_hybrid_rating"],
                        p["avg_wpa_pct"],
                        p["total_wpa_pct"],
                        p["roles"].get("primary_ct_role", "UNKNOWN"),
                        p["roles"].get("primary_t_role", "UNKNOWN"),
                        json.dumps(p),
                    ],
                )

            if not res.round_details.empty:
                rd = res.round_details.copy()
                expected_cols = [
                    ("match_id", res.match_id),
                    ("round_num", 0),
                    ("steamid", ""),
                    ("name", ""),
                    ("side", "CT"),
                    ("won_round", False),
                    ("buy_tier", "FULL_BUY"),
                    ("equip_value", 0.0),
                    ("cash_spent", 0.0),
                    ("saved_value", 0.0),
                    ("survived", False),
                    ("primary_weapon", "unknown"),
                    ("damage_dealt", 0.0),
                    ("kills", 0),
                    ("deaths", 0),
                    ("assists", 0),
                    ("kast", False),
                    ("opening_kill", False),
                    ("opening_death", False),
                    ("trade_kill", False),
                    ("traded_death", False),
                    ("untraded_death", False),
                    ("role", "UNKNOWN"),
                    ("early_zone", "MID"),
                    ("start_win_prob_pct", 50.0),
                    ("wpa_delta_pct", 0.0),
                    ("duel_swing_pct", 0.0),
                    ("kill_swing_pct", 0.0),
                    ("death_swing_pct", 0.0),
                    ("wasted_util_flag", False),
                    ("eco_discipline_error", False),
                ]
                for col, default in expected_cols:
                    if col not in rd.columns:
                        rd[col] = default
                    else:
                        rd[col] = rd[col].fillna(default)
                if "deaths" not in res.round_details.columns:
                    rd["deaths"] = (~rd["survived"].astype(bool)).astype(int)

                ordered_df = rd[[c for c, _ in expected_cols]]
                col_names = ", ".join(c for c, _ in expected_cols)
                con.register("_rd_tmp", ordered_df)
                con.execute(f"INSERT INTO player_rounds ({col_names}) SELECT {col_names} FROM _rd_tmp")
                con.unregister("_rd_tmp")

            for _, h in res.heatmaps.items():
                con.execute(
                    """
                    INSERT INTO player_heatmaps (match_id, steamid, side, map_name, heatmap_json)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    [res.match_id, h["steamid"], h["side"], h["map_name"], json.dumps(h)],
                )

    def save_faceit_stats(self, steamid: str, records: list[dict[str, Any]]) -> int:
        """Upsert FACEIT Data API v4 match stats rows into DuckDB."""
        if not records or not steamid:
            return 0
        df = pd.DataFrame(records)
        cols = [
            "steamid", "match_id", "player_id", "nickname", "finished_at", "date", "map_name", "score",
            "rounds", "won", "kills", "deaths", "assists", "headshots", "headshots_pct", "damage", "adr",
            "kd_ratio", "mvps", "k2", "k3", "k4", "k5", "first_kills", "entry_count", "entry_wins",
            "utility_damage", "enemies_flashed", "flashes_thrown", "flash_successes", "c1v1_att",
            "c1v1_win", "c1v2_att", "c1v2_win", "clutch_kills", "sniper_kills", "pistol_kills",
            "faceit_elo", "skill_level",
        ]
        df["steamid"] = str(steamid)
        ordered = df[cols]
        col_list = ", ".join(cols)
        with self._connect() as con:
            con.execute("DELETE FROM faceit_match_stats WHERE steamid = ?", [str(steamid)])
            con.register("_fs_tmp", ordered)
            con.execute(f"INSERT INTO faceit_match_stats ({col_list}) SELECT {col_list} FROM _fs_tmp")
            con.unregister("_fs_tmp")
        return len(ordered)

    def _build_faceit_season(
        self,
        fs_df: pd.DataFrame,
        parsed_match_ids: set[str],
        active_map: str | None = None,
    ) -> dict[str, Any] | None:
        if fs_df.empty:
            return None

        def _agg_df(df: pd.DataFrame) -> dict[str, Any]:
            n_m = len(df)
            n_r = max(1, int(df["rounds"].sum()))
            wins = int(df["won"].sum())
            kills = int(df["kills"].sum())
            deaths = int(df["deaths"].sum())
            assists = int(df["assists"].sum())
            hs = int(df["headshots"].sum())
            dmg = float(df["damage"].sum())
            util_dmg = float(df["utility_damage"].sum())
            flashed = int(df["enemies_flashed"].sum())
            ent_att = int(df["entry_count"].sum())
            ent_win = int(df["entry_wins"].sum())
            c1_att = int(df["c1v1_att"].sum())
            c1_win = int(df["c1v1_win"].sum())
            c2_att = int(df["c1v2_att"].sum())
            c2_win = int(df["c1v2_win"].sum())
            return {
                "matches": n_m,
                "wins": wins,
                "losses": n_m - wins,
                "win_rate_pct": round(wins / max(n_m, 1) * 100.0, 1),
                "rounds": n_r,
                "kills": kills,
                "deaths": deaths,
                "assists": assists,
                "kd_ratio": round(kills / max(deaths, 1), 2),
                "kr_ratio": round(kills / n_r, 2),
                "adr": round(dmg / n_r, 1),
                "hs_pct": round(hs / max(kills, 1) * 100.0, 1),
                "mvps": int(df["mvps"].sum()),
                "first_kills": int(df["first_kills"].sum()),
                "entry_count": ent_att,
                "entry_wins": ent_win,
                "entry_win_pct": round(ent_win / max(ent_att, 1) * 100.0, 1),
                "utility_adr": round(util_dmg / n_r, 1),
                "enemies_flashed_per_rd": round(flashed / n_r, 2),
                "c1v1_att": c1_att,
                "c1v1_win": c1_win,
                "c1v2_att": c2_att,
                "c1v2_win": c2_win,
                "k2": int(df["k2"].sum()),
                "k3": int(df["k3"].sum()),
                "k4": int(df["k4"].sum()),
                "k5": int(df["k5"].sum()),
                "sniper_kills": int(df["sniper_kills"].sum()),
                "pistol_kills": int(df["pistol_kills"].sum()),
                "faceit_elo": int(df["faceit_elo"].iloc[0]) if "faceit_elo" in df.columns else 0,
                "skill_level": int(df["skill_level"].iloc[0]) if "skill_level" in df.columns else 0,
            }

        per_map = []
        for mname, mgrp in fs_df.groupby("map_name"):
            agg = _agg_df(mgrp)
            agg["map_name"] = str(mname)
            per_map.append(agg)
        per_map.sort(key=lambda r: (r["matches"], r["win_rate_pct"]), reverse=True)

        scoped_df = fs_df[fs_df["map_name"].str.lower() == active_map] if active_map else fs_df
        if scoped_df.empty:
            scoped_df = fs_df

        matches_list = []
        for _, r in scoped_df.sort_values("finished_at", ascending=False).iterrows():
            mid = str(r["match_id"])
            has_demo = any(pmid.startswith(mid) for pmid in parsed_match_ids)
            matches_list.append(
                {
                    "match_id": mid,
                    "date": str(r["date"]),
                    "map_name": str(r["map_name"]),
                    "score": str(r["score"]),
                    "rounds": int(r["rounds"]),
                    "won": bool(r["won"]),
                    "kills": int(r["kills"]),
                    "deaths": int(r["deaths"]),
                    "assists": int(r["assists"]),
                    "adr": round(float(r["adr"]), 1),
                    "hs_pct": round(float(r["headshots_pct"]), 1),
                    "entry_wins": int(r["entry_wins"]),
                    "entry_count": int(r["entry_count"]),
                    "utility_damage": round(float(r["utility_damage"]), 0),
                    "has_demo": has_demo,
                }
            )

        return {
            "overall": _agg_df(fs_df),
            "scoped": _agg_df(scoped_df),
            "per_map": per_map,
            "matches": matches_list,
        }

    def list_matches(self) -> list[dict[str, Any]]:
        with self._connect() as con:
            df = con.execute(
                """
                SELECT match_id, map_name, source, num_rounds, ct_score, t_score, nn_model_active, updated_at
                FROM matches
                ORDER BY updated_at DESC, match_id DESC
                """
            ).fetchdf()
        return df.to_dict("records") if not df.empty else []

    def get_match(self, match_id: str) -> dict[str, Any] | None:
        with self._connect() as con:
            m_df = con.execute("SELECT * FROM matches WHERE match_id = ?", [match_id]).fetchdf()
            if m_df.empty:
                return None
            pm_df = con.execute(
                "SELECT summary_json FROM player_matches WHERE match_id = ? ORDER BY overall_rating_100 DESC",
                [match_id],
            ).fetchdf()
        m_row = m_df.iloc[0]
        return {
            "match_id": m_row["match_id"],
            "map_name": m_row["map_name"],
            "source": m_row["source"],
            "num_rounds": int(m_row["num_rounds"]),
            "ct_score": int(m_row["ct_score"]),
            "t_score": int(m_row["t_score"]),
            "nn_model_active": bool(m_row["nn_model_active"]),
            "rounds": json.loads(m_row["rounds_json"]),
            "team_economy": json.loads(m_row["team_econ_json"]),
            "win_prob_curves": json.loads(m_row["win_prob_curves_json"]),
            "players": [json.loads(s) for s in pm_df["summary_json"].tolist()],
        }

    def list_players(self) -> list[dict[str, Any]]:
        with self._connect() as con:
            df = con.execute(
                """
                WITH pm AS (
                    SELECT
                        steamid,
                        ANY_VALUE(name) AS name,
                        COUNT(*) AS matches_played,
                        SUM(rounds_played) AS total_rounds,
                        ROUND(AVG(overall_rating_100), 1) AS avg_rating_100,
                        ROUND(AVG(hltv_hybrid_rating), 2) AS avg_hltv_rating,
                        ROUND(AVG(avg_wpa_pct), 2) AS avg_wpa_pct,
                        MODE(primary_ct_role) AS main_ct_role,
                        MODE(primary_t_role) AS main_t_role
                    FROM player_matches
                    GROUP BY steamid
                ),
                fs AS (
                    SELECT steamid, COUNT(*) AS season_matches
                    FROM faceit_match_stats
                    GROUP BY steamid
                )
                SELECT
                    pm.*,
                    COALESCE(fs.season_matches, 0) AS season_matches
                FROM pm
                LEFT JOIN fs ON pm.steamid = fs.steamid
                ORDER BY season_matches DESC, matches_played DESC, total_rounds DESC, avg_rating_100 DESC
                """
            ).fetchdf()
        return df.to_dict("records") if not df.empty else []

    def get_player_career(self, player_query: str, map_name: str | None = None) -> dict[str, Any] | None:
        """Aggregate multi-demo career stats (optionally filtered by map) plus per-map breakdown."""
        with self._connect() as con:
            pm_all = con.execute(
                """
                SELECT * FROM player_matches
                WHERE steamid = ? OR LOWER(name) = LOWER(?)
                ORDER BY match_id ASC
                """,
                [player_query, player_query],
            ).fetchdf()
            if pm_all.empty:
                return None

            sid = str(pm_all["steamid"].iloc[0])
            rd_all = con.execute("SELECT * FROM player_rounds WHERE steamid = ? ORDER BY match_id, round_num", [sid]).fetchdf()
            hm_all = con.execute("SELECT * FROM player_heatmaps WHERE steamid = ?", [sid]).fetchdf()
            fs_all = con.execute("SELECT * FROM faceit_match_stats WHERE steamid = ? ORDER BY finished_at DESC", [sid]).fetchdf()

        all_summaries = [json.loads(s) for s in pm_all["summary_json"].tolist()]
        maps_played = sorted({str(m.get("map_name") or "unknown") for m in all_summaries})

        def _compute_scope(scoped_summaries: list[dict[str, Any]], scoped_rd: pd.DataFrame, scoped_hm: pd.DataFrame) -> dict[str, Any]:
            total_rounds = max(1, int(sum(m["rounds_played"] for m in scoped_summaries)))

            def _weighted_avg(section: str, key: str, default: float = 0.0) -> float:
                vals = [float(m.get(section, {}).get(key, default)) * m["rounds_played"] for m in scoped_summaries]
                return round(sum(vals) / total_rounds, 2)

            combat_agg = {
                "rounds_played": total_rounds,
                "kills": int(sum(m["combat"].get("kills", 0) for m in scoped_summaries)),
                "deaths": int(sum(m["combat"].get("deaths", 0) for m in scoped_summaries)),
                "assists": int(sum(m["combat"].get("assists", 0) for m in scoped_summaries)),
                "adr": _weighted_avg("combat", "adr"),
                "kpr": round(sum(m["combat"].get("kills", 0) for m in scoped_summaries) / total_rounds, 3),
                "dpr": round(sum(m["combat"].get("deaths", 0) for m in scoped_summaries) / total_rounds, 3),
                "kast_pct": _weighted_avg("combat", "kast_pct"),
                "opening_kills": int(sum(m["combat"].get("opening_kills", 0) for m in scoped_summaries)),
                "opening_deaths": int(sum(m["combat"].get("opening_deaths", 0) for m in scoped_summaries)),
                "opening_duel_win_pct": _weighted_avg("combat", "opening_duel_win_pct", 50.0),
                "trade_kills": int(sum(m["combat"].get("trade_kills", 0) for m in scoped_summaries)),
                "traded_deaths": int(sum(m["combat"].get("traded_deaths", 0) for m in scoped_summaries)),
                "untraded_death_pct": _weighted_avg("combat", "untraded_death_pct"),
                "multi_kill_rounds": int(sum(m["combat"].get("multi_kill_rounds", 0) for m in scoped_summaries)),
                "clutch_attempts": int(sum(m["combat"].get("clutch_attempts", 0) for m in scoped_summaries)),
                "clutch_wins": int(sum(m["combat"].get("clutch_wins", 0) for m in scoped_summaries)),
                "k2_rounds": int(sum(m["combat"].get("k2_rounds", 0) for m in scoped_summaries)),
                "k3_rounds": int(sum(m["combat"].get("k3_rounds", 0) for m in scoped_summaries)),
                "k4_rounds": int(sum(m["combat"].get("k4_rounds", 0) for m in scoped_summaries)),
                "k5_rounds": int(sum(m["combat"].get("k5_rounds", 0) for m in scoped_summaries)),
                "clutch_1v1_att": int(sum(m["combat"].get("clutch_1v1_att", 0) for m in scoped_summaries)),
                "clutch_1v1_win": int(sum(m["combat"].get("clutch_1v1_win", 0) for m in scoped_summaries)),
                "clutch_1v2_att": int(sum(m["combat"].get("clutch_1v2_att", 0) for m in scoped_summaries)),
                "clutch_1v2_win": int(sum(m["combat"].get("clutch_1v2_win", 0) for m in scoped_summaries)),
                "clutch_1v3p_att": int(sum(m["combat"].get("clutch_1v3p_att", 0) for m in scoped_summaries)),
                "clutch_1v3p_win": int(sum(m["combat"].get("clutch_1v3p_win", 0) for m in scoped_summaries)),
                "smoke_kills": int(sum(m["combat"].get("smoke_kills", 0) for m in scoped_summaries)),
                "wallbang_kills": int(sum(m["combat"].get("wallbang_kills", 0) for m in scoped_summaries)),
                "noscope_kills": int(sum(m["combat"].get("noscope_kills", 0) for m in scoped_summaries)),
                "blind_kills": int(sum(m["combat"].get("blind_kills", 0) for m in scoped_summaries)),
                "stat_rating": _weighted_avg("combat", "stat_rating", 1.0),
            }
            mech_agg = {
                "counter_strafe_pct": _weighted_avg("mechanics", "counter_strafe_pct"),
                "headshot_pct": _weighted_avg("mechanics", "headshot_pct"),
                "hit_rate_pct": _weighted_avg("mechanics", "hit_rate_pct"),
                "avg_shot_speed": _weighted_avg("mechanics", "avg_shot_speed"),
                "median_ttk_ms": _weighted_avg("mechanics", "median_ttk_ms", 280.0),
                "crosshair_jitter": _weighted_avg("mechanics", "crosshair_jitter"),
            }
            util_agg = {
                "rounds_played": total_rounds,
                "utility_dmg_per_round": _weighted_avg("utility", "utility_dmg_per_round"),
                "he_damage": round(sum(m["utility"].get("he_damage", 0) for m in scoped_summaries), 1),
                "molotov_damage": round(sum(m["utility"].get("molotov_damage", 0) for m in scoped_summaries), 1),
                "flash_assists": int(sum(m["utility"].get("flash_assists", 0) for m in scoped_summaries)),
                "enemies_flashed": int(sum(m["utility"].get("enemies_flashed", 0) for m in scoped_summaries)),
                "teammates_flashed": int(sum(m["utility"].get("teammates_flashed", 0) for m in scoped_summaries)),
                "wasted_util_pct": _weighted_avg("utility", "wasted_util_pct"),
            }
            econ_agg = {
                "avg_equip_value": _weighted_avg("economy", "avg_equip_value"),
                "avg_cash_spent": _weighted_avg("economy", "avg_cash_spent"),
                "avg_saved_value": _weighted_avg("economy", "avg_saved_value"),
                "dmg_per_1k_equip": _weighted_avg("economy", "dmg_per_1k_equip"),
                "survival_rate_pct": _weighted_avg("economy", "survival_rate_pct"),
                "eco_discipline_errors": int(sum(m["economy"].get("eco_discipline_errors", 0) for m in scoped_summaries)),
            }
            avg_wpa = round(sum(m["avg_wpa_pct"] * m["rounds_played"] for m in scoped_summaries) / total_rounds, 2)

            # Aggregate Round Swings & Duel Swings
            all_duels = [d for m in scoped_summaries for d in (m.get("swings", {}).get("duel_events") or [])]
            total_duel_sw = round(sum(float(m.get("swings", {}).get("total_duel_swing_pct", 0.0)) for m in scoped_summaries), 1)
            avg_duel_sw = round(total_duel_sw / total_rounds, 2)
            kill_sw = round(sum(float(m.get("swings", {}).get("kill_swing_pct", 0.0)) for m in scoped_summaries), 1)
            death_sw = round(sum(float(m.get("swings", {}).get("death_swing_pct", 0.0)) for m in scoped_summaries), 1)
            obj_sw = round(sum(float(m.get("swings", {}).get("objective_swing_pct", 0.0)) for m in scoped_summaries), 1)
            underdog_wins = int(sum(int(m.get("swings", {}).get("underdog_duels_won", 0)) for m in scoped_summaries))
            adv_deaths = int(sum(int(m.get("swings", {}).get("advantage_deaths", 0)) for m in scoped_summaries))

            duels_won = sum(1 for d in all_duels if d["outcome"] == "WIN")
            duels_lost = sum(1 for d in all_duels if d["outcome"] == "LOSS")
            top_pos_duels = sorted([d for d in all_duels if d["duel_swing_pct"] > 0], key=lambda d: d["duel_swing_pct"], reverse=True)[:6]
            top_neg_duels = sorted([d for d in all_duels if d["duel_swing_pct"] < 0], key=lambda d: d["duel_swing_pct"])[:6]
            swings_agg = {
                "total_round_swing_pct": round(avg_wpa * total_rounds, 1),
                "avg_round_swing_pct": avg_wpa,
                "total_duel_swing_pct": total_duel_sw,
                "avg_duel_swing_pct": avg_duel_sw,
                "kill_swing_pct": kill_sw,
                "kill_swing_per_round_pct": round(kill_sw / total_rounds, 2),
                "avg_swing_per_kill_pct": round(kill_sw / max(duels_won, 1), 2),
                "death_swing_pct": death_sw,
                "death_swing_per_round_pct": round(death_sw / total_rounds, 2),
                "avg_swing_per_death_pct": round(death_sw / max(duels_lost, 1), 2),
                "objective_swing_pct": obj_sw,
                "underdog_duels_won": underdog_wins,
                "advantage_deaths": adv_deaths,
                "duels_won": duels_won,
                "duels_lost": duels_lost,
                "top_positive_duels": top_pos_duels,
                "top_negative_duels": top_neg_duels,
            }

            # Aggregate Weapon Mastery across scoped matches
            w_agg: dict[str, dict[str, Any]] = {}
            for m in scoped_summaries:
                for w in (m.get("mechanics", {}).get("weapon_stats") or []):
                    wn = str(w["weapon"])
                    if wn not in w_agg:
                        w_agg[wn] = {"weapon": wn, "kills": 0, "headshots": 0, "damage": 0.0, "shots": 0, "hits": 0, "cs_shots": 0}
                    w_agg[wn]["kills"] += int(w.get("kills", 0))
                    w_agg[wn]["headshots"] += int(w.get("headshots", 0))
                    w_agg[wn]["damage"] += float(w.get("damage", 0.0))
                    w_agg[wn]["shots"] += int(w.get("shots", 0))
                    w_agg[wn]["hits"] += int(w.get("hits", 0))
                    w_agg[wn]["cs_shots"] += int(w.get("cs_shots", 0))
            weapon_stats_agg = sorted(
                [
                    {
                        "weapon": v["weapon"],
                        "kills": v["kills"],
                        "headshots": v["headshots"],
                        "hs_pct": round(v["headshots"] / max(v["kills"], 1) * 100.0, 1) if v["kills"] > 0 else 0.0,
                        "damage": round(v["damage"], 1),
                        "shots": v["shots"],
                        "accuracy_pct": round(min(100.0, v["hits"] / max(v["shots"], 1) * 100.0), 1) if v["shots"] > 0 else 0.0,
                        "counter_strafe_pct": round(v["cs_shots"] / max(v["shots"], 1) * 100.0, 1) if v["shots"] > 0 else 0.0,
                    }
                    for v in w_agg.values()
                ],
                key=lambda x: (x["kills"], x["damage"]),
                reverse=True,
            )[:10]

            # CT vs T side splits from round rows
            side_splits: dict[str, dict[str, Any]] = {}
            if not scoped_rd.empty:
                for side_key in ("CT", "T"):
                    s_df = scoped_rd[scoped_rd["side"] == side_key]
                    if s_df.empty:
                        continue
                    nr = len(s_df)
                    sk = int(s_df["kills"].sum())
                    sd = int(s_df["deaths"].sum())
                    sa = int(s_df["assists"].sum())
                    op_k = int(s_df["opening_kill"].sum())
                    op_d = int(s_df["opening_death"].sum())
                    duel_sw_col = s_df["duel_swing_pct"] if "duel_swing_pct" in s_df.columns else pd.Series([0.0] * nr)
                    side_splits[side_key] = {
                        "rounds": nr,
                        "win_pct": round(float(s_df["won_round"].mean() * 100.0), 1),
                        "kills": sk,
                        "deaths": sd,
                        "kd_ratio": round(sk / max(sd, 1), 2),
                        "adr": round(float(s_df["damage_dealt"].sum() / nr), 1),
                        "kast_pct": round(float(s_df["kast"].mean() * 100.0), 1),
                        "survival_pct": round(float(s_df["survived"].mean() * 100.0), 1),
                        "opening_win_pct": round(op_k / max(op_k + op_d, 1) * 100.0, 1),
                        "avg_round_swing_pct": round(float(s_df["wpa_delta_pct"].mean()), 2),
                        "avg_duel_swing_pct": round(float(duel_sw_col.fillna(0).mean()), 2),
                        "apr": round(sa / nr, 2),
                    }

            scores = HybridRatingEngine.score_player_pillars(combat_agg, mech_agg, util_agg, econ_agg, avg_wpa_pct=avg_wpa)

            ct_roles = scoped_rd[scoped_rd["side"] == "CT"]["role"].value_counts().to_dict() if not scoped_rd.empty else {}
            t_roles = scoped_rd[scoped_rd["side"] == "T"]["role"].value_counts().to_dict() if not scoped_rd.empty else {}
            roles_agg = {
                "primary_ct_role": max(ct_roles, key=ct_roles.get) if ct_roles else "UNKNOWN",
                "primary_t_role": max(t_roles, key=t_roles.get) if t_roles else "UNKNOWN",
                "ct_distribution": {str(k): int(v) for k, v in ct_roles.items()},
                "t_distribution": {str(k): int(v) for k, v in t_roles.items()},
            }

            buy_tier_breakdown = []
            if not scoped_rd.empty:
                bt = (
                    scoped_rd.groupby("buy_tier", as_index=False)
                    .agg(
                        rounds=("round_num", "count"),
                        win_rate_pct=("won_round", lambda s: round(float(s.mean() * 100.0), 1)),
                        avg_equip=("equip_value", "mean"),
                        avg_damage=("damage_dealt", "mean"),
                        avg_wpa_pct=("wpa_delta_pct", "mean"),
                        survival_pct=("survived", lambda s: round(float(s.mean() * 100.0), 1)),
                    )
                )
                for col in ("avg_equip", "avg_damage", "avg_wpa_pct"):
                    bt[col] = bt[col].round(1)
                buy_tier_breakdown = bt.to_dict("records")

            merged_heatmaps: list[dict[str, Any]] = []
            if not scoped_hm.empty:
                grouped: dict[tuple[str, str], np.ndarray] = {}
                pts_map: dict[tuple[str, str], list] = {}
                for _, row in scoped_hm.iterrows():
                    h = json.loads(row["heatmap_json"])
                    key = (str(h["map_name"]), str(h["side"]))
                    arr = np.array(h["grid"], dtype=np.int32)
                    grouped[key] = grouped[key] + arr if key in grouped else arr
                    pts_map.setdefault(key, [])
                    if len(pts_map[key]) < 600:
                        pts_map[key].extend(h.get("points", [])[:250])
                for (mname, side), grid in grouped.items():
                    merged_heatmaps.append(
                        {
                            "map_name": mname,
                            "side": side,
                            "grid": grid.tolist(),
                            "points": pts_map.get((mname, side), [])[:600],
                        }
                    )

            round_records = scoped_rd.to_dict("records") if not scoped_rd.empty else []
            obj = {
                "steamid": sid,
                "name": str(pm_all["name"].iloc[-1]),
                "matches_played": len(scoped_summaries),
                "rounds_played": total_rounds,
                "overall_rating_100": scores["overall_rating_100"],
                "hltv_hybrid_rating": scores["hltv_hybrid_rating"],
                "avg_wpa_pct": avg_wpa,
                "pillars": scores["pillars"],
                "combat": combat_agg,
                "mechanics": mech_agg,
                "utility": util_agg,
                "economy": econ_agg,
                "roles": roles_agg,
                "swings": swings_agg,
                "side_splits": side_splits,
                "weapon_stats": weapon_stats_agg,
                "buy_tier_breakdown": buy_tier_breakdown,
                "match_history": [
                    {
                        "match_id": m["match_id"],
                        "map_name": m["map_name"],
                        "rounds_played": m["rounds_played"],
                        "overall_rating_100": m["overall_rating_100"],
                        "hltv_hybrid_rating": m["hltv_hybrid_rating"],
                        "avg_wpa_pct": m["avg_wpa_pct"],
                        "kills": m["combat"].get("kills", 0),
                        "deaths": m["combat"].get("deaths", 0),
                        "adr": m["combat"].get("adr", 0.0),
                        "kast_pct": m["combat"].get("kast_pct", 0.0),
                        "primary_ct_role": m["roles"].get("primary_ct_role", "UNKNOWN"),
                        "primary_t_role": m["roles"].get("primary_t_role", "UNKNOWN"),
                    }
                    for m in scoped_summaries
                ],
                "heatmaps": merged_heatmaps,
                "recent_rounds": round_records[-250:],
            }
            obj["coaching"] = build_coaching_report(obj, round_details=round_records)
            return obj

        # Per-map summary rows across all played maps
        per_map_breakdown: list[dict[str, Any]] = []
        for mname in maps_played:
            m_sums = [m for m in all_summaries if str(m.get("map_name") or "unknown") == mname]
            m_ids = {m["match_id"] for m in m_sums}
            m_rd = rd_all[rd_all["match_id"].isin(m_ids)] if not rd_all.empty else pd.DataFrame()
            m_hm = hm_all[hm_all["match_id"].isin(m_ids)] if not hm_all.empty else pd.DataFrame()
            sc = _compute_scope(m_sums, m_rd, m_hm)
            per_map_breakdown.append(
                {
                    "map_name": mname,
                    "matches": sc["matches_played"],
                    "rounds": sc["rounds_played"],
                    "overall_rating_100": sc["overall_rating_100"],
                    "hltv_hybrid_rating": sc["hltv_hybrid_rating"],
                    "avg_wpa_pct": sc["avg_wpa_pct"],
                    "kd_ratio": round(sc["combat"]["kills"] / max(sc["combat"]["deaths"], 1), 2),
                    "adr": sc["combat"]["adr"],
                    "kast_pct": sc["combat"]["kast_pct"],
                    "counter_strafe_pct": sc["mechanics"]["counter_strafe_pct"],
                    "primary_ct_role": sc["roles"]["primary_ct_role"],
                    "primary_t_role": sc["roles"]["primary_t_role"],
                }
            )
        per_map_breakdown.sort(key=lambda r: (r["matches"], r["overall_rating_100"]), reverse=True)

        # Compute overall career summary across all maps first
        overall_sc = _compute_scope(all_summaries, rd_all, hm_all)
        overall_summary = {
            "map_name": "all",
            "matches": overall_sc["matches_played"],
            "rounds": overall_sc["rounds_played"],
            "overall_rating_100": overall_sc["overall_rating_100"],
            "hltv_hybrid_rating": overall_sc["hltv_hybrid_rating"],
            "avg_wpa_pct": overall_sc["avg_wpa_pct"],
            "kd_ratio": round(overall_sc["combat"]["kills"] / max(overall_sc["combat"]["deaths"], 1), 2),
            "adr": overall_sc["combat"]["adr"],
            "kast_pct": overall_sc["combat"]["kast_pct"],
            "counter_strafe_pct": overall_sc["mechanics"]["counter_strafe_pct"],
            "primary_ct_role": overall_sc["roles"]["primary_ct_role"],
            "primary_t_role": overall_sc["roles"]["primary_t_role"],
        }

        # Apply optional map filter for the active scope
        active_map = map_name.strip().lower() if map_name and map_name.strip().lower() not in ("", "all") else None
        if active_map is not None:
            f_sums = [m for m in all_summaries if str(m.get("map_name") or "").lower() == active_map]
            if not f_sums:
                return None
            f_ids = {m["match_id"] for m in f_sums}
            f_rd = rd_all[rd_all["match_id"].isin(f_ids)] if not rd_all.empty else pd.DataFrame()
            f_hm = hm_all[hm_all["match_id"].isin(f_ids)] if not hm_all.empty else pd.DataFrame()
            result = _compute_scope(f_sums, f_rd, f_hm)
        else:
            result = overall_sc

        parsed_match_ids = {str(m["match_id"]) for m in all_summaries}
        result["active_map"] = active_map or "all"
        result["maps_played"] = maps_played
        result["overall_summary"] = overall_summary
        result["per_map_breakdown"] = per_map_breakdown
        result["faceit_season"] = self._build_faceit_season(fs_all, parsed_match_ids, active_map=active_map)
        return result
