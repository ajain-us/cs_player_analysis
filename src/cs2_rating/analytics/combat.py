"""Combat impact, KAST, trade kills/deaths, opening duels, multi-kills, and clutch tracking."""

from __future__ import annotations

import pandas as pd

from ..config import TICK_RATE
from ..ingest.schema import MatchData, RoundInfo
from .resources import extract_side_from_group
from .rounds import assign_round_numbers, compute_effective_damage


def compute_combat_metrics(match: MatchData, rounds: list[RoundInfo], trade_window_sec: float = 5.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-player-per-round combat flags and per-match combat summary.

    Returns:
        (round_combat_df, match_combat_summary_df)
    """
    if match.player_states.empty or not rounds:
        return pd.DataFrame(), pd.DataFrame()

    ps = assign_round_numbers(match.player_states, rounds)
    if ps.empty:
        return pd.DataFrame(), pd.DataFrame()

    kills = assign_round_numbers(match.kills, rounds) if not match.kills.empty else pd.DataFrame()
    damage = compute_effective_damage(match.damage, rounds) if not match.damage.empty else pd.DataFrame()

    trade_ticks = int(trade_window_sec * TICK_RATE)
    round_lookup = {r.round_num: r for r in rounds}

    round_rows: list[dict] = []

    for r_num, r_states in ps.groupby("round_num"):
        r_info = round_lookup.get(int(r_num))
        if r_info is None:
            continue

        # Map each player in round -> side, name, survival
        players_in_round: dict[str, dict] = {}
        for sid, p_df in r_states.groupby("steamid"):
            p_df = p_df.sort_values("tick")
            side = extract_side_from_group(p_df)
            if side == "UNKNOWN":
                continue
            players_in_round[str(sid)] = {
                "name": str(p_df["name"].iloc[0]) if "name" in p_df.columns else str(sid),
                "side": side,
                "survived": bool(p_df["is_alive"].iloc[-1]) if "is_alive" in p_df.columns else False,
            }

        r_kills = kills[kills["round_num"] == r_num].sort_values("tick").reset_index(drop=True) if not kills.empty else pd.DataFrame()
        r_dmg = damage[damage["round_num"] == r_num] if not damage.empty else pd.DataFrame()

        # Identify opening duel & trade relationships
        opening_killer = None
        opening_victim = None
        trade_kills_set: set[str] = set()
        traded_deaths_set: set[str] = set()
        clutch_attempts: dict[str, int] = {}  # sid -> enemy_count
        clutch_wins: set[str] = set()

        if not r_kills.empty and {"attacker_steamid", "user_steamid", "tick"}.issubset(r_kills.columns):
            opening_killer = str(r_kills["attacker_steamid"].iloc[0])
            opening_victim = str(r_kills["user_steamid"].iloc[0])

            # Track alive counts for clutch detection
            alive_by_side = {
                "CT": {s for s, info in players_in_round.items() if info["side"] == "CT"},
                "T": {s for s, info in players_in_round.items() if info["side"] == "T"},
            }
            kill_records = r_kills.to_dict("records")
            for idx, kr in enumerate(kill_records):
                att = str(kr.get("attacker_steamid") or "")
                vic = str(kr.get("user_steamid") or "")
                ktick = int(kr["tick"])

                # Update alive sets for clutch check
                v_side = players_in_round.get(vic, {}).get("side")
                if v_side in alive_by_side and vic in alive_by_side[v_side]:
                    alive_by_side[v_side].discard(vic)
                    if len(alive_by_side[v_side]) == 1:
                        last_man = next(iter(alive_by_side[v_side]))
                        opp_side = "T" if v_side == "CT" else "CT"
                        opp_alive = len(alive_by_side[opp_side])
                        if opp_alive >= 1 and last_man not in clutch_attempts:
                            clutch_attempts[last_man] = opp_alive
                            if v_side == r_info.winner:
                                clutch_wins.add(last_man)

                # Trade check: did someone on victim's team kill `att` within trade_ticks?
                if v_side:
                    for nxt in kill_records[idx + 1 :]:
                        ntick = int(nxt["tick"])
                        if ntick - ktick > trade_ticks:
                            break
                        n_att = str(nxt.get("attacker_steamid") or "")
                        n_vic = str(nxt.get("user_steamid") or "")
                        n_att_side = players_in_round.get(n_att, {}).get("side")
                        if n_vic == att and n_att_side == v_side:
                            traded_deaths_set.add(vic)
                            trade_kills_set.add(n_att)
                            break

        for sid, pinfo in players_in_round.items():
            k_cnt = 0
            d_cnt = 0
            a_cnt = 0
            if not r_kills.empty:
                if "attacker_steamid" in r_kills.columns:
                    k_cnt = int((r_kills["attacker_steamid"].astype(str) == sid).sum())
                if "user_steamid" in r_kills.columns:
                    d_cnt = int((r_kills["user_steamid"].astype(str) == sid).sum())
                if "assister_steamid" in r_kills.columns:
                    a_cnt = int((r_kills["assister_steamid"].astype(str) == sid).sum())

            dmg_cnt = 0.0
            if not r_dmg.empty and "attacker_steamid" in r_dmg.columns:
                dmg_col = "actual_dmg_health" if "actual_dmg_health" in r_dmg.columns else "dmg_health"
                dmg_cnt = float(r_dmg[r_dmg["attacker_steamid"].astype(str) == sid][dmg_col].fillna(0).sum())

            survived = pinfo["survived"]
            traded = sid in traded_deaths_set
            kast = (k_cnt > 0) or (a_cnt > 0) or survived or traded
            untraded_death = (d_cnt > 0) and (not traded)

            clutch_vs = clutch_attempts.get(sid, 0)
            c_won = sid in clutch_wins

            round_rows.append(
                {
                    "match_id": match.match_id,
                    "round_num": int(r_num),
                    "steamid": sid,
                    "name": pinfo["name"],
                    "side": pinfo["side"],
                    "kills": k_cnt,
                    "deaths": d_cnt,
                    "assists": a_cnt,
                    "damage": dmg_cnt,
                    "survived": survived,
                    "kast": kast,
                    "opening_kill": sid == opening_killer,
                    "opening_death": sid == opening_victim,
                    "trade_kill": sid in trade_kills_set,
                    "traded_death": traded,
                    "untraded_death": untraded_death,
                    "multi_kill_2k_plus": k_cnt >= 2,
                    "k2": k_cnt == 2,
                    "k3": k_cnt == 3,
                    "k4": k_cnt == 4,
                    "k5": k_cnt >= 5,
                    "clutch_attempt_vs": clutch_vs,
                    "clutch_won": c_won,
                    "clutch_1v1_att": clutch_vs == 1,
                    "clutch_1v1_win": clutch_vs == 1 and c_won,
                    "clutch_1v2_att": clutch_vs == 2,
                    "clutch_1v2_win": clutch_vs == 2 and c_won,
                    "clutch_1v3p_att": clutch_vs >= 3,
                    "clutch_1v3p_win": clutch_vs >= 3 and c_won,
                }
            )

    rc_df = pd.DataFrame(round_rows)
    if rc_df.empty:
        return rc_df, pd.DataFrame()

    # Special kill flags per player across match (thrusmoke, penetrated, noscope, attackerblind)
    special_map: dict[str, dict[str, int]] = {}
    if not kills.empty and "attacker_steamid" in kills.columns:
        for att_sid, kgrp in kills.groupby("attacker_steamid"):
            asid = str(att_sid)
            special_map[asid] = {
                "smoke_kills": int(kgrp["thrusmoke"].fillna(False).astype(bool).sum()) if "thrusmoke" in kgrp.columns else 0,
                "wallbang_kills": int(kgrp["penetrated"].fillna(0).astype(int).gt(0).sum()) if "penetrated" in kgrp.columns else 0,
                "noscope_kills": int(kgrp["noscope"].fillna(False).astype(bool).sum()) if "noscope" in kgrp.columns else 0,
                "blind_kills": int(kgrp["attackerblind"].fillna(False).astype(bool).sum()) if "attackerblind" in kgrp.columns else 0,
            }

    summary = (
        rc_df.groupby(["match_id", "steamid"], as_index=False)
        .agg(
            name=("name", "first"),
            rounds_played=("round_num", "count"),
            kills=("kills", "sum"),
            deaths=("deaths", "sum"),
            assists=("assists", "sum"),
            total_damage=("damage", "sum"),
            survived_rounds=("survived", "sum"),
            kast_rounds=("kast", "sum"),
            opening_kills=("opening_kill", "sum"),
            opening_deaths=("opening_death", "sum"),
            trade_kills=("trade_kill", "sum"),
            traded_deaths=("traded_death", "sum"),
            untraded_deaths=("untraded_death", "sum"),
            multi_kill_rounds=("multi_kill_2k_plus", "sum"),
            k2_rounds=("k2", "sum"),
            k3_rounds=("k3", "sum"),
            k4_rounds=("k4", "sum"),
            k5_rounds=("k5", "sum"),
            clutch_attempts=("clutch_attempt_vs", lambda s: int((s > 0).sum())),
            clutch_wins=("clutch_won", "sum"),
            clutch_1v1_att=("clutch_1v1_att", "sum"),
            clutch_1v1_win=("clutch_1v1_win", "sum"),
            clutch_1v2_att=("clutch_1v2_att", "sum"),
            clutch_1v2_win=("clutch_1v2_win", "sum"),
            clutch_1v3p_att=("clutch_1v3p_att", "sum"),
            clutch_1v3p_win=("clutch_1v3p_win", "sum"),
        )
    )
    summary["smoke_kills"] = summary["steamid"].map(lambda s: special_map.get(str(s), {}).get("smoke_kills", 0))
    summary["wallbang_kills"] = summary["steamid"].map(lambda s: special_map.get(str(s), {}).get("wallbang_kills", 0))
    summary["noscope_kills"] = summary["steamid"].map(lambda s: special_map.get(str(s), {}).get("noscope_kills", 0))
    summary["blind_kills"] = summary["steamid"].map(lambda s: special_map.get(str(s), {}).get("blind_kills", 0))
    rp = summary["rounds_played"].clip(lower=1)
    summary["kpr"] = (summary["kills"] / rp).round(3)
    summary["dpr"] = (summary["deaths"] / rp).round(3)
    summary["apr"] = (summary["assists"] / rp).round(3)
    summary["adr"] = (summary["total_damage"] / rp).round(1)
    summary["kast_pct"] = (summary["kast_rounds"] / rp * 100.0).round(1)
    summary["kd_ratio"] = (summary["kills"] / summary["deaths"].clip(lower=1)).round(2)
    summary["opening_duel_win_pct"] = (
        summary["opening_kills"] / (summary["opening_kills"] + summary["opening_deaths"]).clip(lower=1) * 100.0
    ).round(1)
    summary["untraded_death_pct"] = (summary["untraded_deaths"] / summary["deaths"].clip(lower=1) * 100.0).round(1)

    # HLTV 2.0-style statistical impact + rating baseline (paired later with NN WPA!)
    impact = 2.13 * summary["kpr"] + 0.42 * summary["apr"] - 0.41
    summary["hltv_impact"] = impact.round(3)
    summary["stat_rating"] = (
        0.0073 * summary["kast_pct"]
        + 0.3591 * summary["kpr"]
        - 0.5329 * summary["dpr"]
        + 0.2372 * impact
        + 0.0032 * summary["adr"]
        + 0.1587
    ).round(3)

    return rc_df, summary
