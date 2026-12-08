"""Per-round economy, buy tier, equipment retention, and resource efficiency analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import WEAPON_COSTS, classify_weapon, normalize_weapon_name
from ..ingest.schema import MatchData, RoundInfo
from .rounds import assign_round_numbers, compute_effective_damage


def _classify_buy_tier(round_num: int, team_avg_equip: float, team_avg_balance_after: float) -> str:
    if round_num in (1, 13):
        return "PISTOL"
    if team_avg_equip < 1400:
        return "ECO"
    if team_avg_equip < 3200:
        if team_avg_balance_after < 1400:
            return "FORCE_BUY"
        return "HALF_BUY"
    return "FULL_BUY"


def _normalize_side(team_name: object, team_num: object) -> str:
    s = str(team_name or "").strip().upper()
    if s in ("CT", "COUNTERTERRORIST", "COUNTER-TERRORIST"):
        return "CT"
    if s in ("T", "TERRORIST"):
        return "T"
    if pd.notna(team_num):
        try:
            n = int(team_num)
            if n == 3:
                return "CT"
            if n == 2:
                return "T"
        except (TypeError, ValueError):
            pass
    return "UNKNOWN"


def extract_side_from_group(p_df: pd.DataFrame) -> str:
    """Resolve CT/T side using first non-null team_name/team_num in a player's round ticks."""
    t_names = p_df["team_name"].dropna().tolist() if "team_name" in p_df.columns else []
    t_nums = p_df["team_num"].dropna().tolist() if "team_num" in p_df.columns else []
    for tn in t_names:
        s = _normalize_side(tn, None)
        if s != "UNKNOWN":
            return s
    for num in t_nums:
        s = _normalize_side(None, num)
        if s != "UNKNOWN":
            return s
    return "UNKNOWN"


def compute_round_resources(match: MatchData, rounds: list[RoundInfo]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-player-per-round resource metrics and per-round team economy summaries.

    Returns:
        (player_round_resources_df, team_round_economy_df)
    """
    if match.player_states.empty or not rounds:
        return pd.DataFrame(), pd.DataFrame()

    ps = assign_round_numbers(match.player_states, rounds)
    if ps.empty:
        return pd.DataFrame(), pd.DataFrame()

    dmg_df = compute_effective_damage(match.damage, rounds) if not match.damage.empty else pd.DataFrame()
    kill_df = assign_round_numbers(match.kills, rounds) if not match.kills.empty else pd.DataFrame()
    gren_df = assign_round_numbers(match.grenade_events, rounds) if not match.grenade_events.empty else pd.DataFrame()

    round_lookup = {r.round_num: r for r in rounds}
    player_rows: list[dict] = []

    for r_num, r_states in ps.groupby("round_num"):
        r_info = round_lookup.get(int(r_num))
        if r_info is None:
            continue

        # Precompute damage/kills per attacker in this round
        r_dmg = dmg_df[dmg_df["round_num"] == r_num] if not dmg_df.empty else pd.DataFrame()
        r_kills = kill_df[kill_df["round_num"] == r_num] if not kill_df.empty else pd.DataFrame()
        r_gren = gren_df[gren_df["round_num"] == r_num] if not gren_df.empty else pd.DataFrame()

        for steamid, p_df in r_states.groupby("steamid"):
            p_df = p_df.sort_values("tick")
            sid = str(steamid)
            name = str(p_df["name"].iloc[0]) if "name" in p_df.columns else sid
            side = extract_side_from_group(p_df)
            if side == "UNKNOWN":
                continue

            start_row = p_df.iloc[0]
            end_row = p_df.iloc[-1]

            # Freeze-end snapshot captures post-buy equipment & remaining cash
            post_freeze = p_df[p_df["tick"] >= r_info.freeze_end_tick]
            buy_snap = post_freeze.iloc[0] if not post_freeze.empty else end_row

            start_balance = float(start_row.get("balance", 0) or 0)
            end_balance = float(end_row.get("balance", 0) or 0)
            cash_spent = float(p_df["cash_spent_this_round"].max()) if "cash_spent_this_round" in p_df.columns else max(0.0, start_balance - end_balance)
            equip_value = float(buy_snap.get("current_equip_value", 0) or 0)
            if equip_value <= 0 and "current_equip_value" in p_df.columns:
                equip_value = float(p_df["current_equip_value"].max() or 0)

            survived = bool(end_row.get("is_alive", False))
            saved_value = float(end_row.get("current_equip_value", equip_value) or 0) if survived else 0.0

            # Primary weapon held during live ticks
            live_df = post_freeze[post_freeze["is_alive"].astype(bool)] if "is_alive" in post_freeze.columns else post_freeze
            primary_weapon = "unknown"
            if not live_df.empty and "active_weapon_name" in live_df.columns:
                weapons = [normalize_weapon_name(w) for w in live_df["active_weapon_name"].dropna().tolist()]
                non_util = [w for w in weapons if classify_weapon(w) not in ("knife", "utility", "c4", "unknown")]
                chosen_pool = non_util if non_util else weapons
                if chosen_pool:
                    primary_weapon = pd.Series(chosen_pool).value_counts().index[0]

            primary_cat = classify_weapon(primary_weapon)
            armor_val = float(buy_snap.get("armor_value", 0) or 0)
            has_helmet = bool(buy_snap.get("has_helmet", False)) if "has_helmet" in buy_snap.index else (armor_val >= 95 and cash_spent >= 1000)
            has_defuser = bool(buy_snap.get("has_defuser", False)) if "has_defuser" in buy_snap.index else False

            # Estimate utility spend/value from residual equip value beyond weapon + armor + kit
            weapon_cost = WEAPON_COSTS.get(primary_weapon, 0)
            armor_cost = 1000 if (armor_val > 0 and has_helmet) else (650 if armor_val > 0 else 0)
            kit_cost = 400 if (side == "CT" and has_defuser) else 0
            residual_util = max(0.0, equip_value - (weapon_cost + armor_cost + kit_cost))
            est_util_budget = min(1400.0, residual_util)

            nades_thrown = 0
            if not r_gren.empty and "user_steamid" in r_gren.columns:
                nades_thrown = int((r_gren["user_steamid"].astype(str) == sid).sum())

            # Damage and kills in this round
            dmg_dealt = 0.0
            if not r_dmg.empty and "attacker_steamid" in r_dmg.columns:
                dmg_col = "actual_dmg_health" if "actual_dmg_health" in r_dmg.columns else "dmg_health"
                dmg_dealt = float(r_dmg[r_dmg["attacker_steamid"].astype(str) == sid][dmg_col].fillna(0).sum())
            kills = 0
            if not r_kills.empty and "attacker_steamid" in r_kills.columns:
                kills = int((r_kills["attacker_steamid"].astype(str) == sid).sum())

            denom_k = max(equip_value, 800.0) / 1000.0
            dmg_per_1k = dmg_dealt / denom_k
            kills_per_1k = kills / denom_k

            # Unused utility penalty: died with high estimated utility budget and zero grenades thrown
            wasted_util_flag = (not survived) and (est_util_budget >= 400.0) and (nades_thrown == 0)

            player_rows.append(
                {
                    "match_id": match.match_id,
                    "round_num": int(r_num),
                    "steamid": sid,
                    "name": name,
                    "side": side,
                    "won_round": side == r_info.winner,
                    "start_balance": start_balance,
                    "cash_spent": cash_spent,
                    "end_balance": end_balance,
                    "equip_value": equip_value,
                    "saved_value": saved_value,
                    "survived": survived,
                    "primary_weapon": primary_weapon,
                    "primary_category": primary_cat,
                    "armor_value": armor_val,
                    "has_helmet": has_helmet,
                    "has_defuser": has_defuser,
                    "est_util_budget": est_util_budget,
                    "nades_thrown": nades_thrown,
                    "wasted_util_flag": wasted_util_flag,
                    "damage_dealt": dmg_dealt,
                    "kills": kills,
                    "dmg_per_1k_equip": round(dmg_per_1k, 2),
                    "kills_per_1k_equip": round(kills_per_1k, 3),
                }
            )

    res_df = pd.DataFrame(player_rows)
    if res_df.empty:
        return res_df, pd.DataFrame()

    # Team-level aggregation & buy tier assignment
    team_agg = (
        res_df.groupby(["match_id", "round_num", "side"], as_index=False)
        .agg(
            team_total_equip=("equip_value", "sum"),
            team_avg_equip=("equip_value", "mean"),
            team_cash_spent=("cash_spent", "sum"),
            team_avg_end_balance=("end_balance", "mean"),
            team_saved_value=("saved_value", "sum"),
            won_round=("won_round", "first"),
        )
    )
    team_agg["buy_tier"] = [
        _classify_buy_tier(int(r), float(eq), float(bal))
        for r, eq, bal in zip(team_agg["round_num"], team_agg["team_avg_equip"], team_agg["team_avg_end_balance"])
    ]

    # Attach opponent avg equip and own buy_tier back onto player rows
    opp = team_agg[["round_num", "side", "team_avg_equip", "buy_tier"]].rename(
        columns={"side": "opp_side", "team_avg_equip": "opp_avg_equip", "buy_tier": "opp_buy_tier"}
    )
    own = team_agg[["round_num", "side", "team_avg_equip", "buy_tier"]]

    res_df = res_df.merge(own, on=["round_num", "side"], how="left")
    res_df["opp_side"] = np.where(res_df["side"] == "CT", "T", "CT")
    res_df = res_df.merge(opp, on=["round_num", "opp_side"], how="left").drop(columns=["opp_side"])
    res_df["equip_diff_vs_opp"] = res_df["equip_value"] - res_df["opp_avg_equip"].fillna(res_df["equip_value"])

    # Detect lone-force mistake: player spent >= 2400 when team was on ECO
    res_df["eco_discipline_error"] = (res_df["buy_tier"] == "ECO") & (res_df["cash_spent"] >= 2200)

    return res_df, team_agg
