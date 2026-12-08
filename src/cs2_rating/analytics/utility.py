"""Utility effectiveness analysis: HE/Molotov damage, flashes, assists, and wasted utility."""

from __future__ import annotations

import pandas as pd

from ..config import normalize_weapon_name
from ..ingest.schema import MatchData, RoundInfo
from .rounds import assign_round_numbers


def compute_utility_metrics(
    match: MatchData,
    rounds: list[RoundInfo],
    resources_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute per-player utility usage and impact across a match."""
    players = match.players_table()
    if players.empty or not rounds:
        return pd.DataFrame()

    n_rounds = len(rounds)
    dmg = assign_round_numbers(match.damage, rounds) if not match.damage.empty else pd.DataFrame()
    kills = assign_round_numbers(match.kills, rounds) if not match.kills.empty else pd.DataFrame()
    blinds = assign_round_numbers(match.blind_events, rounds) if not match.blind_events.empty else pd.DataFrame()
    grens = assign_round_numbers(match.grenade_events, rounds) if not match.grenade_events.empty else pd.DataFrame()

    # Build side lookup per (round_num, steamid) for team-flash detection
    side_map: dict[tuple[int, str], str] = {}
    if resources_df is not None and not resources_df.empty:
        for _, r in resources_df.iterrows():
            side_map[(int(r["round_num"]), str(r["steamid"]))] = str(r["side"])

    rows: list[dict] = []
    for _, prow in players.iterrows():
        sid = str(prow["steamid"])
        name = str(prow["name"])
        rounds_played = n_rounds
        wasted_util_rounds = 0
        if resources_df is not None and not resources_df.empty:
            p_res = resources_df[resources_df["steamid"].astype(str) == sid]
            if not p_res.empty:
                rounds_played = len(p_res)
                wasted_util_rounds = int(p_res["wasted_util_flag"].sum())

        he_dmg = 0.0
        molo_dmg = 0.0
        if not dmg.empty and {"attacker_steamid", "weapon", "dmg_health"}.issubset(dmg.columns):
            pdmg = dmg[dmg["attacker_steamid"].astype(str) == sid]
            for _, dr in pdmg.iterrows():
                w = normalize_weapon_name(dr["weapon"])
                val = float(dr["dmg_health"] or 0)
                if w == "hegrenade":
                    he_dmg += val
                elif w in ("molotov", "incgrenade", "inferno"):
                    molo_dmg += val

        flash_assists = 0
        if not kills.empty and {"assister_steamid", "assistedflash"}.issubset(kills.columns):
            flash_assists = int(
                len(kills[(kills["assister_steamid"].astype(str) == sid) & (kills["assistedflash"].fillna(False).astype(bool))])
            )

        enemies_flashed = 0
        teammates_flashed = 0
        self_flashes = 0
        enemy_blind_sec = 0.0
        if not blinds.empty and {"attacker_steamid", "user_steamid"}.issubset(blinds.columns):
            pb = blinds[blinds["attacker_steamid"].astype(str) == sid]
            for _, br in pb.iterrows():
                vic = str(br["user_steamid"])
                dur = float(br.get("blind_duration", 0) or 0)
                if dur < 0.4:
                    continue
                rn = int(br["round_num"])
                if vic == sid:
                    self_flashes += 1
                elif side_map.get((rn, vic)) and side_map.get((rn, vic)) == side_map.get((rn, sid)):
                    teammates_flashed += 1
                else:
                    enemies_flashed += 1
                    enemy_blind_sec += dur

        smokes_thrown = flashes_thrown = hes_thrown = molotovs_thrown = 0
        if not grens.empty and {"user_steamid", "grenade_type"}.issubset(grens.columns):
            pg = grens[grens["user_steamid"].astype(str) == sid]
            counts = pg["grenade_type"].value_counts().to_dict()
            smokes_thrown = int(counts.get("smoke", 0))
            flashes_thrown = int(counts.get("flash", 0))
            hes_thrown = int(counts.get("he", 0))
            molotovs_thrown = int(counts.get("molotov", 0))

        util_dmg = he_dmg + molo_dmg
        rp = max(rounds_played, 1)
        rows.append(
            {
                "match_id": match.match_id,
                "steamid": sid,
                "name": name,
                "rounds_played": rounds_played,
                "he_damage": round(he_dmg, 1),
                "molotov_damage": round(molo_dmg, 1),
                "utility_damage": round(util_dmg, 1),
                "utility_dmg_per_round": round(util_dmg / rp, 2),
                "flash_assists": flash_assists,
                "enemies_flashed": enemies_flashed,
                "avg_enemy_blind_sec": round(enemy_blind_sec / max(enemies_flashed, 1), 2),
                "teammates_flashed": teammates_flashed,
                "self_flashes": self_flashes,
                "smokes_thrown": smokes_thrown,
                "flashes_thrown": flashes_thrown,
                "hes_thrown": hes_thrown,
                "molotovs_thrown": molotovs_thrown,
                "wasted_util_rounds": wasted_util_rounds,
                "wasted_util_pct": round(wasted_util_rounds / rp * 100.0, 1),
            }
        )

    return pd.DataFrame(rows)
