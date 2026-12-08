"""Actionable coaching diagnostics, leak detection, mistake logs, and targeted practice drills."""

from __future__ import annotations

from typing import Any


def build_coaching_report(
    player_summary: dict[str, Any],
    round_details: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Generate structured coaching insights, priority leaks, and drills for a player."""
    strengths: list[dict[str, str]] = []
    leaks: list[dict[str, str]] = []
    drills: list[dict[str, str]] = []

    pillars = player_summary.get("pillars", {})
    mech = player_summary.get("mechanics", {})
    combat = player_summary.get("combat", {})
    util = player_summary.get("utility", {})
    econ = player_summary.get("economy", {})
    roles = player_summary.get("roles", {})

    # 1. Counter-strafing & mechanics
    cs_pct = float(mech.get("counter_strafe_pct", 0.0))
    hs_pct = float(mech.get("headshot_pct", 0.0))
    if cs_pct >= 78.0:
        strengths.append({
            "category": "Mechanics",
            "title": "Crisp Counter-Strafing",
            "detail": f"{cs_pct:.1f}% of precision shots were fired below accurate movement speed.",
        })
    elif cs_pct > 0 and cs_pct < 65.0:
        leaks.append({
            "category": "Mechanics",
            "severity": "HIGH",
            "title": "Moving While Shooting",
            "detail": f"Only {cs_pct:.1f}% of precision shots were properly counter-strafed (target ≥ 75%).",
        })
        drills.append({
            "focus": "Counter-Strafing",
            "drill": "10 min in Refrag/Aim Botz strafing A-D and firing only on velocity zero-crossing; bind cl_showpos 1 or telemetry overlay.",
        })

    if hs_pct >= 52.0:
        strengths.append({
            "category": "Mechanics",
            "title": "Strong Headshot Conversion",
            "detail": f"Headshot rate is {hs_pct:.1f}%, showing strong crosshair placement.",
        })
    elif hs_pct > 0 and hs_pct < 36.0 and roles.get("primary_t_role") != "T_AWPER":
        leaks.append({
            "category": "Mechanics",
            "severity": "MEDIUM",
            "title": "Low Headshot Percentage",
            "detail": f"Headshot rate is {hs_pct:.1f}%. Body-level crosshair placement increases TTK.",
        })
        drills.append({
            "focus": "Crosshair Placement",
            "drill": "Play 15 min of Headshot-Only Deathmatch or Prefire maps focusing on head-height pre-aims on common angles.",
        })

    # 2. Trading & Positioning
    untraded_pct = float(combat.get("untraded_death_pct", 0.0))
    kast_pct = float(combat.get("kast_pct", 0.0))
    open_win = float(combat.get("opening_duel_win_pct", 0.0))
    if kast_pct >= 74.0:
        strengths.append({
            "category": "Impact & Consistency",
            "title": "High KAST Presence",
            "detail": f"Contributing in {kast_pct:.1f}% of rounds via kills, assists, survival, or being traded.",
        })
    if untraded_pct >= 62.0:
        leaks.append({
            "category": "Positioning & Spacing",
            "severity": "HIGH",
            "title": "Too Many Untraded Deaths",
            "detail": f"{untraded_pct:.1f}% of your deaths went untraded within 5 seconds—indicating isolated peeks or mistimed pushes.",
        })
        drills.append({
            "focus": "Trade Spacing",
            "drill": "Before peeking on T-side or pushing CT choke points, check radar for a teammate within 450-700 units to guarantee the refrag.",
        })
    if open_win >= 56.0 and (combat.get("opening_kills", 0) + combat.get("opening_deaths", 0)) >= 4:
        strengths.append({
            "category": "Opening Duels",
            "title": "Positive Entry Impact",
            "detail": f"Winning {open_win:.1f}% of opening engagements.",
        })
    elif open_win > 0 and open_win < 42.0 and (combat.get("opening_kills", 0) + combat.get("opening_deaths", 0)) >= 4:
        leaks.append({
            "category": "Opening Duels",
            "severity": "MEDIUM",
            "title": "Negative Opening Duel Ratio",
            "detail": f"Winning only {open_win:.1f}% of opening duels—dry peeking into advantaged angles hurts team round win probability.",
        })

    # 3. Economy & Resource Management
    dmg_per_1k = float(econ.get("dmg_per_1k_equip", 0.0))
    eco_errors = int(econ.get("eco_discipline_errors", 0))
    if dmg_per_1k >= 22.0:
        strengths.append({
            "category": "Economy ROI",
            "title": "High Resource Efficiency",
            "detail": f"Dealing {dmg_per_1k:.1f} damage per $1,000 equipment value invested.",
        })
    if eco_errors > 0:
        leaks.append({
            "category": "Economy",
            "severity": "MEDIUM",
            "title": "Solo Buying on Team Eco",
            "detail": f"Detected {eco_errors} round(s) where you spent ≥$2,200 while your team was on an Eco.",
        })
        drills.append({
            "focus": "Buy Discipline",
            "drill": "Sync buys during freeze time around team's lowest-cash player threshold so full-buy rifles + utility align together.",
        })

    # 4. Utility
    util_dpr = float(util.get("utility_dmg_per_round", 0.0))
    wasted_pct = float(util.get("wasted_util_pct", 0.0))
    team_flashes = int(util.get("teammates_flashed", 0))
    if util_dpr >= 7.0 or int(util.get("flash_assists", 0)) >= 2:
        strengths.append({
            "category": "Utility",
            "title": "Impactful Utility Usage",
            "detail": f"{util_dpr:.1f} utility ADR and {int(util.get('flash_assists', 0))} flash assists.",
        })
    if wasted_pct >= 30.0:
        leaks.append({
            "category": "Utility",
            "severity": "MEDIUM",
            "title": "Dying With Unspent Utility",
            "detail": f"In {wasted_pct:.1f}% of rounds you died with substantial utility unused.",
        })
        drills.append({
            "focus": "Early-Round Utility",
            "drill": "Spend 15 min on Yprac/Refrag Utility maps locking 2 default smokes and 2 pop-flashes per map side.",
        })
    if team_flashes >= 4:
        leaks.append({
            "category": "Utility",
            "severity": "LOW",
            "title": "Teammate Flash Bleed",
            "detail": f"Flashed teammates {team_flashes} times; throw behind teammates' sightlines or call flashes earlier.",
        })

    # 5. Neural WPA, Duel Swings & Side Splits
    avg_wpa = float(player_summary.get("avg_wpa_pct", 0.0))
    swings = player_summary.get("swings", {})
    avg_duel_sw = float(swings.get("avg_duel_swing_pct", 0.0))
    adv_deaths = int(swings.get("advantage_deaths", 0))
    underdog_wins = int(swings.get("underdog_duels_won", 0))

    if avg_wpa >= 2.0 or avg_duel_sw >= 1.5:
        strengths.append({
            "category": "Round & Duel Swings",
            "title": "High-Leverage Duel & Round Impact",
            "detail": f"Generating {avg_wpa:+.2f}% round swing and {avg_duel_sw:+.2f}% duel swing per round ({underdog_wins} underdog duel win(s)).",
        })
    elif avg_wpa < -2.0:
        leaks.append({
            "category": "Round & Duel Swings",
            "severity": "HIGH",
            "title": "Negative Round Swing Impact",
            "detail": f"Net {avg_wpa:.2f}% average Round Swing per round ({avg_duel_sw:+.2f}% duel swing)—early low-trade deaths are swinging winnable rounds.",
        })

    if adv_deaths >= 4:
        leaks.append({
            "category": "Decision Making",
            "severity": "MEDIUM",
            "title": "Dying in Advantaged Situations",
            "detail": f"Died {adv_deaths} times while your team held >60% win probability—avoid solo ego-peeks with man advantage.",
        })

    # Extract worst round mistakes from round_details (biggest negative WPA swings or errors)
    mistake_rounds: list[dict[str, Any]] = []
    if round_details:
        sorted_rounds = sorted(round_details, key=lambda r: float(r.get("wpa_delta_pct", 0.0)))
        for r in sorted_rounds[:5]:
            reasons = []
            if r.get("untraded_death"):
                reasons.append("Untraded death")
            if r.get("opening_death"):
                reasons.append("Lost opening duel")
            if r.get("wasted_util_flag"):
                reasons.append("Died with unspent utility")
            if r.get("eco_discipline_error"):
                reasons.append("Forced on team eco")
            if float(r.get("wpa_delta_pct", 0.0)) < -8.0:
                reasons.append(f"Large WPA drop ({r['wpa_delta_pct']:+.1f}%)")
            if reasons:
                mistake_rounds.append({
                    "match_id": r.get("match_id"),
                    "round_num": r.get("round_num"),
                    "side": r.get("side"),
                    "role": r.get("role"),
                    "buy_tier": r.get("buy_tier"),
                    "wpa_delta_pct": round(float(r.get("wpa_delta_pct", 0.0)), 1),
                    "reasons": reasons,
                })

    if not drills:
        drills.append({
            "focus": "Consistency Maintenance",
            "drill": "Keep your current warmup routine; review your 3 lowest-WPA rounds weekly to sharpen late-round decision making.",
        })

    return {
        "strengths": strengths[:5],
        "leaks": leaks[:5],
        "drills": drills[:4],
        "worst_rounds": mistake_rounds,
        "pillar_snapshot": pillars,
    }
