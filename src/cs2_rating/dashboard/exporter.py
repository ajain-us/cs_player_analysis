"""Standalone self-contained HTML webpage generator embedding player/match/map data and radar PNGs."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any

from ..config import DB_PATH
from ..storage.store import RatingStore
from .app import STATIC_DIR, _sanitize_json


def export_standalone_html(
    output_path: str | Path,
    default_player: str | None = None,
    db_path: Path = DB_PATH,
) -> Path:
    """Export a self-contained interactive HTML dashboard file from DuckDB."""
    store = RatingStore(db_path=db_path)
    players_list = store.list_players()
    matches_list = store.list_matches()

    # Resolve default player steamid if provided by name or steamid
    default_sid = None
    if default_player:
        for p in players_list:
            if str(p["steamid"]) == default_player or str(p["name"]).lower() == default_player.lower():
                default_sid = str(p["steamid"])
                break

    # Include full career + per-map payloads for default player (or top 10 multi-match players) and match details
    target_players = [p for p in players_list if str(p["steamid"]) == default_sid] if default_sid else players_list[:10]
    if not target_players:
        target_players = players_list[:10]

    players_data: dict[str, dict[str, Any]] = {}
    referenced_match_ids: set[str] = set()
    referenced_maps: set[str] = set()

    for p in target_players:
        sid = str(p["steamid"])
        all_career = store.get_player_career(sid)
        if not all_career:
            continue
        by_map: dict[str, Any] = {"all": all_career}
        for mname in all_career.get("maps_played", []):
            scoped = store.get_player_career(sid, map_name=mname)
            if scoped:
                by_map[mname] = scoped
            referenced_maps.add(mname)
        for mh in all_career.get("match_history", []):
            referenced_match_ids.add(str(mh["match_id"]))
        players_data[sid] = by_map

    matches_data: dict[str, Any] = {}
    for m in matches_list:
        mid = str(m["match_id"])
        if not referenced_match_ids or mid in referenced_match_ids:
            detail = store.get_match(mid)
            if detail:
                matches_data[mid] = detail
                referenced_maps.add(str(detail.get("map_name") or ""))

    # Embed needed radar map PNGs as base64 data URIs
    map_images: dict[str, str] = {}
    maps_dir = STATIC_DIR / "maps"
    if maps_dir.is_dir():
        for png in maps_dir.glob("*.png"):
            if not referenced_maps or png.stem in referenced_maps:
                b64 = base64.b64encode(png.read_bytes()).decode("ascii")
                map_images[png.stem] = f"data:image/png;base64,{b64}"

    bundle = _sanitize_json(
        {
            "default_player": default_sid or (str(target_players[0]["steamid"]) if target_players else None),
            "overview": {
                "players": target_players if default_sid else players_list,
                "matches": [m for m in matches_list if str(m["match_id"]) in matches_data] or matches_list,
                "nn_checkpoint_exists": any(bool(m.get("nn_model_active")) for m in matches_list),
            },
            "players": players_data,
            "matches": matches_data,
            "map_images": map_images,
        }
    )

    html_tpl = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    css_text = (STATIC_DIR / "styles.css").read_text(encoding="utf-8")
    js_text = (STATIC_DIR / "app.js").read_text(encoding="utf-8")

    # Inline CSS, embedded JSON bundle (escaped for </script>), and JS
    safe_json = json.dumps(bundle).replace("</", "<\\/")
    inline_data_script = f"<script>window.__CS2_STATIC_DATA__ = {safe_json};</script>"
    html_out = re.sub(
        r'<link\s+rel="stylesheet"\s+href="/static/styles\.css(?:\?v=\d+)?"\s*/?>',
        lambda _: f"<style>\n{css_text}\n</style>",
        html_tpl,
    )
    html_out = re.sub(
        r'<script\s+src="/static/app\.js(?:\?v=\d+)?"></script>',
        lambda _: f"{inline_data_script}\n<script>\n{js_text}\n</script>",
        html_out,
    )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html_out, encoding="utf-8")
    return out
