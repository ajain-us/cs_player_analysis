"""FACEIT Data API v4 + Downloads API client for auto-grabbing and decompressing CS2 .dem files."""

from __future__ import annotations

import datetime
import gzip
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import requests
import zstandard as zstd

from ..config import RAW_DEMOS_DIR

FACEIT_DATA_BASE = "https://open.faceit.com/data/v4"
FACEIT_DOWNLOAD_API = "https://open.faceit.com/download/v2/demos/download"

ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
GZIP_MAGIC = b"\x1f\x8b"


class FaceitError(RuntimeError):
    """Raised when FACEIT API authentication, lookup, or demo download fails."""


class FaceitClient:
    """Client for FACEIT Data API v4 and signed CS2 demo downloads."""

    def __init__(self, api_key: str | None = None, timeout_sec: float = 30.0) -> None:
        key = (api_key or os.environ.get("FACEIT_API_KEY") or "").strip()
        if not key:
            raise FaceitError(
                "FACEIT API key is required. Pass --api-key or set the FACEIT_API_KEY environment variable."
            )
        self.api_key = key
        self.timeout_sec = timeout_sec
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {self.api_key}", "Accept": "application/json"})

    def _get_json(self, url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        resp = self.session.get(url, params=params, timeout=self.timeout_sec)
        if resp.status_code == 401 or resp.status_code == 403:
            raise FaceitError(f"FACEIT API authentication failed ({resp.status_code}): check your API key.")
        if resp.status_code == 404:
            raise FaceitError(f"FACEIT resource not found: {url}")
        if not resp.ok:
            raise FaceitError(f"FACEIT API error {resp.status_code}: {resp.text[:300]}")
        return resp.json()

    def resolve_player(self, identifier: str) -> dict[str, Any]:
        """Look up a FACEIT player by nickname or 17-digit SteamID64."""
        ident = identifier.strip()
        if ident.isdigit() and len(ident) == 17:
            return self._get_json(f"{FACEIT_DATA_BASE}/players", params={"game": "cs2", "game_player_id": ident})
        return self._get_json(f"{FACEIT_DATA_BASE}/players", params={"nickname": ident})

    def get_player_history(self, player_id: str, max_matches: int = 10, offset: int = 0) -> list[dict[str, Any]]:
        """Fetch recent CS2 match history items for a FACEIT player_id."""
        items: list[dict[str, Any]] = []
        cur_offset = offset
        while len(items) < max_matches:
            batch_limit = min(100, max_matches - len(items))
            data = self._get_json(
                f"{FACEIT_DATA_BASE}/players/{player_id}/history",
                params={"game": "cs2", "offset": cur_offset, "limit": batch_limit},
            )
            batch = data.get("items") or []
            if not batch:
                break
            items.extend(batch)
            if len(batch) < batch_limit:
                break
            cur_offset += len(batch)
        return items[:max_matches]

    def get_match_details(self, match_id: str) -> dict[str, Any]:
        """Fetch full match metadata including `demo_url`."""
        return self._get_json(f"{FACEIT_DATA_BASE}/matches/{match_id}")

    def get_signed_demo_url(self, resource_url: str) -> str:
        """Exchange a FACEIT private demo resource URL for a temporary signed download URL."""
        resp = self.session.post(
            FACEIT_DOWNLOAD_API,
            json={"resource_url": resource_url},
            timeout=self.timeout_sec,
        )
        if resp.ok:
            data = resp.json()
            payload = data.get("payload") or {}
            signed = payload.get("download_url") or data.get("download_url")
            if signed:
                return str(signed)
        if resp.status_code in (401, 403):
            raise FaceitError(
                f"FACEIT Downloads API rejected this key ({resp.status_code}: {resp.text[:200]}). "
                "Your Data API key works for player/match lookup, but automated demo downloads require "
                "FACEIT Downloads API scope approval on developers.faceit.com. "
                "You can still click 'Watch Demo' in the FACEIT matchroom and drop the downloaded .dem.zst/.dem into data/raw_demos/."
            )
        # Fallback: some public/legacy demo URLs work directly without signing
        return resource_url


def decompress_demo_stream(src_path: Path, dest_dem_path: Path) -> Path:
    """Detect compression (.zst, .gz, or raw .dem) by magic bytes and extract to dest_dem_path."""
    dest_dem_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = dest_dem_path.with_suffix(".dem.part")

    with open(src_path, "rb") as f:
        header = f.read(4)

    if header.startswith(ZSTD_MAGIC):
        dctx = zstd.ZstdDecompressor()
        with open(src_path, "rb") as fin, open(tmp_out, "wb") as fout:
            dctx.copy_stream(fin, fout)
    elif header[:2] == GZIP_MAGIC:
        with gzip.open(src_path, "rb") as fin, open(tmp_out, "wb") as fout:
            shutil.copyfileobj(fin, fout, length=1024 * 1024)
    else:
        shutil.copyfile(src_path, tmp_out)

    tmp_out.replace(dest_dem_path)
    return dest_dem_path


def download_demo_file(download_url: str, dest_dem_path: Path, timeout_sec: float = 120.0) -> Path:
    """Stream-download a FACEIT demo (.dem.zst / .dem.gz / .dem) and decompress to a .dem file."""
    dest_dem_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_archive = dest_dem_path.with_suffix(".download.tmp")

    with requests.get(download_url, stream=True, timeout=timeout_sec) as resp:
        if not resp.ok:
            raise FaceitError(f"Failed to download demo ({resp.status_code}) from {download_url}")
        with open(tmp_archive, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

    try:
        decompress_demo_stream(tmp_archive, dest_dem_path)
    finally:
        if tmp_archive.exists():
            tmp_archive.unlink()
    return dest_dem_path


def fetch_faceit_demos(
    player: str,
    max_matches: int = 10,
    output_dir: str | Path = RAW_DEMOS_DIR / "faceit",
    api_key: str | None = None,
    skip_existing: bool = True,
) -> dict[str, Any]:
    """Auto-grab up to `max_matches` CS2 demos for a FACEIT player (nickname or SteamID64)."""
    client = FaceitClient(api_key=api_key)
    player_obj = client.resolve_player(player)
    player_id = str(player_obj["player_id"])
    nickname = str(player_obj.get("nickname") or player)

    history = client.get_player_history(player_id, max_matches=max_matches)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    downloaded: list[Path] = []
    skipped: list[str] = []
    unavailable: list[str] = []
    matchroom_urls: list[str] = []
    download_scope_error: str | None = None

    for item in history:
        match_id = str(item.get("match_id") or "")
        if not match_id:
            continue
        matchroom_urls.append(f"https://www.faceit.com/en/cs2/room/{match_id}")

        # Check if already downloaded (single-map or multi-map suffix)
        existing_matches = sorted(out_dir.glob(f"{match_id}*.dem"))
        if skip_existing and existing_matches:
            downloaded.extend(existing_matches)
            skipped.append(match_id)
            continue

        details = client.get_match_details(match_id)
        demo_urls = details.get("demo_url") or []
        if isinstance(demo_urls, str):
            demo_urls = [demo_urls]
        if not demo_urls:
            unavailable.append(match_id)
            continue

        for map_idx, res_url in enumerate(demo_urls, start=1):
            suffix = f"_map{map_idx}" if len(demo_urls) > 1 else ""
            dest = out_dir / f"{match_id}{suffix}.dem"
            if skip_existing and dest.exists():
                downloaded.append(dest)
                continue
            try:
                signed_url = client.get_signed_demo_url(str(res_url))
            except FaceitError as exc:
                download_scope_error = str(exc)
                break
            download_demo_file(signed_url, dest)
            downloaded.append(dest)

        if download_scope_error is not None:
            # Still finish collecting matchroom URLs for the remaining matches
            continue

    return {
        "player_id": player_id,
        "nickname": nickname,
        "matches_checked": len(history),
        "downloaded_paths": downloaded,
        "skipped_match_ids": skipped,
        "unavailable_match_ids": unavailable,
        "matchroom_urls": matchroom_urls,
        "download_scope_error": download_scope_error,
    }


def _to_int(val: Any, default: int = 0) -> int:
    try:
        return int(float(val)) if val is not None and str(val).strip() != "" else default
    except (TypeError, ValueError):
        return default


def _to_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val) if val is not None and str(val).strip() != "" else default
    except (TypeError, ValueError):
        return default


def fetch_faceit_season_stats(
    player: str,
    max_matches: int = 200,
    since_year: int | None = 2026,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Fetch official FACEIT Data API v4 match stats across up to `max_matches` CS2 matches."""
    client = FaceitClient(api_key=api_key)
    player_obj = client.resolve_player(player)
    player_id = str(player_obj["player_id"])
    nickname = str(player_obj.get("nickname") or player)
    cs2_info = (player_obj.get("games") or {}).get("cs2") or {}
    steamid = str(cs2_info.get("game_player_id") or player_obj.get("steam_id_64") or "")
    faceit_elo = _to_int(cs2_info.get("faceit_elo"))
    skill_level = _to_int(cs2_info.get("skill_level"))

    since_ts = (
        int(datetime.datetime(since_year, 1, 1, tzinfo=datetime.timezone.utc).timestamp())
        if since_year is not None
        else 0
    )

    history: list[dict[str, Any]] = []
    offset = 0
    while len(history) < max_matches:
        batch = client.get_player_history(player_id, max_matches=min(100, max_matches - len(history)), offset=offset)
        if not batch:
            break
        stop = False
        for item in batch:
            fin = _to_int(item.get("finished_at"))
            if since_ts and fin < since_ts:
                stop = True
                break
            history.append(item)
        if stop or len(batch) < 100:
            break
        offset += len(batch)

    # Also grab bulk stats summary for fallback fields
    bulk_map: dict[str, dict[str, Any]] = {}
    bulk_offset = 0
    while bulk_offset < max_matches:
        try:
            resp = client._get_json(
                f"{FACEIT_DATA_BASE}/players/{player_id}/games/cs2/stats",
                params={"limit": 100, "offset": bulk_offset},
            )
        except FaceitError:
            break
        items = resp.get("items") or []
        if not items:
            break
        for it in items:
            st = it.get("stats") or {}
            mid = str(st.get("Match Id") or "")
            if mid:
                bulk_map[mid] = st
        if len(items) < 100:
            break
        bulk_offset += len(items)

    def _fetch_one(item: dict[str, Any]) -> dict[str, Any] | None:
        mid = str(item.get("match_id") or "")
        if not mid:
            return None
        fin_ts = _to_int(item.get("finished_at"))
        dt_str = datetime.datetime.fromtimestamp(fin_ts, datetime.timezone.utc).strftime("%Y-%m-%d") if fin_ts else ""
        b_stats = bulk_map.get(mid, {})

        rnd_stats: dict[str, Any] = {}
        p_stats: dict[str, Any] = {}
        try:
            m_stats = client._get_json(f"{FACEIT_DATA_BASE}/matches/{mid}/stats")
            rounds_list = m_stats.get("rounds") or []
            if rounds_list:
                rnd = rounds_list[0]
                rnd_stats = rnd.get("round_stats") or {}
                for tm in rnd.get("teams") or []:
                    for pl in tm.get("players") or []:
                        if str(pl.get("player_id")) == player_id:
                            p_stats = pl.get("player_stats") or {}
                            break
        except FaceitError:
            pass

        merged = {**b_stats, **p_stats}
        if not merged:
            return None

        map_name = str(rnd_stats.get("Map") or merged.get("Map") or "unknown").strip().lower()
        score = str(rnd_stats.get("Score") or merged.get("Score") or "").strip()
        rounds_cnt = _to_int(rnd_stats.get("Rounds") or merged.get("Rounds"))
        if rounds_cnt <= 0 and "/" in score:
            parts = [p.strip() for p in score.split("/")]
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                rounds_cnt = int(parts[0]) + int(parts[1])

        return {
            "steamid": steamid,
            "match_id": mid,
            "player_id": player_id,
            "nickname": nickname,
            "finished_at": fin_ts,
            "date": dt_str,
            "map_name": map_name,
            "score": score,
            "rounds": max(1, rounds_cnt),
            "won": str(merged.get("Result") or "0") == "1",
            "kills": _to_int(merged.get("Kills")),
            "deaths": _to_int(merged.get("Deaths")),
            "assists": _to_int(merged.get("Assists")),
            "headshots": _to_int(merged.get("Headshots")),
            "headshots_pct": _to_float(merged.get("Headshots %")),
            "damage": _to_float(merged.get("Damage")),
            "adr": _to_float(merged.get("ADR")),
            "kd_ratio": _to_float(merged.get("K/D Ratio")),
            "mvps": _to_int(merged.get("MVPs")),
            "k2": _to_int(merged.get("Double Kills")),
            "k3": _to_int(merged.get("Triple Kills")),
            "k4": _to_int(merged.get("Quadro Kills")),
            "k5": _to_int(merged.get("Penta Kills")),
            "first_kills": _to_int(merged.get("First Kills")),
            "entry_count": _to_int(merged.get("Entry Count")),
            "entry_wins": _to_int(merged.get("Entry Wins")),
            "utility_damage": _to_float(merged.get("Utility Damage")),
            "enemies_flashed": _to_int(merged.get("Enemies Flashed")),
            "flashes_thrown": _to_int(merged.get("Flash Count")),
            "flash_successes": _to_int(merged.get("Flash Successes")),
            "c1v1_att": _to_int(merged.get("1v1Count")),
            "c1v1_win": _to_int(merged.get("1v1Wins")),
            "c1v2_att": _to_int(merged.get("1v2Count")),
            "c1v2_win": _to_int(merged.get("1v2Wins")),
            "clutch_kills": _to_int(merged.get("Clutch Kills")),
            "sniper_kills": _to_int(merged.get("Sniper Kills")),
            "pistol_kills": _to_int(merged.get("Pistol Kills")),
            "faceit_elo": faceit_elo,
            "skill_level": skill_level,
        }

    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for res in pool.map(_fetch_one, history):
            if res is not None:
                records.append(res)

    records.sort(key=lambda r: r["finished_at"], reverse=True)
    return {
        "player_id": player_id,
        "nickname": nickname,
        "steamid": steamid,
        "faceit_elo": faceit_elo,
        "skill_level": skill_level,
        "matches_fetched": len(records),
        "records": records,
    }
