"""End-to-end tests for ingestion, resources, roles, mechanics, NN WPA training, DuckDB store, and FastAPI."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import zstandard as zstd

from cs2_rating.dashboard.app import create_app
from cs2_rating.dashboard.exporter import export_standalone_html
from cs2_rating.ingest.faceit import decompress_demo_stream, fetch_faceit_demos
from cs2_rating.ingest.hf_archive import select_balanced_pro_demos
from cs2_rating.ingest.schema import MatchData, load_match_from_dir
from cs2_rating.nn.dataset import extract_round_sequences, load_training_dataset, save_training_dataset
from cs2_rating.nn.rating import HybridRatingEngine
from cs2_rating.nn.train import train_wpa_model
from cs2_rating.pipeline import analyze_match
from cs2_rating.storage.store import RatingStore


def _build_synthetic_match(match_id: str = "synth_mirage_01", n_rounds: int = 8) -> MatchData:
    """Create a realistic 5v5 multi-round synthetic CS2 MatchData fixture."""
    ct_players = [(f"7656119800000000{i}", f"CT_{i}") for i in range(5)]
    t_players = [(f"7656119800000001{i}", f"T_{i}") for i in range(5)]

    state_rows = []
    input_rows = []
    kill_rows = []
    dmg_rows = []
    round_rows = []
    bomb_rows = []
    gren_rows = []
    wf_rows = []

    rng = np.random.default_rng(123)
    tick_cursor = 100

    for r in range(1, n_rounds + 1):
        start_tick = tick_cursor
        fe_tick = start_tick + 128
        end_tick = fe_tick + 64 * 24  # 24s live round
        winner = "CT" if r % 2 == 1 else "T"

        round_rows.append({"round": r, "tick": end_tick, "winner": winner, "reason": "t_killed" if winner == "CT" else "bomb_exploded"})

        # Simulate ticks every 16 ticks
        alive_until = {}
        for idx, (sid, _) in enumerate(ct_players + t_players):
            alive_until[sid] = end_tick + 1

        # Opening kill at fe + 64*4, trade kill at fe + 64*6
        t_entry_sid, t_entry_name = t_players[0]
        ct_anchor_sid, ct_anchor_name = ct_players[0]
        t_trader_sid, t_trader_name = t_players[1]

        k1_tick = fe_tick + 64 * 4
        k2_tick = fe_tick + 64 * 6
        alive_until[t_entry_sid] = k1_tick
        alive_until[ct_anchor_sid] = k2_tick

        kill_rows.append({
            "tick": k1_tick, "attacker_steamid": ct_anchor_sid, "attacker_name": ct_anchor_name,
            "user_steamid": t_entry_sid, "user_name": t_entry_name, "assister_steamid": None,
            "assistedflash": False, "headshot": True, "weapon": "m4a1_silencer",
        })
        dmg_rows.append({
            "tick": k1_tick - 16, "attacker_steamid": ct_anchor_sid, "attacker_name": ct_anchor_name,
            "user_steamid": t_entry_sid, "user_name": t_entry_name, "dmg_health": 100, "weapon": "m4a1_silencer",
        })
        kill_rows.append({
            "tick": k2_tick, "attacker_steamid": t_trader_sid, "attacker_name": t_trader_name,
            "user_steamid": ct_anchor_sid, "user_name": ct_anchor_name, "assister_steamid": t_players[2][0],
            "assistedflash": True, "headshot": True, "weapon": "ak47",
        })
        dmg_rows.append({
            "tick": k2_tick - 16, "attacker_steamid": t_trader_sid, "attacker_name": t_trader_name,
            "user_steamid": ct_anchor_sid, "user_name": ct_anchor_name, "dmg_health": 100, "weapon": "ak47",
        })
        gren_rows.append({
            "tick": fe_tick + 64 * 3, "user_steamid": t_players[2][0], "user_name": t_players[2][1],
            "x": -500.0, "y": -1800.0, "z": -100.0, "grenade_type": "flash", "event_name": "flashbang_detonate",
        })

        if winner == "T":
            plant_tick = fe_tick + 64 * 12
            bomb_rows.append({"tick": plant_tick, "site": "A", "user_steamid": t_trader_sid, "user_name": t_trader_name})
            # Eliminate remaining CTs
            for k_idx, (csid, cname) in enumerate(ct_players[1:], start=1):
                kt = plant_tick + 64 * k_idx
                alive_until[csid] = kt
                kill_rows.append({
                    "tick": kt, "attacker_steamid": t_trader_sid, "attacker_name": t_trader_name,
                    "user_steamid": csid, "user_name": cname, "assister_steamid": None,
                    "assistedflash": False, "headshot": False, "weapon": "ak47",
                })
        else:
            for k_idx, (tsid, tname) in enumerate(t_players[1:], start=1):
                kt = fe_tick + 64 * (8 + k_idx)
                alive_until[tsid] = kt
                kill_rows.append({
                    "tick": kt, "attacker_steamid": ct_players[1][0], "attacker_name": ct_players[1][1],
                    "user_steamid": tsid, "user_name": tname, "assister_steamid": None,
                    "assistedflash": False, "headshot": True, "weapon": "awp",
                })

        # Shots fired for counter-strafe checks
        wf_rows.append({"tick": k1_tick, "user_steamid": ct_anchor_sid, "weapon": "m4a1_silencer"})
        wf_rows.append({"tick": k2_tick, "user_steamid": t_trader_sid, "weapon": "ak47"})

        equip_val = 850 if r == 1 else (1100 if r == 2 else 4600)
        for tick in range(start_tick, end_tick + 1, 16):
            for idx, (sid, name) in enumerate(ct_players + t_players):
                side = "CT" if idx < 5 else "T"
                team_num = 3 if side == "CT" else 2
                alive = tick < alive_until[sid]
                weapon = "awp" if (side == "CT" and idx == 1 and r >= 3) else ("ak47" if side == "T" and r >= 3 else "m4a1_silencer")
                if r == 1:
                    weapon = "usp_silencer" if side == "CT" else "glock"
                x_base = -450.0 if (side == "CT" and idx == 0) else (-1050.0 if idx % 5 == 2 else -1950.0)
                y_base = -1950.0 if (side == "CT" and idx == 0) else (-650.0 if idx % 5 == 2 else 450.0)
                vx = 20.0 if tick in (k1_tick, k2_tick) else float(rng.uniform(-120, 120))
                state_rows.append({
                    "tick": tick, "steamid": sid, "name": name, "team_name": side, "team_num": team_num,
                    "X": x_base + float(rng.normal(0, 35)), "Y": y_base + float(rng.normal(0, 35)), "Z": -120.0,
                    "pitch": 1.5, "yaw": 90.0, "velocity_X": vx, "velocity_Y": 10.0, "velocity_Z": 0.0,
                    "health": 100 if alive else 0, "armor_value": 100, "is_alive": alive,
                    "is_scoped": False, "is_walking": False, "is_ducking": False, "is_airborne": False,
                    "in_buy_zone": tick < fe_tick, "in_bomb_zone": False, "has_defuser": side == "CT", "has_helmet": r >= 3,
                    "active_weapon_name": weapon, "active_weapon_ammo": 25, "total_ammo_left": 90,
                    "current_equip_value": equip_val, "cash_spent_this_round": equip_val, "balance": 2400,
                    "kills_total": 0, "deaths_total": 0,
                })
                input_rows.append({
                    "tick": tick, "steamid": sid, "name": name, "X": x_base, "Y": y_base, "Z": -120.0,
                    "pitch": 1.5, "yaw": 90.0, "buttons": 1 if tick in (k1_tick, k2_tick) else 0,
                    "FIRE": tick in (k1_tick, k2_tick),
                })

        tick_cursor = end_tick + 64

    return MatchData(
        match_id=match_id,
        map_name="de_mirage",
        source="synthetic",
        player_states=pd.DataFrame(state_rows),
        player_inputs=pd.DataFrame(input_rows),
        kills=pd.DataFrame(kill_rows),
        damage=pd.DataFrame(dmg_rows),
        round_events=pd.DataFrame(round_rows),
        bomb_events=pd.DataFrame(bomb_rows),
        grenade_events=pd.DataFrame(gren_rows),
        weapon_fire=pd.DataFrame(wf_rows),
    )


def test_full_pipeline_nn_store_and_api(tmp_path: Path) -> None:
    m1 = _build_synthetic_match("synth_01", n_rounds=4)
    m2 = _build_synthetic_match("synth_02", n_rounds=4)

    # 1. Extract sequences & train PyTorch WPA NN
    samples = extract_round_sequences(m1) + extract_round_sequences(m2)
    assert len(samples) == 8
    ckpt_path = tmp_path / "wpa_test.pt"
    train_metrics = train_wpa_model(samples, output_path=ckpt_path, epochs=4, batch_size=4, device="cpu")
    assert ckpt_path.exists()
    assert train_metrics["num_train_rounds"] >= 5

    # 2. Analyze matches with trained NN
    engine = HybridRatingEngine(checkpoint_path=ckpt_path, device="cpu")
    assert engine.model_loaded is True
    res1 = analyze_match(m1, engine=engine)
    res2 = analyze_match(m2, engine=engine)

    assert len(res1.rounds) == 4
    assert len(res1.player_summaries) == 10
    assert not res1.team_economy.empty
    assert not res1.role_summary.empty
    assert len(res1.win_prob_curves) == 4

    # Check roles & economy tiers populated
    t_roles = {p["roles"]["primary_t_role"] for p in res1.player_summaries}
    ct_roles = {p["roles"]["primary_ct_role"] for p in res1.player_summaries}
    assert any(r != "UNKNOWN" for r in t_roles)
    assert any(r != "UNKNOWN" for r in ct_roles)
    assert set(res1.team_economy["buy_tier"].unique()) >= {"PISTOL", "ECO", "FULL_BUY"}

    # 3. Persist to DuckDB and query multi-demo career
    db_path = tmp_path / "test.duckdb"
    store = RatingStore(db_path=db_path)
    store.save_analysis(res1)
    store.save_analysis(res2)

    career = store.get_player_career("T_1")
    assert career is not None
    assert career["matches_played"] == 2
    assert career["rounds_played"] == 8
    assert 0.0 <= career["overall_rating_100"] <= 100.0
    assert len(career["coaching"]["drills"]) >= 1
    assert len(career["buy_tier_breakdown"]) >= 2

    # 4. FastAPI dashboard endpoints (direct route handler + JSON round-trip check)
    app = create_app(db_path=db_path, model_path=ckpt_path)
    routes = {getattr(r, "path", None): getattr(r, "endpoint", None) for r in app.routes}

    ov_payload = json.loads(json.dumps(routes["/api/overview"]()))
    assert len(ov_payload["matches"]) == 2
    assert len(ov_payload["players"]) == 10

    pl_payload = json.loads(json.dumps(routes["/api/players/{player_id}"](career["steamid"])))
    assert pl_payload["name"] == "T_1"
    assert pl_payload["active_map"] == "all"
    assert len(pl_payload["per_map_breakdown"]) == 1
    assert pl_payload["per_map_breakdown"][0]["map_name"] == "de_mirage"
    assert "swings" in pl_payload and "duel_swing_pct" in pl_payload["recent_rounds"][0]
    assert "T" in pl_payload["side_splits"]
    ct_payload = json.loads(json.dumps(routes["/api/players/{player_id}"]("CT_0")))
    assert "CT" in ct_payload["side_splits"]
    assert len(pl_payload["weapon_stats"]) >= 1

    pl_map_payload = json.loads(json.dumps(routes["/api/players/{player_id}"](career["steamid"], map="de_mirage")))
    assert pl_map_payload["active_map"] == "de_mirage"
    assert pl_map_payload["matches_played"] == 2

    # 5. FACEIT Season API stats persistence + Standalone HTML export
    saved_cnt = store.save_faceit_stats(
        career["steamid"],
        [
            {
                "steamid": career["steamid"],
                "match_id": "1-fake-season-01",
                "player_id": "p-1",
                "nickname": "T_1",
                "finished_at": 1796000000,
                "date": "2026-12-01",
                "map_name": "de_mirage",
                "score": "13 / 9",
                "rounds": 22,
                "won": True,
                "kills": 20,
                "deaths": 12,
                "assists": 4,
                "headshots": 10,
                "headshots_pct": 50.0,
                "damage": 2100.0,
                "adr": 95.5,
                "kd_ratio": 1.67,
                "mvps": 3,
                "k2": 4,
                "k3": 1,
                "k4": 0,
                "k5": 0,
                "first_kills": 4,
                "entry_count": 6,
                "entry_wins": 4,
                "utility_damage": 140.0,
                "enemies_flashed": 8,
                "flashes_thrown": 10,
                "flash_successes": 5,
                "c1v1_att": 1,
                "c1v1_win": 1,
                "c1v2_att": 0,
                "c1v2_win": 0,
                "clutch_kills": 1,
                "sniper_kills": 0,
                "pistol_kills": 3,
                "faceit_elo": 1450,
                "skill_level": 7,
            }
        ],
    )
    assert saved_cnt == 1
    pl_with_season = json.loads(json.dumps(routes["/api/players/{player_id}"](career["steamid"])))
    assert pl_with_season["faceit_season"]["overall"]["matches"] == 1

    html_out = tmp_path / "report.html"
    export_standalone_html(html_out, default_player="T_1", db_path=db_path)
    html_text = html_out.read_text(encoding="utf-8")
    assert "window.__CS2_STATIC_DATA__" in html_text
    assert "de_mirage" in html_text

    mt_payload = json.loads(json.dumps(routes["/api/matches/{match_id}"]("synth_01")))
    assert len(mt_payload["rounds"]) == 4


def test_cs2_demo_to_dataset_dir_loader(tmp_path: Path) -> None:
    """Verify loading a cs2-demo-to-dataset structured directory without optional extended tables."""
    m = _build_synthetic_match("compat_01", n_rounds=4)
    mdir = tmp_path / "compat_01"
    sdir = mdir / "structured"
    sdir.mkdir(parents=True)
    m.player_states.to_parquet(sdir / "player_states.parquet", index=False)
    m.player_inputs.to_parquet(sdir / "player_inputs.parquet", index=False)
    m.kills.to_parquet(sdir / "kill_events.parquet", index=False)
    m.damage.to_parquet(sdir / "damage_events.parquet", index=False)
    m.round_events.to_parquet(sdir / "round_events.parquet", index=False)
    m.bomb_events.to_parquet(sdir / "bomb_events.parquet", index=False)
    (mdir / "metadata.json").write_text(json.dumps({"demo_file": "compat_01.dem", "num_rounds": 4}), encoding="utf-8")

    loaded = load_match_from_dir(mdir)
    res = analyze_match(loaded, engine=HybridRatingEngine(checkpoint_path=None))
    assert len(res.rounds) == 4
    assert len(res.player_summaries) == 10


def test_faceit_auto_grab_and_decompression(tmp_path: Path, monkeypatch) -> None:
    """Verify FACEIT history lookup, signed URL resolution, and .zst/.gz decompression."""
    fake_dem_bytes = b"PBDEMS2\x00" + b"CS2DEMO_PAYLOAD" * 50

    # Test .zst and .gz decompression helpers directly
    zst_src = tmp_path / "sample.dem.zst"
    zst_src.write_bytes(zstd.ZstdCompressor().compress(fake_dem_bytes))
    dem_out_zst = decompress_demo_stream(zst_src, tmp_path / "out_zst.dem")
    assert dem_out_zst.read_bytes() == fake_dem_bytes

    gz_src = tmp_path / "sample.dem.gz"
    with gzip.open(gz_src, "wb") as gf:
        gf.write(fake_dem_bytes)
    dem_out_gz = decompress_demo_stream(gz_src, tmp_path / "out_gz.dem")
    assert dem_out_gz.read_bytes() == fake_dem_bytes

    # Mock FACEIT HTTP API + signed download stream
    class FakeResp:
        def __init__(self, status_code=200, json_data=None, raw_bytes=b""):
            self.status_code = status_code
            self.ok = 200 <= status_code < 300
            self._json = json_data or {}
            self._raw = raw_bytes
            self.text = json.dumps(self._json)

        def json(self):
            return self._json

        def iter_content(self, chunk_size=1024):
            yield self._raw

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    compressed_payload = zstd.ZstdCompressor().compress(fake_dem_bytes)

    def fake_session_get(self, url, params=None, timeout=30.0):
        if url.endswith("/players"):
            return FakeResp(200, {"player_id": "p-123", "nickname": "s1mple_test"})
        if url.endswith("/history"):
            return FakeResp(200, {"items": [{"match_id": "1-faceit-match-01"}]})
        if url.endswith("/matches/1-faceit-match-01"):
            return FakeResp(200, {"demo_url": ["https://demos-us-central.faceit-cdn.net/cs2/1-faceit-match-01.dem.zst"]})
        return FakeResp(404, {})

    def fake_session_post(self, url, json=None, timeout=30.0):
        return FakeResp(200, {"payload": {"download_url": "https://signed.faceit-cdn.net/demo.dem.zst"}})

    def fake_requests_get(url, stream=True, timeout=120.0):
        assert "signed.faceit-cdn.net" in url
        return FakeResp(200, raw_bytes=compressed_payload)

    import requests as req_mod
    monkeypatch.setattr(req_mod.Session, "get", fake_session_get)
    monkeypatch.setattr(req_mod.Session, "post", fake_session_post)
    monkeypatch.setattr(req_mod, "get", fake_requests_get)

    res = fetch_faceit_demos(
        player="s1mple_test",
        max_matches=5,
        output_dir=tmp_path / "faceit_demos",
        api_key="dummy-faceit-key",
    )
    assert res["nickname"] == "s1mple_test"
    assert len(res["downloaded_paths"]) == 1
    assert res["downloaded_paths"][0].read_bytes() == fake_dem_bytes


def test_pro_balanced_selection_and_match_grouped_training(tmp_path: Path) -> None:
    entries = [
        ("repo_a", "a/m1-dust2.dem", "dust2"),
        ("repo_a", "a/m2-dust2.dem", "dust2"),
        ("repo_a", "a/m3-nuke.dem", "nuke"),
        ("repo_a", "a/m4-mirage.dem", "mirage"),
        ("repo_b", "b/m5-train.dem", "train"),
    ]
    picked = select_balanced_pro_demos(entries, max_matches=4)
    assert len(picked) == 4
    assert {item[2] for item in picked} == {"dust2", "nuke", "mirage", "train"}

    samples = []
    for i in range(6):
        samples.extend(extract_round_sequences(_build_synthetic_match(f"grp_{i:02d}", n_rounds=4)))

    npz_path = save_training_dataset(samples, tmp_path / "seqs.npz")
    loaded = load_training_dataset(npz_path)
    assert len(loaded) == len(samples)
    assert loaded[0].match_id == "grp_00"
    assert loaded[0].features.shape[1] == samples[0].features.shape[1]

    metrics = train_wpa_model(loaded, output_path=tmp_path / "grp_wpa.pt", epochs=3, batch_size=8, device="cpu")
    assert metrics["split_mode"] == "match_grouped"
    assert metrics["num_matches"] == 6


def test_bundled_weights_and_ui_endpoints(tmp_path: Path, monkeypatch) -> None:
    import pytest
    from fastapi import HTTPException
    import cs2_rating.config as cfg

    # Bundled weights resolve automatically when DEFAULT_MODEL_PATH does not exist
    assert cfg.BUNDLED_MODEL_PATH.exists()
    missing_default = tmp_path / "models" / "wpa_model.pt"
    monkeypatch.setattr(cfg, "DEFAULT_MODEL_PATH", missing_default)
    resolved = cfg.resolve_model_path(missing_default)
    assert resolved == cfg.BUNDLED_MODEL_PATH and resolved.exists()
    assert cfg.resolve_model_path(None) is None

    db_path = tmp_path / "ui_test.duckdb"
    raw_dir = tmp_path / "raw_demos"
    parsed_dir = tmp_path / "parsed"
    app = create_app(
        db_path=db_path,
        model_path=cfg.BUNDLED_MODEL_PATH,
        raw_demos_dir=raw_dir,
        parsed_dir=parsed_dir,
        data_dir=tmp_path,
    )
    routes = {getattr(r, "path", None): getattr(r, "endpoint", None) for r in app.routes}

    ov = json.loads(json.dumps(routes["/api/overview"]()))
    assert ov["nn_checkpoint_exists"] is True
    assert ov["players"] == []
    assert ov["matches"] == []

    def _run_coro(coro):
        while True:
            try:
                coro.send(None)
            except StopIteration as stop:
                return stop.value

    class FakeUploadRequest:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        async def stream(self):
            if self._payload:
                yield self._payload

    # Non-demo extension & empty upload rejected cleanly with 400
    with pytest.raises(HTTPException) as exc_info:
        _run_coro(routes["/api/upload-demo"](FakeUploadRequest(b"abc"), filename="notes.txt"))
    assert exc_info.value.status_code == 400

    with pytest.raises(HTTPException) as empty_exc:
        _run_coro(routes["/api/upload-demo"](FakeUploadRequest(b""), filename="empty.dem"))
    assert empty_exc.value.status_code == 400

    # Export HTML works cleanly even when DB has 0 matches
    resp = routes["/api/export-html"](player=None)
    assert Path(resp.path).exists()

    import cs2_rating.cli as cli_mod
    assert cli_mod.app is not None
