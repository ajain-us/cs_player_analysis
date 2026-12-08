"""FastAPI backend serving player career analytics, match scoreboards, NN WPA curves, heatmaps, and demo ingestion."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..config import (
    ARCHIVE_DIR,
    DATA_DIR,
    DB_PATH,
    DEFAULT_MODEL_PATH,
    PARSED_DIR,
    PRO_ARCHIVE_DIR,
    RAW_DEMOS_DIR,
    resolve_model_path,
)
from ..ingest.demo_parser import parse_demo_directory, parse_demo_file
from ..ingest.faceit import FaceitError, fetch_faceit_demos
from ..ingest.schema import load_match_from_dir
from ..nn.dataset import extract_round_sequences, save_training_dataset
from ..nn.rating import HybridRatingEngine
from ..nn.train import train_wpa_model
from ..pipeline import analyze_match
from ..storage.store import RatingStore

STATIC_DIR = Path(__file__).parent / "static"


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return 0.0 if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    return obj


class IngestRequest(BaseModel):
    path: str


class FaceitFetchRequest(BaseModel):
    player: str
    max_matches: int = 5
    api_key: str | None = None
    auto_ingest: bool = True


def _is_demo_file(path: Path) -> bool:
    return path.name.lower().endswith((".dem", ".dem.zst", ".dem.gz"))


def create_app(
    db_path: Path = DB_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    raw_demos_dir: Path = RAW_DEMOS_DIR,
    parsed_dir: Path = PARSED_DIR,
    data_dir: Path = DATA_DIR,
) -> FastAPI:
    app = FastAPI(title="CS2 Comprehensive Rating & Coaching Dashboard")
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.middleware("http")
    async def _no_stale_assets(request, call_next):
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.endswith((".html", ".js", ".css")):
            response.headers["Cache-Control"] = "no-store"
        return response

    def _store() -> RatingStore:
        return RatingStore(db_path=db_path)

    def _engine() -> HybridRatingEngine:
        return HybridRatingEngine(checkpoint_path=resolve_model_path(model_path))

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/overview")
    def api_overview() -> dict[str, Any]:
        store = _store()
        resolved = resolve_model_path(model_path)
        return _sanitize_json(
            {
                "players": store.list_players(),
                "matches": store.list_matches(),
                "nn_checkpoint_exists": resolved is not None,
                "nn_checkpoint_path": str(resolved) if resolved else None,
                "raw_demos_dir": str(raw_demos_dir),
            }
        )

    @app.get("/api/players/{player_id}")
    def api_player_detail(player_id: str, map: str | None = None) -> dict[str, Any]:
        store = _store()
        career = store.get_player_career(player_id, map_name=map)
        if career is None:
            raise HTTPException(status_code=404, detail=f"Player '{player_id}' not found")
        return _sanitize_json(career)

    @app.get("/api/matches/{match_id}")
    def api_match_detail(match_id: str) -> dict[str, Any]:
        store = _store()
        match = store.get_match(match_id)
        if match is None:
            raise HTTPException(status_code=404, detail=f"Match '{match_id}' not found")
        return _sanitize_json(match)

    @app.post("/api/ingest")
    def api_ingest(req: IngestRequest) -> dict[str, Any]:
        raw_path = req.path.strip()
        target = Path(raw_path) if raw_path else Path(raw_demos_dir)
        if not target.exists():
            raise HTTPException(status_code=400, detail=f"Path not found: {target}")

        engine = _engine()
        store = _store()
        matches = []
        try:
            if target.is_file() and _is_demo_file(target):
                matches.append(parse_demo_file(target, output_root=parsed_dir))
            elif target.is_dir():
                if (target / "structured" / "player_states.parquet").exists():
                    matches.append(load_match_from_dir(target))
                else:
                    matches.extend(parse_demo_directory(target, output_root=parsed_dir))
                    for p in target.rglob("player_states.parquet"):
                        if p.parent.name == "structured":
                            matches.append(load_match_from_dir(p.parent.parent))
            else:
                raise HTTPException(status_code=400, detail="Provide a .dem / .dem.zst / .dem.gz file or directory")
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to parse demos: {exc}")

        if not matches:
            raise HTTPException(status_code=400, detail=f"No .dem / .dem.zst / .dem.gz files found in: {target}")

        ingested = []
        for m in matches:
            res = analyze_match(m, engine=engine)
            store.save_analysis(res)
            ingested.append({"match_id": res.match_id, "map_name": res.map_name, "rounds": len(res.rounds)})
        return _sanitize_json({"ingested": ingested})

    @app.post("/api/upload-demo")
    async def api_upload_demo(request: Request, filename: str = Query(..., min_length=1)) -> dict[str, Any]:
        safe_name = Path(filename).name.strip()
        if not safe_name or not safe_name.lower().endswith((".dem", ".dem.zst", ".dem.gz")):
            raise HTTPException(status_code=400, detail="Upload must end in .dem, .dem.zst, or .dem.gz")

        raw_demos_dir.mkdir(parents=True, exist_ok=True)
        dest = raw_demos_dir / safe_name
        bytes_written = 0
        with dest.open("wb") as out_f:
            async for chunk in request.stream():
                if chunk:
                    out_f.write(chunk)
                    bytes_written += len(chunk)

        if bytes_written == 0:
            dest.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Uploaded file is empty")

        try:
            engine = _engine()
            store = _store()
            match = parse_demo_file(dest, output_root=parsed_dir)
            analysis = analyze_match(match, engine=engine)
            store.save_analysis(analysis)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to parse {safe_name}: {exc}")

        return _sanitize_json(
            {
                "filename": safe_name,
                "match_id": analysis.match_id,
                "map_name": analysis.map_name,
                "rounds": len(analysis.rounds),
                "nn_model_active": analysis.nn_model_active,
            }
        )

    @app.post("/api/train-nn")
    def api_train_nn(epochs: int = 25) -> dict[str, Any]:
        roots = [parsed_dir, ARCHIVE_DIR, PRO_ARCHIVE_DIR / "parsed"]
        match_dirs = sorted(
            {p.parent.parent for r in roots if r.exists() for p in r.rglob("player_states.parquet") if p.parent.name == "structured"}
        )
        samples = []
        for mdir in match_dirs:
            samples.extend(extract_round_sequences(load_match_from_dir(mdir)))

        if len(samples) < 5:
            raise HTTPException(status_code=400, detail=f"Need at least 5 parsed rounds to train NN (found {len(samples)}). Load more demos first.")

        out_ckpt = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
        save_training_dataset(samples, out_ckpt.parent / "wpa_training_sequences.npz")
        metrics = train_wpa_model(samples, output_path=out_ckpt, epochs=epochs, batch_size=64, device="auto")

        # Rescore local parsed matches with updated checkpoint
        engine = _engine()
        store = _store()
        local_dirs = sorted(
            {p.parent.parent for p in parsed_dir.rglob("player_states.parquet") if p.parent.name == "structured"}
        ) if parsed_dir.exists() else []
        for mdir in local_dirs:
            analysis = analyze_match(load_match_from_dir(mdir), engine=engine)
            store.save_analysis(analysis)

        return _sanitize_json(
            {
                "checkpoint_path": metrics["checkpoint_path"],
                "num_matches": metrics["num_matches"],
                "num_rounds": len(samples),
                "best_val_loss": metrics["best_val_loss"],
                "final_brier": metrics["final_brier"],
                "final_auc": metrics["final_auc"],
                "rescored_matches": len(local_dirs),
            }
        )

    @app.get("/api/export-html")
    def api_export_html(player: str | None = None) -> FileResponse:
        from .exporter import export_standalone_html

        exports_dir = Path(data_dir) / "exports"
        exports_dir.mkdir(parents=True, exist_ok=True)
        safe_player = "".join(c for c in (player or "report") if c.isalnum() or c in ("-", "_")) or "report"
        out_path = exports_dir / f"{safe_player}_dashboard.html"
        export_standalone_html(output_path=out_path, default_player=player, db_path=db_path)
        return FileResponse(out_path, media_type="text/html", filename=out_path.name)

    @app.post("/api/fetch-faceit")
    def api_fetch_faceit(req: FaceitFetchRequest) -> dict[str, Any]:
        try:
            res = fetch_faceit_demos(
                player=req.player,
                max_matches=req.max_matches,
                output_dir=raw_demos_dir / "faceit",
                api_key=req.api_key,
            )
        except FaceitError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        ingested = []
        if req.auto_ingest and res["downloaded_paths"]:
            engine = _engine()
            store = _store()
            for dem in res["downloaded_paths"]:
                m = parse_demo_file(dem, output_root=parsed_dir)
                analysis = analyze_match(m, engine=engine)
                store.save_analysis(analysis)
                ingested.append({"match_id": analysis.match_id, "map_name": analysis.map_name, "rounds": len(analysis.rounds)})

        return _sanitize_json(
            {
                "nickname": res["nickname"],
                "matches_checked": res["matches_checked"],
                "downloaded_files": [p.name for p in res["downloaded_paths"]],
                "skipped_match_ids": res["skipped_match_ids"],
                "unavailable_match_ids": res["unavailable_match_ids"],
                "ingested": ingested,
            }
        )

    return app


app = create_app()
