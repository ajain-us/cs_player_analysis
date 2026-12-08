"""Typer CLI for ingesting CS2 demos, downloading HF archive data, training the WPA NN, and serving the dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from .config import (
    ARCHIVE_DIR,
    DB_PATH,
    DEFAULT_MODEL_PATH,
    PARSED_DIR,
    PRO_ARCHIVE_DIR,
    RAW_DEMOS_DIR,
    ensure_data_dirs,
    resolve_model_path,
)
from .ingest.demo_parser import parse_demo_directory, parse_demo_file
from .ingest.faceit import FaceitError, fetch_faceit_demos, fetch_faceit_season_stats
from .ingest.hf_archive import download_archive_structured, fetch_pro_demos_for_training
from .ingest.schema import load_match_from_dir
from .nn.dataset import extract_round_sequences, load_training_dataset, save_training_dataset
from .nn.rating import HybridRatingEngine
from .nn.train import train_wpa_model
from .pipeline import analyze_match
from .storage.store import RatingStore

app = typer.Typer(help="CS2 Comprehensive Rating, Role, Economy, Neural WPA & Coaching System")
console = Console()


def _discover_parsed_match_dirs(roots: list[Path]) -> list[Path]:
    found: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("player_states.parquet"):
            if p.parent.name == "structured":
                found.append(p.parent.parent)
    return sorted(set(found))


@app.command("fetch-archive")
def fetch_archive(
    max_matches: int = typer.Option(19, help="Maximum matches to download from Vasy7777/cs2-demo-archive (Parquet only, skips videos)"),
    include_partial: bool = typer.Option(True, help="Include partial_3pov matches alongside complete matches"),
    output_dir: Path = typer.Option(ARCHIVE_DIR, help="Target directory for downloaded structured Parquet files"),
) -> None:
    """Download lightweight structured Parquet telemetry from Vasy7777/cs2-demo-archive."""
    ensure_data_dirs()
    console.print(f"[cyan]Fetching up to {max_matches} structured matches from Vasy7777/cs2-demo-archive...[/cyan]")
    dirs = download_archive_structured(output_dir=output_dir, max_matches=max_matches, include_partial=include_partial)
    console.print(f"[green]Downloaded {len(dirs)} match directories to {output_dir}[/green]")


@app.command("fetch-pro-archive")
def fetch_pro_archive(
    max_matches: int = typer.Option(80, help="Maximum balanced pro CS2 matches to fetch & parse from cs2povarchive/cs2-demos (+ aldigobbler train)"),
    include_train_repo: bool = typer.Option(True, help="Also include de_train pro demos from aldigobbler/cs2demos"),
    cleanup_raw: bool = typer.Option(True, help="Delete raw .dem files after extracting structured Parquet"),
    parse_workers: int = typer.Option(4, help="Parallel worker processes for demoparser2 extraction"),
    output_dir: Path = typer.Option(PRO_ARCHIVE_DIR, help="Target directory for parsed pro archive telemetry"),
) -> None:
    """Download map-balanced pro tournament .dem replays from Hugging Face and extract Parquet telemetry."""
    ensure_data_dirs()
    console.print(f"[cyan]Fetching & parsing up to {max_matches} pro CS2 matches into {output_dir}...[/cyan]")
    res = fetch_pro_demos_for_training(
        max_matches=max_matches,
        output_dir=output_dir,
        include_train_repo=include_train_repo,
        cleanup_raw=cleanup_raw,
        parse_workers=parse_workers,
        progress_cb=lambda msg: console.print(msg),
    )
    console.print(
        f"[green]Pro archive ready: {len(res['parsed_dirs'])} parsed matches "
        f"(newly parsed={res['newly_parsed']}, cached={res['already_parsed']}, skipped/failed={len(res['failures'])})[/green]"
    )


@app.command("fetch-faceit")
def fetch_faceit(
    player: str = typer.Argument(..., help="FACEIT nickname or 17-digit SteamID64"),
    max_matches: int = typer.Option(10, help="Number of recent CS2 matches to fetch from FACEIT"),
    api_key: Optional[str] = typer.Option(None, envvar="FACEIT_API_KEY", help="FACEIT Data API v4 key (or set FACEIT_API_KEY)"),
    output_dir: Path = typer.Option(RAW_DEMOS_DIR / "faceit", help="Directory to store decompressed .dem files"),
    auto_ingest: bool = typer.Option(True, help="Automatically parse and ingest downloaded demos into DuckDB"),
    db_path: Path = typer.Option(DB_PATH, help="DuckDB database path"),
    model_path: Path = typer.Option(DEFAULT_MODEL_PATH, help="Trained WPA model checkpoint"),
) -> None:
    """Auto-grab recent CS2 demos for a player from FACEIT, decompress .zst/.gz -> .dem, and optionally ingest."""
    ensure_data_dirs()
    try:
        console.print(f"[cyan]Querying FACEIT CS2 history for '{player}' (up to {max_matches} matches)...[/cyan]")
        res = fetch_faceit_demos(
            player=player,
            max_matches=max_matches,
            output_dir=output_dir,
            api_key=api_key,
        )
    except FaceitError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1)

    paths = res["downloaded_paths"]
    console.print(
        f"[green]FACEIT player '{res['nickname']}': {len(paths)} demo(s) ready "
        f"(skipped={len(res['skipped_match_ids'])}, unavailable={len(res['unavailable_match_ids'])})[/green]"
    )
    if res.get("download_scope_error"):
        console.print(f"[yellow]{res['download_scope_error']}[/yellow]")
        if res.get("matchroom_urls"):
            console.print("[cyan]Recent FACEIT matchrooms (click 'Watch Demo' -> drop into data/raw_demos/):[/cyan]")
            for u in res["matchroom_urls"]:
                console.print(f"  {u}")

    if auto_ingest and paths:
        engine = HybridRatingEngine(checkpoint_path=resolve_model_path(model_path))
        store = RatingStore(db_path=db_path)
        for dem in paths:
            console.print(f"  [cyan]Parsing & analyzing {dem.name}...[/cyan]")
            m = parse_demo_file(dem, output_root=PARSED_DIR)
            analysis = analyze_match(m, engine=engine)
            store.save_analysis(analysis)
        console.print(f"[green]Ingested {len(paths)} FACEIT demo(s) into {db_path}[/green]")


@app.command("fetch-faceit-stats")
def fetch_faceit_stats(
    player: str = typer.Argument(..., help="FACEIT nickname or 17-digit SteamID64"),
    max_matches: int = typer.Option(200, help="Maximum CS2 matches to fetch from FACEIT Data API"),
    since_year: Optional[int] = typer.Option(2026, help="Only include matches from this year onward (0 for all)"),
    api_key: Optional[str] = typer.Option(None, envvar="FACEIT_API_KEY", help="FACEIT Data API v4 key"),
    db_path: Path = typer.Option(DB_PATH, help="DuckDB database path"),
) -> None:
    """Import official FACEIT Data API v4 match stats (even for expired demos) into DuckDB."""
    ensure_data_dirs()
    year_arg = None if (since_year is not None and since_year <= 0) else since_year
    try:
        console.print(f"[cyan]Fetching FACEIT Data API v4 stats for '{player}' (up to {max_matches} matches)...[/cyan]")
        res = fetch_faceit_season_stats(player=player, max_matches=max_matches, since_year=year_arg, api_key=api_key)
    except FaceitError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1)

    store = RatingStore(db_path=db_path)
    saved = store.save_faceit_stats(res["steamid"], res["records"])
    console.print(
        f"[green]Saved {saved} FACEIT match stat record(s) for '{res['nickname']}' "
        f"(SteamID={res['steamid']}, Elo={res['faceit_elo']}, Lvl={res['skill_level']}) into {db_path}[/green]"
    )


@app.command("ingest")
def ingest(
    demo_path: Optional[Path] = typer.Option(None, help="Path to a .dem file or directory of .dem files"),
    parsed_dir: Optional[Path] = typer.Option(None, help="Also analyze pre-parsed structured Parquet directories (e.g. HF archive)"),
    force: bool = typer.Option(False, help="Re-parse .dem files even if cached Parquet exists"),
    db_path: Path = typer.Option(DB_PATH, help="DuckDB database path"),
    model_path: Path = typer.Option(DEFAULT_MODEL_PATH, help="Optional trained WPA model checkpoint"),
) -> None:
    """Parse .dem files and/or pre-parsed archive directories, run full analytics + NN WPA, and save to DuckDB."""
    ensure_data_dirs()
    engine = HybridRatingEngine(checkpoint_path=resolve_model_path(model_path))
    store = RatingStore(db_path=db_path)

    matches = []
    if demo_path is not None:
        if demo_path.is_file():
            console.print(f"[cyan]Parsing demo file {demo_path.name}...[/cyan]")
            matches.append(parse_demo_file(demo_path, output_root=PARSED_DIR, force=force))
        elif demo_path.is_dir():
            console.print(f"[cyan]Batch parsing .dem files in {demo_path}...[/cyan]")
            matches.extend(parse_demo_directory(demo_path, output_root=PARSED_DIR, force=force))
        else:
            raise typer.BadParameter(f"Path not found: {demo_path}")

    scan_roots = [parsed_dir] if parsed_dir is not None else ([ARCHIVE_DIR] if demo_path is None else [])
    for mdir in _discover_parsed_match_dirs(scan_roots):
        matches.append(load_match_from_dir(mdir))

    if not matches:
        console.print("[yellow]No demos or parsed matches found. Drop .dem files in data/raw_demos/ or run fetch-archive.[/yellow]")
        return

    table = Table(title="Analyzed CS2 Matches")
    table.add_column("Match ID")
    table.add_column("Map")
    table.add_column("Rounds", justify="right")
    table.add_column("Top Player")
    table.add_column("Rating (0-100)", justify="right")
    table.add_column("NN Active")

    for m in matches:
        res = analyze_match(m, engine=engine)
        store.save_analysis(res)
        top = res.player_summaries[0] if res.player_summaries else {}
        table.add_row(
            res.match_id,
            res.map_name,
            str(len(res.rounds)),
            str(top.get("name", "-")),
            str(top.get("overall_rating_100", "-")),
            "Yes" if res.nn_model_active else "Prior",
        )

    console.print(table)


@app.command("train-nn")
def train_nn(
    data_roots: list[Path] = typer.Option([ARCHIVE_DIR, PRO_ARCHIVE_DIR / "parsed", PARSED_DIR], help="Directories containing parsed structured match folders"),
    exclude_local_parsed: bool = typer.Option(False, help="Exclude local PARSED_DIR demos from training (useful for out-of-sample evaluation)"),
    from_npz: Optional[Path] = typer.Option(None, help="Load pre-extracted round sequences .npz instead of rescanning Parquet"),
    output_model: Path = typer.Option(DEFAULT_MODEL_PATH, help="Where to save trained PyTorch checkpoint"),
    epochs: int = typer.Option(35, help="Training epochs"),
    batch_size: int = typer.Option(64, help="Batch size"),
    lr: float = typer.Option(1e-3, help="Learning rate"),
    hidden_dim: int = typer.Option(96, help="GRU/MLP hidden dimension"),
    dropout: float = typer.Option(0.20, help="Dropout regularization"),
    weight_decay: float = typer.Option(3e-4, help="AdamW weight decay"),
    device: str = typer.Option("auto", help="Compute device: auto, cpu, or cuda"),
) -> None:
    """Train the PyTorch Round Win-Probability (WPA) neural network on archive + pro + local matches."""
    ensure_data_dirs()
    if from_npz is not None and from_npz.exists():
        all_samples = load_training_dataset(from_npz)
        n_matches = len({s.match_id for s in all_samples})
        console.print(f"[cyan]Loaded {len(all_samples)} cached round sequences across {n_matches} matches from {from_npz}[/cyan]")
    else:
        roots = [r for r in data_roots if not (exclude_local_parsed and r.resolve() == PARSED_DIR.resolve())]
        match_dirs = _discover_parsed_match_dirs(roots)
        if not match_dirs:
            console.print("[red]No parsed match directories found. Run `cs2-rating fetch-archive`, `cs2-rating fetch-pro-archive`, or `cs2-rating ingest` first.[/red]")
            raise typer.Exit(code=1)

        all_samples = []
        for mdir in match_dirs:
            m = load_match_from_dir(mdir)
            seqs = extract_round_sequences(m)
            all_samples.extend(seqs)
            console.print(f"  Extracted {len(seqs)} round sequences from {m.match_id} ({m.map_name})")

        save_training_dataset(all_samples, output_model.parent / "wpa_training_sequences.npz")

    n_matches = len({s.match_id for s in all_samples})
    console.print(f"[cyan]Training CS2WinProbNet on {len(all_samples)} rounds across {n_matches} matches...[/cyan]")
    metrics = train_wpa_model(
        all_samples,
        output_path=output_model,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        device=device,
        hidden_dim=hidden_dim,
        dropout=dropout,
        weight_decay=weight_decay,
    )
    console.print(
        f"[green]Model saved to {metrics['checkpoint_path']} | Device: {metrics['device']} | Split: {metrics['split_mode']} | "
        f"Best Epoch: {metrics['best_epoch']} | Val Loss: {metrics['best_val_loss']} | Brier: {metrics['final_brier']} | AUC: {metrics['final_auc']}[/green]"
    )


@app.command("player-report")
def player_report(
    player: str = typer.Argument(..., help="Player SteamID or in-game name"),
    db_path: Path = typer.Option(DB_PATH, help="DuckDB database path"),
    json_out: Optional[Path] = typer.Option(None, help="Optional path to export JSON report"),
) -> None:
    """Print comprehensive rating, roles, economy, and coaching diagnostics for a player."""
    store = RatingStore(db_path=db_path)
    career = store.get_player_career(player)
    if career is None:
        console.print(f"[red]Player '{player}' not found in {db_path}.[/red]")
        raise typer.Exit(code=1)

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(career, indent=2), encoding="utf-8")
        console.print(f"[green]Exported report to {json_out}[/green]")

    console.print(f"\n[bold cyan]{career['name']}[/bold cyan] ({career['steamid']}) — "
                  f"{career['matches_played']} match(es), {career['rounds_played']} rounds")
    console.print(
        f"  Overall Rating: [bold green]{career['overall_rating_100']}/100[/bold green] | "
        f"Hybrid HLTV: [bold]{career['hltv_hybrid_rating']}[/bold] | "
        f"Avg NN WPA/round: [bold]{career['avg_wpa_pct']:+.2f}%[/bold]"
    )
    console.print(
        f"  Roles -> CT: [cyan]{career['roles']['primary_ct_role']}[/cyan] | "
        f"T: [yellow]{career['roles']['primary_t_role']}[/yellow]"
    )
    console.print(f"  Pillars: {career['pillars']}")
    console.print("\n[bold]Priority Coaching Leaks:[/bold]")
    for leak in career["coaching"]["leaks"]:
        console.print(f"  - [{leak['severity']}] {leak['title']}: {leak['detail']}")
    console.print("\n[bold]Recommended Drills:[/bold]")
    for d in career["coaching"]["drills"]:
        console.print(f"  - {d['focus']}: {d['drill']}")


@app.command("serve")
def serve(
    host: str = typer.Option("127.0.0.1", help="Host to bind"),
    port: int = typer.Option(8050, help="Port to bind"),
) -> None:
    """Launch the interactive CS2 Rating & Coaching Web Dashboard."""
    console.print(f"[green]Starting CS2 Rating Dashboard at http://{host}:{port}[/green]")
    uvicorn.run("cs2_rating.dashboard.app:app", host=host, port=port, reload=False)


@app.command("export-html")
def export_html(
    player: Optional[str] = typer.Option(None, help="Optional player nickname or SteamID64 to feature in the standalone report"),
    output: Path = typer.Option(Path("cs2_report.html"), help="Output standalone HTML file path"),
    db_path: Path = typer.Option(DB_PATH, help="DuckDB database path"),
) -> None:
    """Generate a standalone self-contained HTML webpage from already-ingested demos."""
    from .dashboard.exporter import export_standalone_html

    out_path = export_standalone_html(output_path=output, default_player=player, db_path=db_path)
    console.print(f"[green]Exported standalone dashboard webpage to {out_path}[/green]")


if __name__ == "__main__":
    app()
