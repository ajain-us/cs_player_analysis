"""Lightweight downloaders for Hugging Face CS2 archives (Vasy7777 Parquet + pro tournament .dem batches)."""

from __future__ import annotations

import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from ..config import ALDI_ARCHIVE_REPO, ARCHIVE_DIR, HF_ARCHIVE_REPO, PRO_ARCHIVE_DIR, PRO_ARCHIVE_REPO

_PRO_MAP_TAGS = ("dust2", "mirage", "inferno", "nuke", "ancient", "overpass", "anubis", "train")


def list_archive_matches(include_partial: bool = True) -> list[str]:
    """List match prefixes available in Vasy7777/cs2-demo-archive."""
    api = HfApi()
    files = api.list_repo_files(HF_ARCHIVE_REPO, repo_type="dataset")
    prefixes: set[str] = set()
    for f in files:
        if not f.endswith("structured/player_states.parquet"):
            continue
        if not include_partial and f.startswith("partial_3pov/"):
            continue
        # e.g. complete/3691231504_1000003064/structured/player_states.parquet
        prefix = f.rsplit("/structured/", 1)[0]
        prefixes.add(prefix)
    return sorted(prefixes)


def download_archive_structured(
    output_dir: str | Path = ARCHIVE_DIR,
    max_matches: int | None = None,
    include_partial: bool = True,
) -> list[Path]:
    """Download only metadata.json and structured/*.parquet from Vasy7777/cs2-demo-archive."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prefixes = list_archive_matches(include_partial=include_partial)
    if max_matches is not None and max_matches > 0:
        prefixes = prefixes[:max_matches]

    if not prefixes:
        return []

    allow_patterns: list[str] = []
    for prefix in prefixes:
        allow_patterns.append(f"{prefix}/metadata.json")
        allow_patterns.append(f"{prefix}/structured/*.parquet")

    local_root = Path(
        snapshot_download(
            repo_id=HF_ARCHIVE_REPO,
            repo_type="dataset",
            local_dir=str(output_dir),
            allow_patterns=allow_patterns,
        )
    )

    match_dirs: list[Path] = []
    for prefix in prefixes:
        mdir = local_root / prefix
        if (mdir / "structured" / "player_states.parquet").exists():
            match_dirs.append(mdir)
    return match_dirs


def _detect_pro_map_tag(filename: str) -> str | None:
    stem = Path(filename).stem.lower()
    if stem.endswith(("-p1", "-p2", "-p3", "(1)", "(2)")):
        return None
    for tag in _PRO_MAP_TAGS:
        if f"-{tag}" in stem or f"_{tag}" in stem or stem.endswith(tag):
            return tag
    return None


def list_pro_archive_demos(include_train_repo: bool = True) -> list[tuple[str, str, str]]:
    """List clean single-map pro .dem entries as (repo_id, remote_path, map_tag)."""
    api = HfApi()
    entries: list[tuple[str, str, str]] = []
    seen_stems: set[str] = set()

    for f in sorted(api.list_repo_files(PRO_ARCHIVE_REPO, repo_type="dataset")):
        if not f.lower().endswith(".dem"):
            continue
        tag = _detect_pro_map_tag(f)
        if tag is None:
            continue
        stem = Path(f).stem
        if stem in seen_stems:
            continue
        seen_stems.add(stem)
        entries.append((PRO_ARCHIVE_REPO, f, tag))

    if include_train_repo:
        try:
            for f in sorted(api.list_repo_files(ALDI_ARCHIVE_REPO, repo_type="dataset")):
                if not f.lower().endswith(".dem"):
                    continue
                if _detect_pro_map_tag(f) != "train":
                    continue
                stem = Path(f).stem
                if stem in seen_stems:
                    continue
                seen_stems.add(stem)
                entries.append((ALDI_ARCHIVE_REPO, f, "train"))
        except Exception:
            pass

    return entries


def select_balanced_pro_demos(
    entries: list[tuple[str, str, str]],
    max_matches: int | None = None,
) -> list[tuple[str, str, str]]:
    """Select demos round-robin across maps so training covers all active CS2 maps evenly."""
    if max_matches is not None and max_matches <= 0:
        return []
    buckets: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for item in entries:
        buckets[item[2]].append(item)

    ordered: list[tuple[str, str, str]] = []
    idx = 0
    active_tags = [t for t in _PRO_MAP_TAGS if buckets.get(t)]
    while active_tags:
        next_tags: list[str] = []
        for tag in active_tags:
            grp = buckets[tag]
            if idx < len(grp):
                ordered.append(grp[idx])
                if max_matches is not None and len(ordered) >= max_matches:
                    return ordered
                if idx + 1 < len(grp):
                    next_tags.append(tag)
        active_tags = next_tags
        idx += 1
    return ordered


def _download_single_pro_demo(args: tuple[str, str, str]) -> Path:
    repo_id, remote_path, raw_dir_str = args
    p = hf_hub_download(
        repo_id=repo_id,
        filename=remote_path,
        repo_type="dataset",
        local_dir=raw_dir_str,
    )
    return Path(p)


def _parse_pro_demo_worker(args: tuple[str, str, int, bool]) -> tuple[str, str | None, int, str | None]:
    from ..analytics.rounds import extract_rounds
    from .demo_parser import parse_demo_file

    dem_str, parsed_str, min_rounds, cleanup_raw = args
    dem_path = Path(dem_str)
    parsed_root = Path(parsed_str)
    try:
        m = parse_demo_file(dem_path, output_root=parsed_root, include_inputs=False)
        rds = extract_rounds(m)
        match_dir = parsed_root / m.match_id
        if len(rds) < min_rounds:
            shutil.rmtree(match_dir, ignore_errors=True)
            return dem_path.stem, None, len(rds), f"skipped (<{min_rounds} rounds: {len(rds)})"
        return dem_path.stem, str(match_dir), len(rds), None
    except Exception as exc:
        return dem_path.stem, None, 0, str(exc)
    finally:
        if cleanup_raw and dem_path.exists():
            try:
                dem_path.unlink()
            except OSError:
                pass


def fetch_pro_demos_for_training(
    max_matches: int = 80,
    output_dir: str | Path = PRO_ARCHIVE_DIR,
    include_train_repo: bool = True,
    cleanup_raw: bool = True,
    min_rounds: int = 10,
    batch_size: int = 8,
    dl_workers: int = 4,
    parse_workers: int = 4,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, object]:
    """Download balanced pro .dem replays in chunks, parse Parquet telemetry (no inputs), and optionally delete raw .dem files."""
    output_dir = Path(output_dir)
    raw_dir = output_dir / "raw"
    parsed_dir = output_dir / "parsed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    parsed_dir.mkdir(parents=True, exist_ok=True)

    candidates = select_balanced_pro_demos(list_pro_archive_demos(include_train_repo=include_train_repo), max_matches=max_matches)
    ready_dirs: list[Path] = []
    todo: list[tuple[str, str, str]] = []
    for repo_id, remote_path, tag in candidates:
        stem = Path(remote_path).stem
        existing_dir = parsed_dir / stem
        if (existing_dir / "structured" / "player_states.parquet").exists() and (existing_dir / "metadata.json").exists():
            ready_dirs.append(existing_dir)
        else:
            todo.append((repo_id, remote_path, tag))

    failures: list[str] = []
    newly_parsed = 0
    for start in range(0, len(todo), max(1, batch_size)):
        chunk = todo[start : start + max(1, batch_size)]
        if progress_cb:
            progress_cb(f"Downloading batch {start // max(1, batch_size) + 1} ({len(chunk)} demos)...")

        dl_paths: list[Path] = []
        with ThreadPoolExecutor(max_workers=min(dl_workers, len(chunk))) as dl_pool:
            futs = [dl_pool.submit(_download_single_pro_demo, (r, f, str(raw_dir))) for r, f, _ in chunk]
            for fut in as_completed(futs):
                try:
                    dl_paths.append(fut.result())
                except Exception as exc:
                    failures.append(f"download: {exc}")

        if not dl_paths:
            continue

        if progress_cb:
            progress_cb(f"Parsing {len(dl_paths)} demos -> structured Parquet...")

        parse_tasks = [(str(p), str(parsed_dir), min_rounds, cleanup_raw) for p in sorted(dl_paths)]
        workers = min(max(1, parse_workers), len(parse_tasks))
        with ProcessPoolExecutor(max_workers=workers) as proc_pool:
            for stem, mdir_str, n_rds, err in proc_pool.map(_parse_pro_demo_worker, parse_tasks):
                if mdir_str is not None:
                    ready_dirs.append(Path(mdir_str))
                    newly_parsed += 1
                    if progress_cb:
                        progress_cb(f"  Parsed {stem}: {n_rds} rounds")
                elif err:
                    failures.append(f"{stem}: {err}")

    return {
        "parsed_dirs": sorted(set(ready_dirs)),
        "requested": len(candidates),
        "already_parsed": len(ready_dirs) - newly_parsed,
        "newly_parsed": newly_parsed,
        "failures": failures,
    }
