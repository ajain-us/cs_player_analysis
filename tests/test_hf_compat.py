"""Integration test against downloaded Vasy7777/cs2-demo-archive match (skipped if absent)."""

from __future__ import annotations

from pathlib import Path

import pytest

from cs2_rating.config import ARCHIVE_DIR
from cs2_rating.ingest.schema import load_match_from_dir
from cs2_rating.nn.dataset import extract_round_sequences
from cs2_rating.nn.rating import HybridRatingEngine
from cs2_rating.pipeline import analyze_match


def test_hf_archive_match_end_to_end() -> None:
    sample_dir = ARCHIVE_DIR / "complete" / "3691231504_1000003064"
    if not (sample_dir / "structured" / "player_states.parquet").exists():
        pytest.skip("HF archive sample match not downloaded")

    match = load_match_from_dir(sample_dir)
    res = analyze_match(match, engine=HybridRatingEngine(checkpoint_path=None))
    assert len(res.rounds) == 14
    assert len(res.player_summaries) == 10
    seqs = extract_round_sequences(match, rounds=res.rounds)
    assert len(seqs) == 14
