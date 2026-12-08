"""Demo and archive ingestion modules."""

from .demo_parser import parse_demo_directory, parse_demo_file
from .faceit import FaceitClient, FaceitError, fetch_faceit_demos, fetch_faceit_season_stats
from .hf_archive import download_archive_structured, list_archive_matches
from .schema import MatchData, RoundInfo, load_match_from_dir

__all__ = [
    "FaceitClient",
    "FaceitError",
    "MatchData",
    "RoundInfo",
    "download_archive_structured",
    "fetch_faceit_demos",
    "fetch_faceit_season_stats",
    "list_archive_matches",
    "load_match_from_dir",
    "parse_demo_directory",
    "parse_demo_file",
]
