"""Repository-relative default locations (overridable from the CLI)."""

from pathlib import Path

ROOT = Path.cwd()
CONFIG_DIR = ROOT / "config"
GOLDEN_DIR = ROOT / "golden"
PROMPTS_DIR = ROOT / "prompts"
BASELINES_DIR = ROOT / "baselines"
RESULTS_DIR = ROOT / "results"
CACHE_DIR = ROOT / ".cache"
REVIEW_SCHEMA = GOLDEN_DIR / "schemas" / "review_output.schema.json"
