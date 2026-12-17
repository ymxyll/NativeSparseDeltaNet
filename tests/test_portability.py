"""Check that model presets and Python sources are portable."""

import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def test_configs_are_portable():
    for path in (ROOT / "configs").glob("*.json"):
        config = json.loads(path.read_text())
        assert set(config) == {"model", "training"}
        assert all(
            isinstance(v, (float, int, bool)) for group in config.values() for v in group.values()
        )


def test_sources_are_portable():
    for folder in ("nsd", "training", "evaluation", "benchmarks", "examples", "inference"):
        for path in (ROOT / folder).rglob("*.py"):
            s = path.read_text()
            compile(s, str(path), "exec")
            assert not re.search(
                r"/(?:mmu_[^/]+|home|mnt|Users|root)/|\b10(?:\.\d{1,3}){3}\b", s
            ), path
            assert not re.search(r"^\s*(?:from|import)\s+sdm\b", s, re.M), path
