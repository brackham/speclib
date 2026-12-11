import importlib.metadata
from pathlib import Path
import runpy
import tomllib
import speclib


def test_version_matches_pyproject():
    """Ensure speclib.__version__ matches the version in pyproject.toml."""
    with open("pyproject.toml", "rb") as f:
        expected = tomllib.load(f)["project"]["version"]
    assert speclib.__version__ == expected


def test_unrelated_distribution_cannot_supply_version(monkeypatch):
    def lookup(name):
        if name == "speclib":
            return "999.0"
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", lookup)
    result = runpy.run_module("speclib.__init__")
    # A source checkout has a pyproject fallback. An installed wheel does not.
    checkout = Path(__file__).resolve().parents[1]
    expected = speclib.__version__ if Path(speclib.__file__).is_relative_to(checkout / "src") else "unknown"
    assert result["__version__"] == expected
