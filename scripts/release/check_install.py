"""Exercise an installed wheel or sdist from outside the checkout (python -I)."""

from importlib.metadata import distribution, packages_distributions
from pathlib import Path
import sys
import tomllib

def offline(event, args):
    if event == "socket.connect":
        raise RuntimeError(f"Unexpected network connection: {args[1]}")


sys.addaudithook(offline)

import astropy.units as u
import numpy as np
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet

import speclib

root = Path(__file__).resolve().parents[2]
project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
dist = distribution("astrospeclib")
assert dist.metadata["Name"] == project["name"] == "astrospeclib"
assert dist.version == project["version"] == speclib.__version__
assert Path(speclib.__file__).resolve() == dist.locate_file("speclib/__init__.py").resolve()
assert Path(speclib.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
assert packages_distributions()["speclib"] == ["astrospeclib"]
assert SpecifierSet(dist.metadata["Requires-Python"]) == SpecifierSet(project["requires-python"])
assert {Requirement(v) for v in dist.requires} == {Requirement(v) for v in project["dependencies"]}
assert any(p.name == "LICENSE" for p in dist.files)

data = Path("speclib/data/instruments")
for source in (root / "src" / data).iterdir():
    if source.is_file() and not source.name.startswith("."):
        assert dist.locate_file(data / source.name).is_file(), source.name

profile = speclib.get_profile("jwst/nirspec/prism/clear")
np.testing.assert_allclose(profile.resolving_power_at(3.25 * u.um), 118.4612045288086)
print(f"Verified {dist.metadata['Name']} {dist.version} on {sys.version.split()[0]}")
