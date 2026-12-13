"""Install each release artifact in its own temporary venv and check it."""

from pathlib import Path
import os
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import venv

root = Path(__file__).resolve().parents[2]
version = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
prefix = f"astrospeclib-{version}"
directory = Path(sys.argv[1]).resolve()
wheel = directory / f"{prefix}-py3-none-any.whl"
sdist = directory / f"{prefix}.tar.gz"
assert set(directory.iterdir()) == {wheel, sdist}, f"Expected only {wheel.name} and {sdist.name}"
with tarfile.open(sdist) as archive:
    for name in ("CITATION.cff", "LICENSE", "README.md", "pyproject.toml", "PKG-INFO"):
        assert archive.getmember(f"{prefix}/{name}").isfile()

for artifact in (wheel, sdist):
    with tempfile.TemporaryDirectory() as tmp:
        env = Path(tmp) / "venv"
        venv.create(env, with_pip=True)
        python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        subprocess.run([python, "-m", "pip", "install", "--no-cache-dir", artifact], cwd=tmp, check=True)
        subprocess.run([python, "-m", "pip", "check"], cwd=tmp, check=True)
        subprocess.run([python, "-I", Path(__file__).with_name("check_install.py").resolve()],
                       cwd=tmp, check=True, env={**os.environ, "SPECLIB_LIBRARY_PATH": tmp})
