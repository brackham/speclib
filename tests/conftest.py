from pathlib import Path
import shutil
import socket

import pytest

from speclib import utils


@pytest.fixture(scope="session", autouse=True)
def offline_library(tmp_path_factory):
    """Isolate the library cache and fail on accidental network access."""
    root = tmp_path_factory.mktemp("library")
    sphinx = root / "sphinx"
    sphinx.mkdir()
    for path in (Path(__file__).parent / "data/sphinx").glob("*_spectra.txt"):
        shutil.copyfile(path, sphinx / path.name.replace("_spectra.txt", ".txt"))

    def offline(sock, address):
        pytest.fail(f"Unexpected network connection to {address!r}")

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("SPECLIB_LIBRARY_PATH", str(root))
        patch.setattr(socket.socket, "connect", offline)
        yield


@pytest.fixture
def svo_cache(tmp_path):
    root = tmp_path / "filter-library"
    here = Path(__file__).resolve().parent
    shutil.copytree(here.parent / "docs/tutorials/_data", root)
    shutil.copytree(here / "data/svo", root / "filters/svo", dirs_exist_ok=True)
    return root


@pytest.fixture
def j_filter(svo_cache, monkeypatch):
    from speclib import Filter

    with monkeypatch.context() as patch:
        patch.setattr(utils, "get_library_root", lambda: svo_cache)
        return Filter("2MASS/2MASS.J")
