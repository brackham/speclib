"""Disk-integrated spectra from the version-specific SPHINX II V3 release."""

from contextlib import closing
from functools import lru_cache
import io
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import sqlite3
from tempfile import TemporaryDirectory
import zlib

import numpy as np
import pooch
from requests.exceptions import RequestException


DOI = "10.5281/zenodo.18476556"
_DOWNLOAD_RETRIES = 2
# The condensate archive has no mixing-length label.
PRODUCTS = {
    ("condensate", None): ("SPHINXII_condcloud", "c1da9374966cd6a9adc3e5615c087d36"),
    ("gray", 1.0): ("SPHINXII_graycloud", "ebe2ed750fc49c0a024b6dc7e811e693"),
    ("gray", 0.5): ("SPHINXII_graycloud_MLT0.5", "2534df427527592a3d81f136d4f3ab2a"),
}
_NUMBER = r"([+-]?\d+(?:\.\d+)?)"
_BASENAME = rf"Teff_{_NUMBER}_logg_{_NUMBER}_logZ_{_NUMBER}_CtoO_{_NUMBER}_spectra\.txt"


def _product(cloud_model, mixing_length):
    if cloud_model not in ("condensate", "gray"):
        raise ValueError("Specify cloud_model='condensate' or 'gray' for SPHINX II.")
    if cloud_model == "condensate" and mixing_length is not None:
        raise ValueError("The condensate archive has no selectable mixing_length.")
    if cloud_model == "gray" and (isinstance(mixing_length, (bool, np.bool_))
                                  or mixing_length not in (0.5, 1.0)):
        raise ValueError("Gray clouds require mixing_length=0.5 or 1.0.")
    return PRODUCTS[cloud_model, mixing_length]


def _coordinates(member, product):
    """Parse only the released SPECTRA layouts, including nested log κ=-29."""
    path = PurePosixPath(member)
    if path.parent.name != "SPECTRA" or not path.name.endswith("_spectra.txt"):
        return None
    parent = path.parent.as_posix()
    prefix = ""
    opacity = None
    if parent == f"{product}/SPECTRA":
        if product == "SPHINXII_graycloud":
            prefix = rf"Cldlog_{_NUMBER}_"
        elif product == "SPHINXII_graycloud_MLT0.5":
            prefix = rf"Cld_{_NUMBER}_"
    elif product == "SPHINXII_graycloud_MLT0.5" and parent == f"{product}/cloud_-29_mlt_0.5/SPECTRA":
        opacity = -29.0
    else:
        raise ValueError(f"Unknown SPHINX II spectrum directory: {parent}")
    match = re.fullmatch(prefix + _BASENAME, path.name)
    if not match:
        raise ValueError(f"Unrecognized SPHINX II spectral member: {member}")
    values = list(map(float, match.groups()))
    if prefix:
        opacity = values.pop(0)
    return (*values, opacity)


def _build_cache(archive, product, stage, database):
    import py7zr

    members = {}
    with py7zr.SevenZipFile(archive) as source:
        for info in source.list():
            name = info.filename
            if (PureWindowsPath(name).anchor or "\\" in name
                    or ".." in PurePosixPath(name).parts or info.is_symlink):
                raise ValueError(f"Unsafe SPHINX II archive member: {name}")
            key = _coordinates(name, product)
            if key is None:
                continue
            if not info.is_file or key in members:
                raise ValueError(f"Invalid or duplicate SPHINX II model: {name}")
            members[key] = name
        if not members:
            raise ValueError(f"No disk-integrated spectra in {archive.name}")
        source.extract(path=stage, targets=list(members.values()))

    # Publish one random-access product. Keep the original text byte-for-byte,
    # with independent zlib integrity checking on each read.
    with closing(sqlite3.connect(database)) as db:
        db.execute("CREATE TABLE spectra (member TEXT PRIMARY KEY, data BLOB NOT NULL)")
        db.executemany("INSERT INTO spectra VALUES (?, ?)", (
            (name, zlib.compress((stage / name).read_bytes(), 1))
            for name in members.values()
        ))
        db.commit()


def download_sphinx_ii_grid(cloud_model, *, mixing_length=None, overwrite=False, library_root=None):
    """Cache one checksum-verified SPHINX II V3 spectral archive.

    Parameters
    ----------
    cloud_model : {"condensate", "gray"}
        Cloud treatment.
    mixing_length : float, optional
        For gray clouds supply 0.5 or 1.0 pressure scale heights. Omit for
        condensates.
    overwrite : bool, optional
        Download and rebuild the selected product even if cached.
    library_root : path-like, optional
        Base cache directory. Defaults to :func:`speclib.utils.get_library_root`.

    Returns
    -------
    pathlib.Path
        Directory containing the selected archive and its spectral index.
    """
    from .utils import get_library_root

    product, digest = _product(cloud_model, mixing_length)
    root = get_library_root() if library_root is None else Path(library_root)
    cache = root.expanduser() / "sphinx-ii" / "v3"
    db = cache / f"{product}.sqlite"
    if db.is_file() and not overwrite:
        return cache
    cache.mkdir(parents=True, exist_ok=True)
    filename = f"{product}.7z"
    with TemporaryDirectory(dir=cache) as tmp:
        stage = Path(tmp)
        archives = pooch.create(
            path=stage if overwrite else cache,
            base_url="https://zenodo.org/records/18476556/files/",
            registry={filename: f"md5:{digest}"},
            retry_if_failed=_DOWNLOAD_RETRIES,
        )
        downloader = pooch.HTTPDownloader(timeout=(30, 180), progressbar=True)
        try:
            archive = Path(archives.fetch(filename, downloader=downloader))
        except RequestException as exc:
            raise RuntimeError(
                f"Unable to download SPHINX II V3 archive {filename} from Zenodo "
                f"after {_DOWNLOAD_RETRIES + 1} attempts. Retry when Zenodo is "
                f"reachable. Last error: {exc}"
            ) from exc
        _build_cache(archive, product, stage / "members", stage / db.name)
        if overwrite:
            archive.replace(cache / filename)
        (stage / db.name).replace(db)
    return cache


@lru_cache(maxsize=12)
def _inventory(db, product, signature):
    with closing(sqlite3.connect(db)) as conn:
        return {_coordinates(member, product): member
                for member, in conn.execute("SELECT member FROM spectra ORDER BY member")}


def _cache_key(cloud_model, mixing_length, library_root=None):
    product, _ = _product(cloud_model, mixing_length)
    cache = download_sphinx_ii_grid(cloud_model, mixing_length=mixing_length, library_root=library_root)
    db = cache / f"{product}.sqlite"
    stat = db.stat()
    return db, product, (stat.st_ino, stat.st_mtime_ns, stat.st_size)


def available_sphinx_ii_models(cloud_model, *, mixing_length=None, library_root=None):
    """List native SPHINX II models in one V3 archive.

    Select the cloud treatment, mixing length and cache root as for
    :func:`download_sphinx_ii_grid`. The first call can download the archive.

    Returns
    -------
    dict
        Independent mapping from (temperature in K, log g in cgs, [M/H],
        C/O, log opacity) to member paths. The last coordinate is ``None``
        for condensates or log₁₀ of the gray opacity in cm²/g.
    """
    return _inventory(*_cache_key(cloud_model, mixing_length, library_root)).copy()


@lru_cache(maxsize=64)
def _slice_members(cache_key, co_ratio, cloud_opacity):
    inventory = _inventory(*cache_key)
    members = {key[:3]: member for key, member in inventory.items()
               if key[3:] == (co_ratio, cloud_opacity)}
    if not members:
        choices = sorted({key[3:] for key in inventory})
        raise ValueError(f"No SPHINX II slice with (co_ratio, cloud_opacity)="
                         f"{(co_ratio, cloud_opacity)} in {cache_key[1]}. Available: {choices}")
    points = np.array(sorted(members))
    axes = dict(zip(("grid_teffs", "grid_loggs", "grid_metallicities"),
                    (np.unique(axis) for axis in points.T)))
    return members, points, axes


class ModelSlice:
    """A fixed cloud, convection and C/O selection backed by one V3 archive."""

    def __init__(self, co_ratio, cloud_model, mixing_length, cloud_opacity):
        _product(cloud_model, mixing_length)
        if co_ratio is None:
            raise ValueError("Specify co_ratio for SPHINX II.")
        if cloud_model == "gray" and cloud_opacity not in (-32, -31, -30, -29, -28):
            raise ValueError("Specify gray cloud_opacity as log10 opacity in cm²/g (-32 to -28).")
        if cloud_model == "condensate" and cloud_opacity is not None:
            raise ValueError("cloud_opacity applies only to gray clouds.")
        cache_key = _cache_key(cloud_model, mixing_length)
        self.db, product, _ = cache_key
        self.members, self.points, self.axes = _slice_members(cache_key, co_ratio, cloud_opacity)
        self.parameters = dict(co_ratio=co_ratio, cloud_model=cloud_model,
                               mixing_length=mixing_length, cloud_opacity=cloud_opacity)
        self.meta = dict(source_library="sphinx-ii", source_release="V3", dataset_doi=DOI,
                         source_archive=f"{product}.7z", native_resolving_power=250,
                         wavelength_medium="unspecified", **self.parameters)

    def read(self, point):
        """Read the original wavelength (μm) and surface flux density (W/m²/m)."""
        name = self.members.get(tuple(point))
        if name is None:
            raise ValueError(f"Missing native corner model {tuple(point)} for SPHINX II {self.parameters}")
        with closing(sqlite3.connect(self.db)) as conn:
            data, = conn.execute("SELECT data FROM spectra WHERE member=?", (name,)).fetchone()
        return np.loadtxt(io.BytesIO(zlib.decompress(data)), unpack=True)


def select_slice(model_grid, co_ratio, cloud_model, mixing_length, cloud_opacity):
    """Resolve the fixed selection at the spectrum and grid entry points."""
    if model_grid == "sphinx-ii":
        return ModelSlice(co_ratio, cloud_model, mixing_length, cloud_opacity)
    if any(value is not None for value in (cloud_model, mixing_length, cloud_opacity)):
        raise ValueError("cloud_model, mixing_length and cloud_opacity apply only to sphinx-ii.")
    return None
