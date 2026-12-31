"""Exercise V3 layouts and selection with small, offline solid 7z archives."""

from dataclasses import replace
import hashlib
import io
from itertools import product
from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pooch
import py7zr
import pytest
import requests

from speclib import (
    available_sphinx_ii_models, BinnedSpectralGrid, download_sphinx_ii_grid,
    InstrumentProfile, SED, SpectralGrid, Spectrum, utils,
)
from speclib import _sphinx_ii as v3


WAVE = np.linspace(1.6, 1.0, 601)
POINT = (2700, 4.5, 0.0)
GRAY = dict(model_grid="sphinx-ii", co_ratio=0.5, cloud_model="gray",
            mixing_length=0.5, cloud_opacity=-29)


def _write_models(archive, directory, prefix, offset):
    for t, g, m in product((2600, 2700, 2800), (4.5, 5.0), (0., .25)):
        if (t, g, m) == (2800, 5., .25):
            continue
        name = f"{prefix}Teff_{t:.1f}_logg_{g}_logZ_{m:+}_CtoO_0.5_spectra.txt"
        flux = WAVE * (offset + (t - 2700)/100 + g + m)
        f = io.StringIO()
        np.savetxt(f, np.column_stack((WAVE, flux)), header="Wavelength [um]       F [W/m2/m]")
        archive.writestr(f.getvalue(), f"{directory}/{name}")


@pytest.fixture
def archives(tmp_path, monkeypatch):
    # Substitute only the transport and the fixture digests. Pooch still
    # verifies the downloaded bytes and uses its normal cache semantics.
    sources = tmp_path / "upstream"
    sources.mkdir()
    calls = []
    for (family, mlt), (name, _) in v3.PRODUCTS.copy().items():
        path = sources / f"{name}.7z"
        with py7zr.SevenZipFile(path, "w") as archive:
            if family == "condensate":
                _write_models(archive, f"{name}/SPECTRA", "", 10)
            elif mlt == 1.:
                _write_models(archive, f"{name}/SPECTRA", "Cldlog_-29_", 20)
            else:
                _write_models(archive, f"{name}/SPECTRA", "Cld_-28.0_", 30)
                _write_models(archive, f"{name}/cloud_-29_mlt_0.5/SPECTRA", "", 40)
            archive.writestr("profile", f"{name}/ATMS/example.txt")
        monkeypatch.setitem(v3.PRODUCTS, (family, mlt), (name, hashlib.md5(path.read_bytes()).hexdigest()))

    def transport(url, *, timeout, stream):
        filename = url.rsplit("/", 1)[-1]
        assert url == f"https://zenodo.org/records/18476556/files/{filename}"
        assert timeout == (30, 180)
        assert stream
        calls.append(filename)
        data = (sources / filename).read_bytes()
        response = requests.Response()
        response.status_code = 200
        response.headers["Content-Length"] = str(len(data))
        response.raw = io.BytesIO(data)
        return response

    monkeypatch.setattr(requests, "get", transport)
    monkeypatch.setattr(pooch.core, "time", SimpleNamespace(sleep=lambda _: None))
    monkeypatch.setattr(utils, "get_library_root", lambda: tmp_path / "library")
    return sources, calls


@pytest.mark.parametrize("family,mlt,opacity,offset", [
    ("condensate", None, None, 10), ("gray", 1., -29, 20),
    ("gray", .5, -28, 30), ("gray", .5, -29, 40),
])
def test_archive_spectra_and_provenance(archives, family, mlt, opacity, offset):
    models = available_sphinx_ii_models(family, mixing_length=mlt)
    name = models[(*POINT, .5, opacity)]
    kw = dict(GRAY, cloud_model=family, mixing_length=mlt, cloud_opacity=opacity)
    spec = Spectrum.from_grid(*POINT, **kw)
    np.testing.assert_allclose(spec.wavelength.to_value(u.AA), WAVE[::-1] * 1e4)
    flux_unit = u.erg / (u.s * u.cm**2 * u.AA)
    np.testing.assert_allclose(spec.flux.to_value(flux_unit), WAVE[::-1] * (offset + 4.5) * 1e-7)
    assert spec.model_grid == spec.meta["source_library"] == "sphinx-ii"
    assert spec.meta["source_release"] == "V3"
    assert spec.meta["source_archive"] == archives[1][0]
    assert spec.meta["dataset_doi"] == "10.5281/zenodo.18476556"
    assert spec.meta["source_files"] == (name,)
    assert spec.meta["metallicity_type"] == "mh"
    assert spec.meta["wavelength_medium"] == "unspecified"
    for key in ("co_ratio", "cloud_model", "cloud_opacity", "mixing_length"):
        assert spec.meta[key] == kw[key]
    assert spec.select_wavelength(1.1*u.um, 1.2*u.um).meta == spec.meta
    assert len(archives[1]) == 1


def test_refresh_integrity_and_atomic_cache(archives, monkeypatch):
    sources, calls = archives
    cache = download_sphinx_ii_grid("gray", mixing_length=.5)
    assert cache == utils.get_library_root() / "sphinx-ii" / "v3"
    original = Spectrum.from_grid(*POINT, **GRAY)
    name, = calls
    download_sphinx_ii_grid("gray", mixing_length=.5, overwrite=True)
    assert calls == [name, name]
    original_bytes = (sources / name).read_bytes()
    (sources / name).write_bytes(b"truncated")
    with pytest.raises(ValueError, match="hash"):
        download_sphinx_ii_grid("gray", mixing_length=.5, overwrite=True)
    (sources / name).write_bytes(original_bytes)

    real_list = py7zr.SevenZipFile.list
    def unsafe_listing(archive):
        entries = real_list(archive)
        return [*entries, replace(entries[0], filename="../escape.txt")]

    monkeypatch.setattr(py7zr.SevenZipFile, "list", unsafe_listing)
    with pytest.raises(ValueError, match="Unsafe"):
        download_sphinx_ii_grid("gray", mixing_length=.5, overwrite=True)
    assert (cache / name).read_bytes() == original_bytes
    np.testing.assert_array_equal(Spectrum.from_grid(*POINT, **GRAY).flux, original.flux)
    assert not list(cache.glob("tmp*"))


def test_download_retries_interrupted_stream_and_reuses_cache(archives, monkeypatch, capsys):
    sources, calls = archives
    get = requests.get

    def interrupted_content(*, chunk_size):
        yield b"partial archive"
        raise requests.exceptions.ConnectionError("connection lost during transfer")

    def interrupt_first_download(*args, **kwargs):
        response = get(*args, **kwargs)
        if len(calls) == 1:
            response.iter_content = interrupted_content
        return response

    monkeypatch.setattr(requests, "get", interrupt_first_download)
    cache = download_sphinx_ii_grid("condensate")
    filename = "SPHINXII_condcloud.7z"
    database = cache / "SPHINXII_condcloud.sqlite"
    assert calls == [filename, filename]
    assert (cache / filename).read_bytes() == (sources / filename).read_bytes()
    assert "100%" in capsys.readouterr().err
    assert download_sphinx_ii_grid("condensate") == cache
    database.unlink()
    assert download_sphinx_ii_grid("condensate") == cache
    assert database.is_file()
    assert calls == [filename, filename]
    assert set(cache.iterdir()) == {cache / filename, database}


@pytest.mark.parametrize("overwrite", [False, True])
def test_download_reports_exhausted_retries_and_preserves_cache(archives, monkeypatch, overwrite):
    _, calls = archives
    cache = utils.get_library_root() / "sphinx-ii" / "v3"
    if overwrite:
        download_sphinx_ii_grid("condensate")
        calls.clear()
    cached_files = {path.name: path.read_bytes() for path in cache.glob("*")}

    def time_out(url, *, timeout, stream):
        assert timeout == (30, 180)
        calls.append(url)
        raise requests.exceptions.ReadTimeout("Zenodo read timed out")

    monkeypatch.setattr(requests, "get", time_out)
    with pytest.raises(RuntimeError, match="SPHINX II V3 archive SPHINXII_condcloud.7z") as exc:
        download_sphinx_ii_grid("condensate", overwrite=overwrite)
    assert "after 3 attempts" in str(exc.value)
    assert "Zenodo read timed out" in str(exc.value)
    assert isinstance(exc.value.__cause__, requests.exceptions.ReadTimeout)
    assert calls == ["https://zenodo.org/records/18476556/files/SPHINXII_condcloud.7z"] * 3
    assert {path.name: path.read_bytes() for path in cache.iterdir()} == cached_files


@pytest.mark.parametrize("options,match", [
    ({"cloud_model": None}, "cloud_model"), ({"mixing_length": None}, "mixing_length"),
    ({"alpha": .5}, "alpha-enhancement"),
    ({"cloud_opacity": 1e-29}, "log10"), ({"co_ratio": None}, "co_ratio"),
    ({"cloud_model": "condensate"}, "mixing_length"),
    ({"cloud_model": "condensate", "mixing_length": None}, "cloud_opacity"),
    ({"model_grid": "sphinx-i"}, "only to sphinx-ii"),
    ({"feh": 0.}, "uses \\[M/H\\]"),
])
def test_incompatible_selection(options, match):
    with pytest.raises(ValueError, match=match):
        Spectrum.from_grid(2700, 4.5, **dict(GRAY, **options))


def test_sparse_grids_seds_and_resolution(archives, j_filter):
    grid_args = dict(teff_bds=[2700, 2800], logg_bds=[4.5, 5.], mh_bds=[0., .25], **GRAY)
    grid = SpectralGrid(**grid_args)
    center, width = [1.2, 1.3]*u.um, [.04, .04]*u.um
    binned = BinnedSpectralGrid(**grid_args, center=center, width=width)
    assert set(grid.meta["source_files"]) == set(binned.meta["source_files"])
    assert len(grid.points) == len(binned.points) == len(grid.meta["source_files"]) == 7

    for retrieve in (lambda *p, **k: Spectrum.from_grid(*p, **GRAY, **k),
                     grid.get_spectrum, binned.get_flux):
        with pytest.raises(ValueError, match="corner"):
            retrieve(2750, 4.75, .125, interpolate=True)
    for options in ({"co_ratio": .9}, {"cloud_opacity": -32}):
        with pytest.raises(ValueError, match="Available"):
            Spectrum.from_grid(*POINT, **dict(GRAY, **options))
    with pytest.raises(ValueError, match="outside slice range"):
        Spectrum.from_grid(2300, 4.5, 0., **GRAY)

    # The absent upper corner has a native neighbor on the same temperature
    # and gravity plane. All three interfaces use the same distance metric.
    point = (2790, 4.99, .13)
    with pytest.warns(UserWarning, match="No sphinx-ii model available at Teff=2790.0"):
        spec = Spectrum.from_grid(*point, **GRAY, interpolate=False)
    with pytest.warns(UserWarning, match="No sphinx-ii model available at Teff=2790.0"):
        grid_spec = grid.get_spectrum(*point, interpolate=False)
    assert grid_spec.meta["source_files"] == spec.meta["source_files"]
    assert (spec.meta["teff"], spec.meta["logg"], spec.meta["metallicity"]) == (2800, 5., 0.)
    np.testing.assert_allclose(grid_spec.flux, spec.flux)
    np.testing.assert_allclose(binned.get_flux(*point, interpolate=False), spec.bin(center, width).flux)

    full = Spectrum.from_grid(2650, 4.75, .125, **GRAY, interpolate=True)
    assert len(full.meta["source_files"]) == 8
    np.testing.assert_allclose(full.flux.value, WAVE[::-1] * (40 - .5 + 4.75 + .125) * 1e-7)

    point = (2750, 4.5, .125)
    spec = Spectrum.from_grid(*point, **GRAY, interpolate=True)
    grid_spec = grid.get_spectrum(*point, interpolate=True)
    assert len(spec.meta["source_files"]) == 4
    assert spec.meta["source_files"] == grid_spec.meta["source_files"]
    np.testing.assert_allclose(spec.flux.value, WAVE[::-1] * (40 + .5 + 4.5 + .125) * 1e-7)
    np.testing.assert_allclose(grid_spec.flux, spec.flux)
    np.testing.assert_allclose(binned.get_flux(*point, interpolate=True), spec.bin(center, width).flux)
    sed = SED.from_grid(*point, filters=[j_filter], **GRAY, interpolate=True)
    np.testing.assert_allclose(sed.flux, SED(spec, [j_filter]).flux)
    assert sed.meta == spec.meta
    assert grid.set_spectral_resolving_power(20).meta == grid.meta
    profile = InstrumentProfile(
        mode="test/sphinx", wavelength=[1., 1.6]*u.um, resolving_power=[300., 300.],
        valid_intervals=[[1.15, 1.4]]*u.um, source="test", source_url="test",
        calibration_version="fixture", assumptions=("Gaussian line-spread function",), quality="nominal",
    )
    for source in (spec, grid):
        with pytest.raises(ValueError, match="native resolving power is insufficient"):
            source.observed_by(profile)
        with pytest.warns(UserWarning, match="Finite native resolution"):
            observed = source.observed_by(replace(profile, resolving_power=[50., 50.]))
        assert observed.meta["source_files"] == source.meta["source_files"]
