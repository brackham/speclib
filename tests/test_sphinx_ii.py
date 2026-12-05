"""Exercise V3 layouts and selection with small, offline solid 7z archives."""

from dataclasses import replace
import hashlib
import io
from itertools import product
import shutil

import astropy.units as u
import numpy as np
import pooch
import py7zr
import pytest

from speclib import (
    available_sphinx_ii_models, BinnedSpectralGrid, download_sphinx_ii_grid,
    Filter, InstrumentProfile, SED, SpectralGrid, Spectrum, utils,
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

    def transport(url, output, pooch):
        filename = url.rsplit("/", 1)[-1]
        assert url == f"https://zenodo.org/records/18476556/files/{filename}"
        calls.append(filename)
        shutil.copyfile(sources / filename, output)

    retrieve = pooch.retrieve
    monkeypatch.setattr(pooch, "retrieve", lambda **kw: retrieve(**kw, downloader=transport))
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


def test_sparse_grids_seds_and_resolution(archives):
    grid_args = dict(teff_bds=[2700, 2800], logg_bds=[4.5, 5.], mh_bds=[0., .25], **GRAY)
    grid = SpectralGrid(**grid_args)
    center, width = [1.2, 1.3]*u.um, [.04, .04]*u.um
    binned = BinnedSpectralGrid(**grid_args, center=center, width=width)
    assert set(grid.meta["source_files"]) == set(binned.meta["source_files"])
    assert len(grid.points) == len(binned.points) == len(grid.meta["source_files"]) == 7

    for retrieve in (lambda *p, **k: Spectrum.from_grid(*p, **GRAY, **k),
                     grid.get_spectrum, binned.get_spectrum):
        with pytest.raises(ValueError, match="corner"):
            retrieve(2750, 4.75, .125)
    for options in ({"co_ratio": .9}, {"cloud_opacity": -32}):
        with pytest.raises(ValueError, match="Available"):
            Spectrum.from_grid(*POINT, **dict(GRAY, **options))
    with pytest.raises(ValueError, match="outside slice range"):
        Spectrum.from_grid(2300, 4.5, 0., **GRAY)

    # The absent upper corner has a native neighbor on the same temperature
    # and gravity plane. All three interfaces use the same distance metric.
    point = (2790, 4.99, .13)
    spec = Spectrum.from_grid(*point, **GRAY, interpolate=False)
    grid_spec = grid.get_spectrum(*point, interpolate=False)
    assert grid_spec.meta["source_files"] == spec.meta["source_files"]
    assert (spec.meta["teff"], spec.meta["logg"], spec.meta["metallicity"]) == (2800, 5., 0.)
    np.testing.assert_allclose(grid_spec.flux, spec.flux)
    np.testing.assert_allclose(binned.get_spectrum(*point, interpolate=False), spec.bin(center, width).flux)

    full = Spectrum.from_grid(2650, 4.75, .125, **GRAY)
    assert len(full.meta["source_files"]) == 8
    np.testing.assert_allclose(full.flux.value, WAVE[::-1] * (40 - .5 + 4.75 + .125) * 1e-7)

    point = (2750, 4.5, .125)
    spec = Spectrum.from_grid(*point, **GRAY)
    grid_spec = grid.get_spectrum(*point)
    assert len(spec.meta["source_files"]) == 4
    assert spec.meta["source_files"] == grid_spec.meta["source_files"]
    np.testing.assert_allclose(spec.flux.value, WAVE[::-1] * (40 + .5 + 4.5 + .125) * 1e-7)
    np.testing.assert_allclose(grid_spec.flux, spec.flux)
    np.testing.assert_allclose(binned.get_spectrum(*point), spec.bin(center, width).flux)
    sed = SED.from_grid(*point, filters=[Filter("2MASS J")], **GRAY)
    np.testing.assert_allclose(sed.flux, SED(spec, [Filter("2MASS J")]).flux)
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
