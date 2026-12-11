import copy
import warnings

import pytest
import numpy as np
import astropy.units as u

from speclib import utils
from speclib.core import Spectrum, SpectralGrid, BinnedSpectralGrid


@pytest.fixture(scope="module")
def spectral_grid():
    return SpectralGrid(
        teff_bds=(3000, 3000),
        logg_bds=(4.0, 4.5),
        metallicity_bds=(0.0, 0.0),
        model_grid="sphinx-i",
        co_ratio=0.5,
        wavelength=np.linspace(1.0, 2.0, 100) * u.micron,
    )


def test_spectral_grid_get_flux_nearest_exact_match(spectral_grid):
    spec_interp = spectral_grid.get_flux(3000, 4.0, 0.0, interpolate=True)
    spec_nearest = spectral_grid.get_flux(3000, 4.0, 0.0, interpolate=False)
    np.testing.assert_allclose(spec_interp.value, spec_nearest.value, rtol=1e-5)


def test_spectral_grid_get_flux_nearest_off_grid(spectral_grid):
    spec_nearest = spectral_grid.get_flux(3000, 4.25, 0.0, interpolate=False)
    spec_base = spectral_grid.get_flux(3000, 4.0, 0.0, interpolate=False)
    assert np.allclose(spec_nearest.value, spec_base.value)


def test_interpolated_vs_nearest_spectrum_differ(spectral_grid):
    spec_interp = spectral_grid.get_flux(3000, 4.25, 0.0, interpolate=True)
    spec_nearest = spectral_grid.get_flux(3000, 4.25, 0.0, interpolate=False)
    assert not np.allclose(spec_interp.value, spec_nearest.value)



def test_binned_grid_get_spectrum_nearest_off_grid(spectral_grid):
    center = np.linspace(1.0, 2.0, 6) * u.micron
    width = np.full_like(center, fill_value=(center[1] - center[0]))

    grid = BinnedSpectralGrid(
        teff_bds=(3000, 3000),
        logg_bds=(4.0, 4.5),
        metallicity_bds=(0.0, 0.0),
        center=center,
        width=width,
        model_grid="sphinx-i",
        co_ratio=0.5,
        wavelength=spectral_grid.wavelength,
    )

    spec_interp = grid.get_flux(3000, 4.25, 0.0, interpolate=True)
    spec_nearest = grid.get_flux(3000, 4.25, 0.0, interpolate=False)

    assert not np.allclose(spec_interp.value, spec_nearest.value)
    with pytest.warns(DeprecationWarning, match="get_flux"):
        old = grid.get_spectrum(3000, 4.25, 0., interpolate=False)
    np.testing.assert_array_equal(old, spec_nearest)
    old[:] = 0 * old.unit
    np.testing.assert_array_equal(grid.get_flux(3000, 4.25, 0., interpolate=False), spec_nearest)


def test_grid_flux_and_spectrum_retrieval(spectral_grid):
    grid = copy.deepcopy(spectral_grid)
    grid.wavelength = grid.wavelength.to(u.nm)
    grid.meta['nested'] = {'values': [1]}
    original_wave = grid.wavelength.copy()
    for interpolate in (True, False):
        flux = grid.get_flux(3000, 4.25, 0.0, interpolate)
        with warnings.catch_warnings():
            warnings.simplefilter('error', DeprecationWarning)
            spectrum = grid.get_spectrum(3000, 4.25, interpolate=interpolate, mh=0.0)
        assert isinstance(flux, u.Quantity)
        assert type(spectrum) is Spectrum
        assert spectrum.flux.unit == flux.unit
        assert spectrum.spectral_axis.unit == grid.wavelength.unit
        np.testing.assert_array_equal(spectrum.flux, flux)
        np.testing.assert_array_equal(spectrum.spectral_axis, original_wave)
        original_flux = flux.copy()
        spectrum.flux[0] += 1 * flux.unit
        spectrum.spectral_axis[0] *= .999
        spectrum.meta['nested']['values'].append(2)
        np.testing.assert_array_equal(grid.get_flux(3000, 4.25, 0.0, interpolate), original_flux)
        np.testing.assert_array_equal(grid.wavelength, original_wave)
        assert grid.meta['nested']['values'] == [1]


class _DummyInterpolator:
    def __init__(self, flux):
        self._flux = flux

    def __call__(self, point):
        return self._flux


def test_newera_flux_shape_is_1d():
    grid = SpectralGrid.__new__(SpectralGrid)
    grid.model_grid = "newera-jwst"
    grid.interpolator = _DummyInterpolator(np.array([[1.0, 2.0, 3.0]]))
    grid.points = np.array([[1500.0, 4.5, 0.0]])
    grid.data = np.array([[1.0, 2.0, 3.0]])
    grid.unit = u.erg / (u.s * u.cm**2 * u.AA)
    grid.wavelength = np.linspace(1.0, 3.0, 3) * u.AA
    grid.teff_bds = (1400.0, 1600.0)
    grid.logg_bds = (4.0, 5.0)
    grid.metallicity_bds = (-0.5, 0.5)
    grid.teffs = np.array([1500.0])
    grid.loggs = np.array([4.5])
    grid.metallicities = np.array([0.0])
    grid.fluxes = {1500.0: {4.5: {0.0: np.array([1.0, 2.0, 3.0]) * grid.unit}}}

    flux_interp = grid.get_flux(1500.0, 4.5, 0.0, interpolate=True)
    flux_nearest = grid.get_flux(1500.0, 4.5, 0.0, interpolate=False)

    assert flux_interp.shape == (3,)
    assert flux_nearest.shape == (3,)


@pytest.fixture
def mock_newera_grid(monkeypatch):
    teffs = np.array([2300.0, 2400.0])
    loggs = np.array([5.0])
    metallicities = np.array([0.0])

    grid_points = {
        "grid_teffs": teffs,
        "grid_loggs": loggs,
        "grid_metallicities": metallicities,
        "grid_alphas": np.array([0.0]),
    }

    monkeypatch.setitem(utils.GRID_POINTS, "newera-jwst", grid_points)

    wavelength = np.array([980.0, 990.0, 1000.0])

    def fake_load_wave(teff, logg, metallicity, alpha=0.0, grid_name="newera-jwst"):
        assert grid_name == "newera-jwst"
        if teff not in teffs or logg not in loggs or metallicity not in metallicities:
            raise utils._UnavailableModel("No matching native spectrum")
        return wavelength.copy()

    def fake_load_flux(teff, logg, metallicity, alpha=0.0, grid_name="newera-jwst"):
        assert grid_name == "newera-jwst"
        base = float(teff)
        return np.array([base, base + 10.0, base + 20.0])

    monkeypatch.setattr(utils, "load_newera_wavelength_array", fake_load_wave)
    monkeypatch.setattr(utils, "load_newera_flux_array", fake_load_flux)
    native_points = {(tt, gg) for tt in teffs for gg in loggs}
    monkeypatch.setattr(
        utils, "_find_newera_reduced_native_points",
        lambda ff, aa, name, points, **kw:
        (set(points) | {kw.get("exact_point")}) & native_points,
    )

    def nearest_model(name, alpha, query, axes):
        return tuple(utils.nearest(axis, value) for axis, value in zip(axes, query))

    monkeypatch.setattr(utils, "_nearest_reduced_model", nearest_model)

    return {
        "teffs": teffs,
        "loggs": loggs,
        "metallicities": metallicities,
        "wavelength": wavelength,
    }


def test_newera_spectrum_respects_interpolate_flag(mock_newera_grid):
    lower = Spectrum.from_grid(2300.0, 5.0, 0.0, model_grid="newera-jwst", interpolate=False)
    upper = Spectrum.from_grid(2400.0, 5.0, 0.0, model_grid="newera-jwst", interpolate=False)

    nearest = Spectrum.from_grid(2350.0, 5.0, 0.0, model_grid="newera-jwst", interpolate=False)
    interp = Spectrum.from_grid(2350.0, 5.0, 0.0, model_grid="newera-jwst", interpolate=True)

    np.testing.assert_allclose(nearest.flux.value, lower.flux.value)
    np.testing.assert_allclose(interp.flux.value, 0.5 * (lower.flux.value + upper.flux.value))
    assert not np.allclose(interp.flux.value, nearest.flux.value)


def test_from_grid_preserves_positional_wavelength_argument(mock_newera_grid):
    wavelength = np.array([985.0, 995.0]) * u.nm

    spectrum = Spectrum.from_grid(
        2300.0,
        5.0,
        0.0,
        0.0,
        wavelength,
        model_grid="newera-jwst",
    )

    np.testing.assert_allclose(
        spectrum.wavelength.to_value(u.nm), wavelength.to_value(u.nm)
    )


def test_newera_spectral_grid_respects_interpolate_flag(mock_newera_grid):
    grid = SpectralGrid(
        teff_bds=(2300.0, 2400.0),
        logg_bds=(5.0, 5.0),
        metallicity_bds=(0.0, 0.0),
        model_grid="newera-jwst",
    )

    lower = grid.get_flux(2300.0, 5.0, 0.0, interpolate=False)
    upper = grid.get_flux(2400.0, 5.0, 0.0, interpolate=False)
    nearest = grid.get_flux(2350.0, 5.0, 0.0, interpolate=False)
    interp = grid.get_flux(2350.0, 5.0, 0.0, interpolate=True)

    assert isinstance(nearest, u.Quantity)
    assert isinstance(interp, u.Quantity)

    np.testing.assert_allclose(nearest.value, lower.value)
    np.testing.assert_allclose(interp.value, 0.5 * (lower.value + upper.value))
    assert not np.allclose(interp.value, nearest.value)


@pytest.mark.parametrize("selector", ["newera-gaia", "newera-jwst", "newera-lowres"])
@pytest.mark.parametrize("teff, logg, expected_temperature_flux", [
    (7030, 5.0, 7000**2 + 0.15 * (7200**2 - 7000**2)),
    (7170, 5.0, 7000**2 + 0.85 * (7200**2 - 7000**2)),
    (7000, 4.25, 7000**2),
    (6700, 5.0, None),
    (7500, 5.0, None),
])
def test_from_grid_nonuniform_bounds(
    monkeypatch, selector, teff, logg, expected_temperature_flux
):
    """Exercise bracketing, fixed axes, and out-of-range errors."""
    teffs = np.array([6800, 6900, 7000, 7200, 7400])
    loggs = np.array([4.0, 5.0])
    metallicities = np.array([-0.5, 0.0])
    monkeypatch.setitem(utils.GRID_POINTS, selector, {
        "grid_teffs": teffs,
        "grid_loggs": loggs,
        "grid_metallicities": metallicities,
        "grid_alphas": np.array([0.0]),
    })

    def load_wave(tt, gg, ff, alpha=0.0, grid_name=selector):
        if tt not in teffs or gg not in loggs or ff not in metallicities:
            raise utils._UnavailableModel("No matching native spectrum")
        return np.array([980.0, 990.0, 1000.0])

    def load_flux(tt, gg, ff, alpha=0.0, grid_name=selector):
        # Curvature distinguishes true interpolation from endpoint clamping
        # caused by choosing both temperatures below or above the query.
        return tt**2 + 100 * gg + 10 * ff + np.arange(3)

    monkeypatch.setattr(utils, "load_newera_wavelength_array", load_wave)
    monkeypatch.setattr(utils, "load_newera_flux_array", load_flux)
    native_points = {(tt, gg) for tt in teffs for gg in loggs}
    monkeypatch.setattr(
        utils, "_find_newera_reduced_native_points",
        lambda ff, aa, name, points, **kw:
        (set(points) | {kw.get("exact_point")}) & native_points,
    )
    if expected_temperature_flux is None:
        with pytest.raises(ValueError, match="outside"):
            Spectrum.from_grid(teff, logg, 0.0, model_grid=selector)
        return
    spectrum = Spectrum.from_grid(teff, logg, 0.0, model_grid=selector)
    np.testing.assert_allclose(
        spectrum.flux.to_value(u.W / (u.m**2 * u.nm)),
        expected_temperature_flux + 100 * logg + np.arange(3),
    )


@pytest.mark.parametrize("grid_class", (SpectralGrid, BinnedSpectralGrid))
def test_removed_grid_alias_rejects_before_loading(grid_class):
    options = {}
    if grid_class is BinnedSpectralGrid:
        options = {"center": [1.5] * u.micron, "width": [0.2] * u.micron}
    with pytest.raises(ValueError, match="'sphinx'.*'sphinx-i'"):
        grid_class((3000, 3000), (4., 4.5), mh_bds=(0., 0.),
                   model_grid="sphinx", co_ratio=0.5, **options)


def test_retrieval_detaches_native_flux_and_records_actual_parameters(spectral_grid):
    grid = spectral_grid
    for interpolate, logg in ((True, 4.25), (False, 4.0)):
        point = (3000., 4.25, 0.)
        spectrum = grid.get_spectrum(*point, interpolate=interpolate)
        assert spectrum.meta["logg"] == logg
        assert spectrum.meta["co_ratio"] == 0.5
        assert spectrum.meta["metallicity"] == 0.
        flux = grid.get_flux(*point, interpolate=interpolate)
        flux[:] = 0 * flux.unit
        np.testing.assert_array_equal(grid.get_flux(*point, interpolate=interpolate), spectrum.flux)


def test_one_sided_library_crop_and_axis_ownership():
    options = dict(model_grid="sphinx-i", co_ratio=0.5)
    spec = Spectrum.from_grid(3000, 4., 0., **options)
    crop = Spectrum.from_grid(3000, 4., 0., wl_min=spec.wavelength[1], **options)
    np.testing.assert_array_equal(crop.wavelength, spec.wavelength[1:])
    assert not np.shares_memory(spec.grid_teffs, crop.grid_teffs)
    # A different library selection must not replace another instance's axes.
    with pytest.raises(FileNotFoundError):
        Spectrum.from_grid(1000., 3., 0., model_grid="drift-phoenix")
    np.testing.assert_array_equal(spec.grid_teffs, [3000.])


def test_inapplicable_physical_selection_before_io():
    with pytest.raises(ValueError, match="co_ratio"):
        Spectrum.from_grid(4000, 4.5, co_ratio=.5)
