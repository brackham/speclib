import numpy as np
import astropy.units as u
import pytest

from speclib import BinnedSpectralGrid, SEDGrid, SpectralGrid, Spectrum


def test_spectral_grid_clips_bounds_to_available_grid():
    with pytest.warns(UserWarning) as warnings:
        grid = SpectralGrid(
            teff_bds=(2800.0, 3400.0),
            logg_bds=(3.5, 5.5),
            metallicity_bds=(-0.5, 0.5),
            model_grid="sphinx-i",
            co_ratio=0.5,
            wavelength=np.linspace(1.0, 2.0, 10) * u.micron,
        )

    messages = {str(record.message) for record in warnings}

    assert (
        "teff_bds (2800.0, 3400.0) truncated to valid range (3000.0, 3000.0)"
        in messages
    )
    assert (
        "logg_bds (3.5, 5.5) truncated to valid range (4.0, 4.5)" in messages
    )
    assert (
        "metallicity_bds (-0.5, 0.5) truncated to valid range (0.0, 0.0)" in messages
    )

    assert grid.teff_bds == (3000.0, 3000.0)
    assert grid.logg_bds == (4.0, 4.5)
    assert grid.metallicity_bds == (0.0, 0.0)

    # Ensure the grid still loads spectra covering the truncated range.
    assert np.array_equal(grid.teffs, np.array([3000.0]))
    assert np.array_equal(grid.loggs, np.array([4.0, 4.5]))
    assert np.array_equal(grid.metallicities, np.array([0.0]))


@pytest.mark.parametrize("grid_class", [SpectralGrid, BinnedSpectralGrid, SEDGrid])
@pytest.mark.parametrize("bounds", [(3600., 3500.), (np.nan, 3500.)])
def test_invalid_bounds_before_model_loading(grid_class, bounds):
    options = {}
    if grid_class is BinnedSpectralGrid:
        options.update(center=[5000.] * u.AA, width=[2.] * u.AA)
    elif grid_class is SEDGrid:
        options["filters"] = []
    with pytest.raises(ValueError, match="teff_bds"):
        grid_class(bounds, (4., 4.), (0., 0.), **options)


def test_grid_rejects_equal_length_shifted_axes(monkeypatch):
    def load(cls, teff, logg, metallicity, **kwargs):
        wave = (np.arange(3.) + teff) * u.AA
        return cls(spectral_axis=wave, flux=np.ones(3) * u.Jy)
    monkeypatch.setattr(Spectrum, "from_grid", classmethod(load))
    with pytest.raises(ValueError, match="wavelength axis"):
        SpectralGrid((3500, 3600), (4., 4.), (0., 0.))
