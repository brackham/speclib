from itertools import product

import astropy.units as u
from astropy.io import fits
import numpy as np
import pytest

from speclib import Filter, SED, SEDGrid, Spectrum


def test_sed_from_spectrum(j_filter):
    spec = Spectrum.from_grid(
        3000, 4.0, 0.0, model_grid="sphinx-i", co_ratio=0.5
    )
    filt = j_filter
    sed = SED(spec, [filt])
    assert sed.flux.unit.is_equivalent(u.erg / (u.cm**2 * u.s * u.AA))

    with pytest.raises(ValueError, match="Conflicting model identities"):
        SED(spec, [filt], model_grid="phoenix-aces")
    unlabeled = Spectrum(spectral_axis=spec.wavelength, flux=spec.flux)
    assert SED(unlabeled, [filt]).model_grid is None
    assert SED(unlabeled, [filt], model_grid="custom").meta["source_library"] == "custom"


def test_sed_from_spectrum_with_legacy_selector(j_filter):
    spec = Spectrum.from_grid(3000, 4., mh=0., model_grid="sphinx-i", co_ratio=0.5)
    # A previously saved speclib spectrum records the old selector in both places.
    spec.model_grid = spec.meta["source_library"] = "sphinx"
    sed = SED(spec, [j_filter])
    assert sed.model_grid == sed.meta["source_library"] == "sphinx-i"
    assert spec.meta["source_library"] == "sphinx"


def test_phoenix_sed_grid_matches_independent_band_means(svo_cache, monkeypatch):
    """Compare filtering before/after interpolation to a known color gradient."""
    monkeypatch.setenv("SPECLIB_LIBRARY_PATH", str(svo_cache))
    library = svo_cache / "phoenix"
    library.mkdir()
    wave = np.linspace(3000., 16000., 81)
    fits.writeto(library / "WAVE_PHOENIX-ACES-AGSS-COND-2011.fits", wave)
    bounds = ((3500, 3600), (4., 4.5), (-.5, -0.0))

    def density(wavelength, teff, logg, metallicity):
        # Linear on each stellar axis, including a mixed term. F_lambda per AA.
        t, g = (teff - 3500) / 100, (logg - 4.) / .5
        return 1e-9 * (2 + t + g * metallicity + (1 + t*g*metallicity) * wavelength / 1e4)

    for t, g, m in product(*bounds):
        name = f"lte{t:05d}-{g:.2f}{m:+.1f}.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits"
        fits.writeto(library / name, density(wave, t, g, m) * 1e8)  # FITS flux per cm

    query = (3530, 4.35, -.2)
    filters = [Filter("SLOAN/SDSS.g"), Filter("2MASS/2MASS.J")]
    # Two-point Gauss quadrature is exact for the cubic integrand on each
    # linear response interval. SDSS counts photons and the 2MASS RSR is preweighted.
    expected = []
    for band, photon in zip(filters, (True, False)):
        x = band.response.wavelength.to_value(u.AA)
        dx = np.diff(x)
        mid = (x[1:] + x[:-1]) / 2
        nodes = mid + np.array([[-1.], [1.]]) * dx / np.sqrt(12)
        weights = dx * np.interp(nodes, x, band.response.flux.value)
        if photon:
            weights *= nodes
        expected.append(np.sum(weights * density(nodes, *query)) / weights.sum())

    grid = SEDGrid(*bounds, filters=filters)
    sed = SED.from_grid(*query, filters=filters)
    unit = u.erg / (u.s * u.cm**2 * u.AA)
    for flux in (grid.get_flux(*query), sed.flux):
        np.testing.assert_allclose(flux.to_value(unit), expected, rtol=2e-14, atol=0)
