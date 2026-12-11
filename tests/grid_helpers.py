"""Small spectral grids for tests of operations on already-loaded models."""

from unittest.mock import patch

from speclib import SpectralGrid, Spectrum


def make_grid(spectrum, second_flux=None):
    """Build a two-temperature grid, substituting only the model spectra."""
    if second_flux is None:
        second_flux = 2 * spectrum.flux
    fluxes = {3000: spectrum.flux, 3100: second_flux}

    def load(teff, logg, metallicity, **kwargs):
        return Spectrum(spectral_axis=spectrum.wavelength.copy(), flux=fluxes[teff].copy())

    with patch.object(Spectrum, "from_grid", side_effect=load):
        grid = SpectralGrid((3000, 3100), (4., 4.), (0., 0.))
    grid.meta["nested"] = {"values": [1, 2]}
    return grid
