import pytest

import astropy.units as u

from speclib import Spectrum, SED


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
