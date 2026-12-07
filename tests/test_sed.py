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

    with pytest.warns(DeprecationWarning, match="'sphinx'.*'sphinx-i'") as caught:
        legacy = SED.from_grid(
            3000, 4., mh=0., filters=[filt], model_grid="sphinx", co_ratio=0.5
        )
    assert len(caught) == 1
    assert legacy.model_grid == sed.model_grid == "sphinx-i"
    assert legacy.meta == sed.meta
    assert (legacy.flux == sed.flux).all()

    unlabeled = Spectrum(spectral_axis=spec.wavelength, flux=spec.flux)
    with pytest.warns(DeprecationWarning, match="'sphinx'.*'sphinx-i'"):
        assert SED(unlabeled, [filt], model_grid="sphinx").model_grid == "sphinx-i"


def test_sed_from_spectrum_with_legacy_selector(j_filter):
    spec = Spectrum.from_grid(3000, 4., mh=0., model_grid="sphinx-i", co_ratio=0.5)
    # A previously saved speclib spectrum records the old selector in both places.
    spec.model_grid = spec.meta["source_library"] = "sphinx"
    with pytest.warns(DeprecationWarning, match="'sphinx'.*'sphinx-i'"):
        sed = SED(spec, [j_filter])
    assert sed.model_grid == sed.meta["source_library"] == "sphinx-i"
    assert spec.meta["source_library"] == "sphinx"
