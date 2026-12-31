"""Foreground screens, wavelength coverage and source-dependent photometry."""

from types import SimpleNamespace

import astropy.units as u
from astropy.modeling.models import BlackBody
from astropy.nddata import InverseVariance, StdDevUncertainty, UnknownUncertainty, VarianceUncertainty
import dust_extinction
from dust_extinction.parameter_averages import CCM89, F99, G23, O94
import numpy as np
import pytest

from grid_helpers import make_grid
from speclib import (
    Filter, SED, SpecificIntensitySpectrum, Spectrum, apply_filter, band_extinction,
    extinction_curve,
)

FLAM = u.erg / (u.s * u.cm**2 * u.AA)


@pytest.mark.parametrize("law", [G23, F99, CCM89, O94])
def test_backend_normalization_and_limits(law):
    low, high = (0.0912, 32.) if law is G23 else (0.1, 1 / .3)
    wave = [high, 1.5, .55, .2175, low] * u.um
    for rv in law.Rv_range:
        model = law(Rv=rv)
        expected = model(wave)
        curve = extinction_curve(wave.to(u.nm), rv=rv * u.one, law=law.name)
        assert curve.unit == u.one
        np.testing.assert_allclose(curve.value, expected, rtol=2e-14)
        spec = Spectrum(spectral_axis=wave, flux=np.ones(5) * u.Jy)
        dusty = spec.redden(ebv=.2, rv=rv, law=law.name)
        np.testing.assert_allclose(dusty.flux.value, model.extinguish(wave, Ebv=.2), rtol=3e-14)
    for outside in (low - 1e-8, high + 1e-8):
        with pytest.raises(ValueError, match=law.name):
            extinction_curve(outside * u.um, law=law.name)
    with pytest.raises(ValueError, match="rv"):
        spec.redden(av=0, rv=law.Rv_range[1] + .01, law=law.name)


def test_unit_invariance_at_discontinuous_joins():
    # Use the backend's native coordinate to specify which side owns each
    # boundary. Include nearby values to check that the jumps are preserved.
    x = np.outer([1.1, 3.3, 8.], [1 - 1e-10, 1., 1 + 1e-10]).ravel()
    wave = (1 / x) * u.um
    for law in (CCM89, O94):
        expected = law(Rv=6.)(x / u.um)
        for unit in (u.um, u.nm, u.AA):
            actual = extinction_curve(wave.to(unit), rv=6., law=law.name)
            np.testing.assert_allclose(actual.value, expected, rtol=2e-14)


def test_invalid_parameters_and_units():
    spec = Spectrum(spectral_axis=[.35, .55] * u.um, flux=[1, 2] * FLAM)
    for args in ({}, dict(av=0, ebv=0), dict(av=-1), dict(ebv=np.nan),
                 dict(av=np.inf), dict(av=[1]), dict(av=True), dict(av=0, rv=2.2),
                 dict(av=0, rv=np.nan), dict(av=0, law="other"), dict(av=0, on_invalid="clip")):
        with pytest.raises(ValueError):
            spec.deredden(**args)
    for args in (dict(av=1 * u.m), dict(ebv=.3 * u.one), dict(av=0, rv=3 * u.mag)):
        with pytest.raises(u.UnitsError):
            spec.redden(**args)
    with pytest.raises(TypeError, match="Quantity"):
        extinction_curve(.55)
    with pytest.raises(u.UnitsError):
        extinction_curve(1 * u.s)
    with pytest.raises(ValueError, match="positive"):
        extinction_curve([0, np.nan] * u.um)
    with pytest.raises(ValueError, match="transmission"):
        spec.deredden(av=1.e4)


def test_zero_extinction_preserves_even_unsupported_samples():
    spec = Spectrum(spectral_axis=[500, 1200, 4500] * u.AA, flux=[1, 2, 3] * FLAM,
                    mask=[True, False, False], meta={"nested": [1]})
    result = spec.redden(av=0)
    np.testing.assert_array_equal(result.flux, spec.flux)
    assert result.meta == spec.meta
    result.flux[0] = 0 * FLAM
    result.mask[0] = False
    result.meta["nested"].append(2)
    assert spec.flux[0] == 1 * FLAM and spec.mask[0] and spec.meta["nested"] == [1]
    grid = make_grid(spec)
    clone = grid.deredden(ebv=0 * u.mag)
    np.testing.assert_array_equal(clone.data, grid.data)
    assert not np.shares_memory(clone.data, grid.data)


@pytest.mark.parametrize("kind,power", [
    (StdDevUncertainty, 1), (VarianceUncertainty, 2), (InverseVariance, -2),
])
def test_fixed_screen_uncertainties_and_round_trip(kind, power):
    wave = [910, 780, 490, 400] * u.nm
    spec = Spectrum(spectral_axis=wave, flux=[5, 0, 1, 2] * u.Jy,
                    uncertainty=kind([1., 2., 3., 4.]), mask=[False, True, False, False],
                    meta={"source_library": "phoenix-aces", "nested": {"a": [1]},
                          "valid_intervals": [[390, 510], [750, 920]] * u.nm})
    dusty = spec.redden(ebv=100 * u.mmag)
    transmission = G23(renorm=True).extinguish(wave, Av=.31)
    assert dusty.model_grid == spec.model_grid
    assert dusty.spectral_axis.unit == u.nm and dusty.flux.unit == u.Jy
    np.testing.assert_array_equal(dusty.spectral_axis, wave)
    np.testing.assert_array_equal(dusty.mask, spec.mask)
    np.testing.assert_array_equal(dusty.valid_intervals, spec.valid_intervals)
    np.testing.assert_allclose(dusty.flux, spec.flux * transmission, rtol=5e-15)
    assert dusty.uncertainty.unit == spec.uncertainty.unit
    assert dusty.uncertainty.parent_nddata is dusty
    np.testing.assert_allclose(dusty.uncertainty.array,
                               spec.uncertainty.array * transmission**power, rtol=5e-15)
    recovered = dusty.deredden(av=.31 * u.mag)
    np.testing.assert_allclose(recovered.flux, spec.flux, rtol=5e-15)
    np.testing.assert_allclose(recovered.uncertainty.array, spec.uncertainty.array, rtol=5e-15)
    first, second = recovered.meta["extinction"]
    assert (first["operation"], second["operation"]) == ("redden", "deredden")
    assert first["law"] == "G23" and first["renorm"] and first["rv"] == 3.1
    assert first["dust_extinction_version"] == dust_extinction.__version__
    assert first["av"] == pytest.approx(.31) and first["ebv"] == pytest.approx(.1)
    assert len(dusty.meta["extinction"]) == 1 and "extinction" not in spec.meta
    recovered.meta["nested"]["a"].append(2)
    assert spec.meta["nested"]["a"] == [1]


def test_catalog_metadata_and_independent_arrays():
    spec = Spectrum(spectral_axis=[.45, .55] * u.um, flux=[1, 2] * FLAM,
                    meta={"extinction": {"catalog_av": .9}})
    spec.meta["original"] = spec.data
    dusty = spec.redden(av=.9)
    assert dusty.meta["extinction"][0] == spec.meta["extinction"]
    assert dusty.meta["extinction"][1]["av"] == .9
    np.testing.assert_array_equal(dusty.meta["original"], spec.data)
    assert not np.shares_memory(dusty.meta["original"], spec.data)


def test_specific_intensity_and_unsupported_uncertainty():
    wave = [4100, 5300, 7000] * u.AA
    spec = SpecificIntensitySpectrum(spectral_axis=wave, intensity=[1, 2, 3] * FLAM / u.sr,
                                     meta={"mu": .4})
    dusty = spec.redden(av=1.)
    assert type(dusty) is SpecificIntensitySpectrum and dusty.meta["mu"] == .4
    np.testing.assert_allclose(dusty.intensity, spec.intensity * G23().extinguish(wave, Av=1.))
    spec.uncertainty = UnknownUncertainty([1., 1., 1.])
    with pytest.raises(NotImplementedError, match="UnknownUncertainty"):
        spec.redden(av=1.)


def test_partial_coverage_intersects_detector_intervals():
    wave = [40, 10, 3, 2, 1, .1, .05] * u.um
    spec = Spectrum(spectral_axis=wave, flux=np.ones(7) * FLAM,
                    mask=[False, True, False, True, False, False, False],
                    uncertainty=StdDevUncertainty(np.ones(7)),
                    meta={"valid_intervals": [[.05, 1.1], [1.9, 40.]] * u.um})
    with pytest.raises(ValueError, match="G23"):
        spec.redden(av=.1)
    with pytest.warns(UserWarning, match="2 of 7"):
        result = spec.redden(av=.1, on_invalid="nan")
    np.testing.assert_allclose(result.valid_intervals.value, [[.0912, 1.1], [1.9, 32.]])
    np.testing.assert_array_equal(result.valid_mask, [False] + [True] * 5 + [False])
    np.testing.assert_array_equal(result.mask, spec.mask | ~result.valid_mask)
    np.testing.assert_array_equal(np.isnan(result.flux), ~result.valid_mask)
    np.testing.assert_array_equal(np.isnan(result.uncertainty.array), ~result.valid_mask)
    outside = Spectrum(spectral_axis=[35, 40] * u.um, flux=[1, 1] * FLAM)
    with pytest.raises(ValueError, match="outside"):
        outside.redden(av=1., on_invalid="nan")


def test_cropping_unsupported_samples_restores_instrument_matching():
    wave = np.geomspace(.05, 5., 20001) * u.um
    flux = (1 + .2 * np.sin(300 * np.log(wave.value))) * FLAM
    spec = Spectrum(spectral_axis=wave, flux=flux)
    limits = (.5 * u.um, 3. * u.um)
    centers = np.linspace(1.36, 1.44, 41) * u.um
    with pytest.warns(UserWarning, match="G23"):
        dusty = spec.redden(av=1., on_invalid="nan")
    with pytest.raises(ValueError, match="select the supported samples"):
        dusty.observed_by("jwst/niriss/soss/order1", wavelength=centers)
    actual = dusty.select_wavelength(*limits).observed_by("jwst/niriss/soss/order1", wavelength=centers)
    expected = spec.select_wavelength(*limits).redden(av=1.).observed_by(
        "jwst/niriss/soss/order1", wavelength=centers)
    np.testing.assert_allclose(actual.flux, expected.flux, rtol=1e-12)

    # Remaining unsupported samples stay masked, and so does a user's own mask.
    partial = dusty.select_wavelength(wave[0], limits[1])
    np.testing.assert_array_equal(partial.mask, np.isnan(partial.flux))
    assert partial.mask.any()
    spec.mask = wave == wave[15000]
    with pytest.warns(UserWarning, match="G23"):
        masked = spec.redden(av=1., on_invalid="nan").select_wavelength(*limits)
    assert masked.mask.sum() == 1
    with pytest.raises(NotImplementedError, match="masked"):
        masked.observed_by("jwst/niriss/soss/order1", wavelength=centers)


def test_shared_grid_curve_and_interpolation(monkeypatch):
    spec = Spectrum(spectral_axis=[.08, .2, .45, .8, 1.2] * u.um, flux=np.arange(5.) * FLAM)
    grid = make_grid(spec, spec.flux[::-1])
    calls = []
    evaluate = G23.evaluate

    def count(self, x, Rv):
        calls.append(len(x))
        return evaluate(self, x, Rv)

    monkeypatch.setattr(G23, "evaluate", count)
    with pytest.warns(UserWarning) as warnings:
        dusty = grid.redden(av=.4, on_invalid="nan")
    assert calls == [4] and len(warnings) == 1
    np.testing.assert_array_equal(dusty.valid_mask, [False, True, True, True, True])
    with pytest.warns(UserWarning):
        reference = grid.get_spectrum(3050, 4, 0, interpolate=True).redden(av=.4, on_invalid="nan")
    sample = dusty.get_spectrum(3050, 4, 0, interpolate=True)
    np.testing.assert_allclose(sample.flux, reference.flux, rtol=2e-15)
    np.testing.assert_array_equal(sample.valid_intervals, reference.valid_intervals)
    assert sample.meta["extinction"] == reference.meta["extinction"]
    with pytest.warns(UserWarning):
        recovered = dusty.deredden(av=.4, on_invalid="nan")
    np.testing.assert_allclose(recovered.data[:, 1:], grid.data[:, 1:], rtol=2e-15)
    assert np.isnan(dusty.data[:, 0]).all() and np.isfinite(grid.data).all()
    dusty.meta["nested"]["values"].append(3)
    assert grid.meta["nested"]["values"] == [1, 2]


def test_single_supported_endpoint_on_first_spectral_axis():
    spec = Spectrum(spectral_axis=[32., 40.] * u.um, spectral_axis_index=0,
                    flux=np.arange(6.).reshape(2, 3) * FLAM)
    with pytest.warns(UserWarning, match="1 of 2"):
        result = spec.redden(av=1, on_invalid="nan")
    np.testing.assert_array_equal(result.valid_mask, [True, False])
    np.testing.assert_allclose(result.flux[0], spec.flux[0] * G23().extinguish(32 * u.um, Av=1.))
    assert result.mask[1].all() and np.isnan(result.flux[1]).all()
    result.mask[0, 1] = True
    assert not result.mask[0, 0] and spec.mask is None


def stellar_continuum(wave, temperature):
    radiance = BlackBody(temperature * u.K)(wave)
    return (np.pi * u.sr * radiance).to(FLAM, u.spectral_density(wave))


def test_broadband_against_independent_integrals(svo_cache, monkeypatch):
    monkeypatch.setenv("SPECLIB_LIBRARY_PATH", str(svo_cache))
    # The first and last source knots are deliberately beyond G23's limits.
    wave = np.geomspace(.05, 45., 141) * u.um
    stars = [Spectrum(spectral_axis=wave, flux=stellar_continuum(wave, temp))
             for temp in (3200., 7500.)]
    for name, convention in (("SLOAN/SDSS.g", "photon"), ("Generic/Johnson.V", "energy"),
                             ("2MASS/2MASS.J", "preweighted")):
        filt = Filter(name)
        assert filt.response_convention == convention
        x = filt.response.wavelength.to_value(u.AA)
        fine = np.linspace(x[0], x[-1], 80001)
        weight = np.interp(fine, x, filt.response.flux.value)
        if convention == "photon":
            weight *= fine
        trans = G23(Rv=3.5).extinguish(fine * u.AA, Av=1.4)
        results = []
        for star in stars:
            flux = np.interp(fine, wave.to_value(u.AA), star.flux.value)
            ratio = np.trapezoid(weight * flux * trans, fine) / np.trapezoid(weight * flux, fine)
            actual = band_extinction(star, filt, ebv=.4, rv=3.5)
            assert actual.unit == u.mag
            # The independent uniform grid does not land on every linear knot.
            assert actual.value == pytest.approx(-2.5 * np.log10(ratio), abs=2e-9)
            results.append(actual.value)
            fnu = star.flux.to(u.Jy, u.spectral_density(wave))
            scaled = Spectrum(spectral_axis=wave[::-1].to(u.nm), flux=1e-24 * fnu[::-1])
            other = band_extinction(scaled, filt, av=1.4 * u.mag, rv=3.5)
            assert other.value == pytest.approx(actual.value, abs=3e-15)
        assert results[0] < results[1]  # Cooler stars weight redder wavelengths more.


def response(wave, values):
    return SimpleNamespace(filter_id="test", response_convention="photon",
                           response=Spectrum(spectral_axis=wave * u.um, flux=values * u.one))


@pytest.mark.parametrize("law, low, high", [
    (F99, .15, .33),  # The 2175 Å feature and the spline/UV transition.
    (G23, .3292, .33075),  # Red edge of the UV/optical blend.
])
def test_dust_structure_between_sparse_samples(law, low, high):
    spec = Spectrum(spectral_axis=[.14, .35] * u.um, flux=[1., 2.] * FLAM)
    filt = response([low, high], [.4, 1.])
    fine = np.linspace(low, high, 100001)
    integrand = fine * (.4 + .6 * (fine - low) / (high - low)) * (1 + (fine - .14) / .21)
    trans = law().extinguish(fine * u.um, Av=2.)
    ratio = np.trapezoid(integrand * trans, fine) / np.trapezoid(integrand, fine)
    actual = band_extinction(spec, filt, av=2., law=law.name)
    assert actual.value == pytest.approx(-2.5 * np.log10(ratio), abs=2e-9)


def test_filter_wings_gaps_and_invalid_ratios():
    wave = [.08, .12, .22, .5, .7, 4.] * u.um
    spec = Spectrum(spectral_axis=wave, flux=np.ones(6) * FLAM)
    filt = response([.08, .1, .45, .64, .72, 5.], [0, 0, 1, 1, 0, 0])
    # Both bracketing source points lie outside the law. Only the band matters.
    assert band_extinction(spec, filt, av=.1, law="CCM89") > 0 * u.mag
    assert band_extinction(spec, filt, ebv=0) == 0 * u.mag
    wing = response([.08, .1, .45, .64, .72], [0, 1e-6, 1, 1, 0])
    with pytest.raises(ValueError, match="G23"):
        band_extinction(spec, wing, av=.1)
    for bad in (spec.select_wavelength(.12 * u.um),
                Spectrum(spectral_axis=wave, flux=spec.flux, mask=[False] * 5 + [True]),
                Spectrum(spectral_axis=wave, flux=spec.flux,
                         meta={"valid_intervals": [[.08, .3], [.4, 4.]] * u.um})):
        with pytest.raises(ValueError, match="cover"):
            band_extinction(bad, filt, av=.1)
    for scale in (0., -1.):
        with pytest.raises(ValueError, match="positive"):
            band_extinction(Spectrum(spectral_axis=wave, flux=scale * spec.flux), filt, av=.1)
    with pytest.raises(ValueError, match="ratio"):
        band_extinction(spec, filt, av=1.e5)


def test_recover_synthetic_photometry_and_observe(j_filter):
    wave = np.geomspace(.5, 3., 30001) * u.um
    spec = Spectrum(spectral_axis=wave, flux=stellar_continuum(wave, 3500),
                    meta={"source_library": "phoenix-aces"})
    dusty = spec.redden(ebv=.15)
    sed = SED(dusty, [j_filter])
    assert sed.meta["extinction"] == dusty.meta["extinction"]
    intrinsic = apply_filter(spec, j_filter)
    a_j = band_extinction(spec, j_filter, ebv=.15)
    recovered = sed.flux[0] * 10**(.4 * a_j.to_value(u.mag))
    # The sampled reddened flux is itself linearly interpolated by SED.
    np.testing.assert_allclose(recovered, intrinsic, rtol=2e-9)
    observed = dusty.observed_by("jwst/niriss/soss/order1")
    assert observed.model_grid == "phoenix-aces"
    assert observed.meta["extinction"] == dusty.meta["extinction"]
    assert np.all(np.isfinite(observed.flux))
