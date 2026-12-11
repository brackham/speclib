# SVO photometry validation

## Service and response conventions

On 2026-12-07, Astroquery 0.4.12 returned matching FilterID, PhotCalID,
MagSys and zero point for 2MASS J with both selectors supplied and with
PhotCalID alone. Its `get_zeropoint` returns only four calibration fields.
SpecLib uses the encompassing `get_filter_metadata` result to retain identity,
references and units, and `get_transmission_data` for the curve. No additional
client or upstream patch was needed. Discovery returned 3 filters for 2MASS
without an instrument and 58 for JWST/NIRCam. The records queried exposed
`em.wl` and Å without an explicit air/vacuum transformation or update date.
Retrieval time and the payload digest identify the snapshot. [SVO service](https://svo2.cab.inta-csic.es/theory/fps/index.php?mode=voservice)

The service returned detector code 0 for Johnson V and WISE W1, and 1 for
Gaia DR3 G, SDSS g, JWST F200W and 2MASS J. Gaia's EDR3 passband applies to
photon flux. The revised DR2 G record instead describes an already
wavelength-weighted response and includes negative tail samples. SpecLib
rejects that tabulation. [Gaia EDR3 photometric validation](https://doi.org/10.1051/0004-6361/202039587) · [Johnson V](https://svo2.cab.inta-csic.es/theory/fps/index.php?id=Generic/Johnson.V) · [WISE response definitions](https://wise2.ipac.caltech.edu/docs/release/prelim/expsup/sec4_3g.html#WISEZMA)

The IPAC J/H/Ks relative spectral responses already include wavelength
weighting for integration against energy flux per wavelength. Interpolating
the published IPAC tables onto the native SVO wavelengths and normalizing
both to unit peak gave maximum absolute differences below 0.00005 in all
three bands. Applying another wavelength factor produced differences of
0.0921, 0.0893 and 0.0764 respectively. Only these verified tabulations use
the fingerprinted correction. For J, the tabulated-response area is 1624.325 Å,
whereas SVO's published WidthEff is 1520.259 Å. SVO reports the survey's
specified Vega zero point of 1594 Jy. Its calculated AB zero point is 3631 Jy
and the ST value of 18602.2154 Jy gives 3.631 × 10⁻⁹ erg s⁻¹ cm⁻² Å⁻¹ at
the SVO pivot. Keep the survey reference, catalog pivot and numerical
normalization distinct. [IPAC relative responses and calibration, Table 1](https://www.ipac.caltech.edu/2mass/releases/allsky/doc/sec6_4a.html) · [SVO J calibration](https://svo2.cab.inta-csic.es/theory/fps/index.php?id=2MASS/2MASS.J)

## Numerical comparisons

The offline tests cover closed-form constant and sloped spectra in both
conventions, an irregular narrow band against SciPy adaptive quadrature,
SDSS g against synphot, and flat AB/ST reference spectra. The separate live
comparison used a 4500 K Planck continuum sampled at 20,001 equally spaced
wavelengths across each profile plus the native response knots. Synphot
`Observation.effstim(FLAM)` used the same dense grid and photon throughput.
For an energy or preweighted profile, its equivalent photon throughput was
`T / wavelength` evaluated on that grid. The following are fractional
differences, SpecLib divided by synphot minus one. [Synphot definitions](https://synphot.readthedocs.io/en/stable/synphot/formulae.html)

| SVO profile | Fractional difference |
| --- | ---: |
| Generic/Johnson.V | −6.2 × 10⁻¹⁰ |
| Generic/Bessell.V | −4.2 × 10⁻¹⁰ |
| GAIA/GAIA3.G | −2.0 × 10⁻⁹ |
| SLOAN/SDSS.g | −2.9 × 10⁻¹⁰ |
| 2MASS/2MASS.J | +2.0 × 10⁻¹⁰ |
| WISE/WISE.W1 | +1.1 × 10⁻⁹ |
| JWST/NIRCam.F200W | +3.0 × 10⁻¹⁰ |

Reproduce the continuum comparison with the two pinned tutorial snapshots:

```sh
SPECLIB_LIBRARY_PATH=docs/tutorials/_data poetry run python scripts/photometry/validate.py Generic/Johnson.V 2MASS/2MASS.J
```

For the other profiles in the table, use a library root containing those SVO
snapshots and pass their filter IDs. Missing snapshots require service access.
Each output row includes the snapshot digest and fractional difference from synphot.

For comparison to beta 15 (commit `868391d`), 20,001 uniform source samples
covered the union of old and new wavelength ranges plus 50 Å on either side.
Flat, linear-in-wavelength and 4500 K continua gave changes of −2.77 ppm in J
and −22.39 ppm in Bessell V. The old calculation used a freshly resampled
historical response and the packaged width. With cached Filter objects, the
new calculation took about 2–4 ms per band on the development machine, versus
11–12 ms for the historical calculation with fresh resampling. SEDGrid reuses
the in-memory bandpasses for successive spectra. These timings depend on the
source grid and machine.

An offline PHOENIX-ACES grid check used eight full-resolution models at
5700/5800 K, log g 4.0/4.5 and [Fe/H] −0.5/0.0. Building an SEDGrid for J,
Gaia DR3 G, Johnson V, F200W and a repeated J took 4.9 s including model I/O.
At the cube center (5750 K, 4.25, −0.25), interpolating the SED differed from
filtering the interpolated 1,569,128-sample spectrum by at most 6.1 × 10⁻⁹
fractionally. Synphot on the joint native mesh agreed with direct filtering
within 1.2 × 10⁻¹¹ across the four bands. The J result was 2.77 ppm below
the beta 15 value for the same stellar spectrum.
