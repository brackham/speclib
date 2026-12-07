# Gaussian convolution accuracy for stellar fitting

**The refined variable-width convolution meets the Issue #94 goals at S/N 1000 in the near-infrared stellar windows tested.** At 80 cells per FWHM and approximately two detector bins per resolution element, the largest error against direct convolution of the same sampled inputs was 9.0 ppm of local flux across three atmospheres, down from 156 ppm in v0.1.0b16. In a synthetic G235H fit, the fixed-resolution metallicity bias fell from +0.157 to −0.008 statistical standard deviations. A high-dispersion optical test reached 0.37% against exact detector-bin integrals. Source sampling, bin integration and the physical instrument LSF can dominate the remaining error. [Issue #94](https://github.com/brackham/speclib/issues/94)

## Reference and measurement

Let $x=\ln\lambda$ and $g=\lambda F_\lambda$. Each source contributes mass $g_i\,\Delta x_i$, using trapezoidal widths including half-width endpoints. The reference sums Gaussian **densities at the returned coordinates**, with source width $\sigma_i=2\,\mathrm{asinh}[1/(2R_i)]/\sqrt{8\ln2}$. It interpolates $R_i$ in wavelength and normalizes each Gaussian analytically over the finite source domain using its CDF. Nine-sigma support makes omitted mass negligible. Division by the output wavelength recovers $F_\lambda$. The calculation uses no production plan, adaptive grid or remapping.

For the primary detector comparison both native outputs pass through the same synphot resampling operation. A second reference integrates the Gaussian CDF directly between the same implicit bin edges in wavelength. This separates output-sampling error from convolution error. For analytic input spectra we also repeat the *source* integral on independent grids with 320 and 640 samples per nominal FWHM. At identical output wavelengths these references differ by at most 0.44 ppm across both smooth and steep curves. A stationary Gaussian in log wavelength gives a closed-form check.

The production calculation integrates each source Gaussian over adaptive cells out to approximately four sigma, interpolates the densities back to the native coordinates and conserves source mass there. Refining these cells reduces artificial broadening. The preferred density is 80 cells per local FWHM. Under the original 20-million-weight and estimated 512 MiB limits, the planner tries 40 and then 20 and warns which density fits. A grid shares the plan across its spectra. For fits that vary R near a resource threshold, narrower padded windows can keep the density consistent across the fitted range.

## Stellar spectra and observation grids

We used 3500, 4500 and 5800 K PHOENIX-ACES spectra at $\log g=4.5$ and solar metallicity. The main comparison integrates native surface flux into source cells at approximately 32 samples per central resolution element. The G235H test also uses the original PHOENIX samples. Each calculation includes real source padding. The Pandora-like example covers the near-infrared water band with an illustrative linear law from $R=40$ at 0.75 µm to 60 at 1.85 µm. The JWST examples use the bundled nominal profiles. [PHOENIX library](https://doi.org/10.1051/0004-6361/201219058) · [Pandora mission](https://pandorasat.com/) · [NIRSpec profile sources](../src/speclib/data/instruments/sources.json) · [NIRISS/SOSS instrument paper](https://doi.org/10.1088/1538-3873/acd7a3)

Residuals are $10^6(F/F_{\rm ref}-1)$. Values below take the worst case across stars and tested input samplings. RMS is calculated per spectrum. The coherent error is the largest absolute mean of five consecutive detector residuals.

| Mode | Window (µm) | Central R | Bins | Peak ppm at 20 / 40 / 80 | RMS ppm at 80 | Coherent ppm at 80 |
|---|---:|---:|---:|---:|---:|---:|
| Pandora-like | 1.00–1.58 | 49 | 46 | 23.4 / 4.6 / 2.2 | 1.0 | 0.8 |
| NIRSpec PRISM | 1.10–1.60 | 31 | 24 | 25.4 / 6.3 / 4.4 | 2.0 | 1.7 |
| NIRISS SOSS order 1 | 1.25–1.35 | 677 | 105 | 83.3 / 17.1 / 5.3 | 1.5 | 3.4 |
| NIRSpec G235M | 2.26–2.39 | 989 | 112 | 102.2 / 21.8 / 5.9 | 2.0 | 3.1 |
| NIRSpec G235H | 2.29–2.35 | 2665 | 139 | 156.1 / 31.8 / 9.0 | 2.5 | 4.9 |

At 80 cells the largest absolute signed mean was 0.88 ppm. The peak native-sample residual reached 16.9 ppm. The largest absolute detector flux error was 9.8 erg s⁻¹ cm⁻² Å⁻¹ in surface flux. For the 3500 K star, passing fully native PHOENIX spectra through `observed_by` and comparing with analytic bin integrals gave peaks of 3.3, 5.3 and 7.6 ppm for SOSS, G235M and G235H. The native PRISM request exceeded the plan limit. Four shorter requests retaining neighboring bin centers recovered all 24 bins at 20 cells per FWHM with a 14.1 ppm peak.

**Source and detector sampling matter independently.** Reducing the native 3500 K input to 32 samples per central FWHM changed analytically integrated PRISM, SOSS, G235M and G235H bins by up to 74, 169, 220 and 35 ppm, respectively. Integrating sampled output instead of the continuous Gaussian introduced up to 36 ppm in G235H at that input sampling, falling to 0.79 ppm on its native input. Restricting the analytic Gaussian to four sigma accounted for up to 9.7 ppm in those bins. These errors have signs and can partially cancel.

**High dispersion.** Across the optical Mg b triplet (5155–5188 Å), we used an illustrative smooth curve with central R=45,953 and the original PHOENIX spectra at 11.3 samples per FWHM. The worst of the three stellar spectra gave matched-sample detector peaks of 1650, 377 and 103 ppm at 20, 40 and 80 cells. The last value slightly exceeds the 100 ppm flux goal. More importantly, the refined production result differed from exact Gaussian integrals over the 587 detector bins by up to 3738 ppm. Holding the source masses fixed and evaluating the direct reference on successively finer output meshes before binning gave peaks of 3724, 914, 231 and 57 ppm at 1×, 2×, 4× and 8× the native output density. Remapping a sparsely sampled broadened profile into detector bins limits precision here even with an accurate kernel.

## Lines, boundaries and gaps

An isolated remapping experiment used the same 48-sample source, nine-sigma kernels and number of work cells. Linear interpolation of exact point densities from the 20-cell adaptive grid gave a 662 ppm peak for the smooth-R absorption line. Replacing point densities with cell means increased it to 888 ppm. Uniform log spacing gave 558 and 746 ppm, respectively. Under the steep R curve, equal-resolution spacing gave a smaller cell-mean peak than uniform log spacing (1137 versus 1229 ppm). Both work-cell averaging and reconstruction contribute, and changing the placement alone gave no consistent improvement.

- At 160 irregular source samples per nominal FWHM, the peak flux residual for an 80%-deep input absorption line under a smooth curve fell from 896 to 205 to 31 ppm. At 80 cells its equivalent-width error was −2.1 ppm and its centroid error was −0.000019 Å. For a stress curve rising from R=800 to 1400 over 12 Å, the corresponding peak was 72 ppm, the equivalent-width error +3.5 ppm and the centroid error −0.00028 Å. The steep-curve continuum alone reached 142 ppm error.
- At four source samples per nominal FWHM, source quadrature differed from the refined analytic input by 5660 ppm for the smooth curve and 10,732 ppm for the steep curve. The two-sample rejection threshold is a feasibility check. It does not resolve narrow intrinsic features.
- For emission lines with intrinsic FWHM 4% of the target at two subpixel phases in each JWST window, the maximum native resolving-power error **relative to the independently broadened line** fell from 0.181% to 0.055% to 0.014%. The residual against the nominal instrument width includes the finite input width. Measuring half-height crossings on the two-bin-per-FWHM outputs gave apparent R errors of about −10%, even with the refined convolution.
- For the edge-line test at 160 samples per FWHM, wavelength-trapezoidal area agreed with input to 0.013 ppm while the edge profile differed from the reference by 0.00174 in units of input peak. Source normalization conserves discrete mass but changes shapes at the boundary. At the G235H gap, all 175 unsupported bins were NaN. Emission and absorption just inside the gap produced up to 16% signal in the 50 supported bins, with a 12.1 ppm peak numerical error.
- Constant R and constant wavelength FWHM use a stationary kernel with endpoint extension. Against closed-form isolated lines at 12, 48 and 160 irregular samples per FWHM, absolute peak errors were 1578, 124 and 29 ppm of input peak for constant R and 2466, 155 and 28 ppm for constant wavelength FWHM. For the 3500 K detector tests, stationary R gave 11 ppm peak near R=49 and 99 ppm near R=2665 at 32 samples per FWHM (32 ppm on the native G235H input).

## Stellar fitting and contamination

The noiseless mock uses the mean of four PHOENIX spectra at 3500/3600 K and [Fe/H] = 0.0/+0.5, directly convolved and binned in G235H. The fit interpolates bilinearly in temperature and metallicity between the four production templates and fits a multiplicative flux scale. A second fit also varies a multiplicative factor on the full R curve, rebuilding the plan. Truth is 3550 K, +0.25 dex and unit scale factors. Independent uncertainties of 0.001 times each true bin flux define the likelihood. The inverse singular values of the weighted Jacobian give local parameter uncertainties. Omitting a random noise draw isolates the systematic displacement.

| Work cells/FWHM | Fixed R ΔT (K) | Fixed R Δ[Fe/H] (dex) | Fixed R metallicity bias (σ) | Free R metallicity bias (σ) | Fitted ΔR/R (σ) |
|---:|---:|---:|---:|---:|---:|
| 20 | −0.046 | +0.000633 | +0.157 | −0.011 | +0.364 |
| 40 | −0.015 | +0.000101 | +0.025 | −0.012 | +0.086 |
| 80 | −0.009 | −0.000032 | −0.008 | −0.012 | +0.014 |

At 80 cells, the fixed-R uncertainties were 4.52 K and 0.00402 dex. Fitting R gave a +0.0065% resolution offset with 0.47% uncertainty. At S/N 10,000 with the same independent bins the standardized biases scale tenfold. The free-R fit would then exceed the 0.1σ goal despite the small flux residuals. Wavelength span, parameter degeneracies, actual noise covariance and uncertainties in the physical LSF all affect transfer to other fits.

For a 4500 K photosphere, 3500 K unocculted spots covering 5% of the disk, and a 1% immaculate transit, we evaluated $0.01/(0.95+0.05F_{3500}/F_{4500})$ using the two broadened, binned surface spectra. The largest absolute transit-depth error across the five configurations fell from 0.0141 to 0.00073 ppm of stellar light. This calculation fixes the component temperatures and covering fraction.

## Cost and reproduction

The benchmark uses 16,000 wavelengths over 2.29–2.35 µm, a smooth R=2600–2700 curve, and either one spectrum or a 32-row in-memory grid. Construction includes the kernel, remapping and normalization. A single-application time averages ten uses of one plan. Grid reuse includes building the returned grid and interpolator. RSS is the process high-water mark including imports and inputs. Timings are medians of three fresh processes per configuration.

| Cells/FWHM | Single build (s) | One application (ms) | 32-row build + reuse (s) | Retained plan (MiB) | Peak RSS single / grid (MiB) |
|---:|---:|---:|---:|---:|---:|
| 20 | 0.362 | 2.39 | 0.392 + 0.056 | 13.6 | 157 / 179 |
| 40 | 0.521 | 4.35 | 0.490 + 0.099 | 25.9 | 170 / 190 |
| 80 | 0.565 | 6.47 | 0.444 + 0.158 | 50.4 | 195 / 214 |

To reproduce, run from the repository root in the locked Poetry environment. The measurements used Python 3.12.16 on Intel macOS 15.7.5, NumPy 2.2.6, SciPy 1.17.1, Astropy 7.2.2 and synphot 1.6.0. The synthetic tests require no external spectra. For the stellar tests, supply the PHOENIX FITS cache. The six temperature/metallicity pairs in `STARS` can be fetched individually with `Spectrum.from_grid(teff, 4.5, metallicity=feh, model_grid="phoenix-aces", interpolate=False)`. Each run emits the input filenames, SHA-256 hashes and individual measurements as JSON lines.

```sh
models="$HOME/.speclib/libraries/phoenix"
poetry run python scripts/convolution/validate.py --phoenix "$models"
poetry run python scripts/convolution/validate.py --phoenix "$models" --density 40
baseline=$(mktemp -d)
git archive 82de066 src | tar -x -C "$baseline"
PYTHONPATH="$baseline/src" poetry run python scripts/convolution/validate.py --phoenix "$models"
poetry run python scripts/convolution/benchmark.py --rows 1 --density 80
poetry run python scripts/convolution/benchmark.py --rows 32 --density 80
```

Repeat the benchmarks at 40 cells and with the baseline `PYTHONPATH` at 20. The density override is confined to the diagnostic process. [Validation script](../scripts/convolution/validate.py) · [Benchmark](../scripts/convolution/benchmark.py)
