# SPHINX II V3 archive audit

[Iyer et al. (2026), ApJ 998, 88](https://doi.org/10.3847/1538-4357/ae285d),
Sections 2–3 and Figure 2, give the model definitions and nominal resolution.
The [V3 release](https://doi.org/10.5281/zenodo.18476556) corrects the previous
short-mixing-length archive. Counts below come from the spectra themselves.

| Archive | Bytes | Verified MD5 | Identifiable spectra |
| --- | ---: | --- | ---: |
| SPHINXII_condcloud.7z | 26,646,499 | c1da9374966cd6a9adc3e5615c087d36 | 1,739 |
| SPHINXII_graycloud.7z | 93,336,810 | ebe2ed750fc49c0a024b6dc7e811e693 | 6,125 |
| SPHINXII_graycloud_MLT0.5.7z | 211,119,280 | 2534df427527592a3d81f136d4f3ab2a | 13,727 |

All three use Teff in K, log10 surface gravity in cgs, logZ for native [M/H]
in dex, and elemental number ratio C/O. Section 3 gives inference priors.
The following are counts of distinct archived models at each C/O.

| Product | log10 κ | 0.3 | 0.5 | 0.7 | 0.9 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Condensate | — | 441 | 440 | 437 | 421 |
| Gray, α = 1 | −32 | 13 | 14 | 14 | 0 |
| | −31 | 603 | 622 | 660 | 0 |
| | −29 | 647 | 654 | 671 | 0 |
| | −28 | 738 | 741 | 748 | 0 |
| Gray, α = 0.5 | −32 | 772 | 799 | 831 | 218 |
| | −31 | 774 | 789 | 821 | 212 |
| | −30 | 768 | 781 | 808 | 213 |
| | −29 | 771 | 774 | 791 | 812 |
| | −28 | 869 | 869 | 867 | 188 |

The condensate product spans 2000–2900 K (100 K steps), log g = 3–5
(0.5 dex steps), and [M/H] = −1 to +1 (0.25 dex steps). Gray products span
2000–4000 K and log g = 4–5.5 (0.25 dex steps). Their lower [M/H] limits
are −0.5 (α = 1) and −1 (α = 0.5). Coverage varies by opacity even within a
single product. For example, α = 1, log κ = −32 starts at 3700 K.
The release does not identify a selectable α for the sedimentation/feedback
models. Expose the condensate product without assigning an inferred α.

In SPECTRA directories the base name is
`Teff_<T>_logg_<g>_logZ_<signed M/H>_CtoO_<C/O>_spectra.txt`.
Gray products prepend `Cldlog_<integer>_` (α = 1) or `Cld_<decimal>_`
(α = 0.5). The 3,148 minimal-opacity spectra use bare names under
`cloud_-29_mlt_0.5/SPECTRA`. Their coordinates are disjoint from the other
10,579 spectra in that archive. Index both layouts with the same logarithmic
opacity coordinate. There are no duplicate physical tuples within any product.
Exclude ATMS, filesystem metadata, and 116 top-level hidden spectrum-like
filenames in the α = 0.5 archive that lack the temperature and full gravity.
Each hidden file has the same byte count and archive CRC32 as a labeled
spectrum already in the index.

The gray parameter is log10 of the vertically uniform, wavelength-independent
opacity in cm²/g as defined in the published paper. The mixing length is
the convective travel distance divided by the pressure scale height.
The spectral header gives wavelength in μm and emergent Fλ in W/m²/m.
Preserve the released coordinate (air/vacuum unspecified), reverse to ascending
order and convert to Å and erg/s/cm²/Å. The authors quote native R ≈ 250.
The representative files have 1,406 samples spanning 0.1000553–99.01537 μm.
Midpoint λ/|Δλ| is 250.5 over 1,323 intervals, 84.4 across one transition
near 20 μm, and 50.5 over the remaining 81 intervals. No wavelength-dependent
line-spread function is provided. Sampling alone cannot establish one.

## Implementation and verification

Use Pooch with the versioned record and the published MD5 before extracting.
Python's standard archive modules do not decode 7z. The authors' external
7z executable and system libarchive have platform-specific installation
requirements. Py7zr supplies a common Python API across the supported
interpreters. Only regular spectral members with recognized paths are
extracted in a temporary directory. A standard-library SQLite file indexes
the original member paths and losslessly compressed text for random access.
Replacing the completed file atomically avoids publishing a half-extracted
grid and avoids repeated decompression of the solid 7z during retrieval.

A scan of all 21,591 members found one identical wavelength array and header
throughout, with finite, nonnegative surface fluxes. As an independent check,
libarchive extracted five reference files directly from the original 7z
archives. At 2700 K, [M/H] = 0 and C/O = 0.5, they cover condensates, gray
(1, −29), gray (0.5, −28), and minimal gray (0.5, −29) at log g = 5,
plus minimal gray at log g = 4. Each native array was reversed and multiplied
by 10⁴ for wavelength and 10⁻⁷ for flux. Across all 7,030 samples the maximum
relative differences from Spectrum.from_grid were 3.34 × 10⁻¹⁶ in wavelength
and 4.45 × 10⁻¹⁶ in flux (upper bounds). The regression suite uses miniature
local 7z archives and never contacts Zenodo.
