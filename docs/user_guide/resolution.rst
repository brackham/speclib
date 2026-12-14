Matching spectral resolution
============================

Choose a Gaussian width in wavelength, a constant resolving power, or a
sampled resolving-power curve. Apply each to the original high-resolution
spectrum. All three give a nominal FWHM of 5 Å at 1 µm.

.. code-block:: python

   import astropy.units as u
   from speclib import Spectrum

   star = Spectrum.from_grid(
       4000, 4.5, metallicity=0.0, model_grid="phoenix-aces",
       wl_min=0.98 * u.um, wl_max=1.02 * u.um,
   )
   fixed_width = star.set_spectral_resolution(5 * u.AA)
   fixed_r = star.set_spectral_resolving_power(2000)
   curve_wave = [0.97, 1.0, 1.03] * u.um
   curve_r = [1800, 2000, 2300]
   variable_r = star.set_variable_resolving_power(curve_wave, curve_r)

Each result keeps the original wavelength samples. To match a detector,
:doc:`resample or bin <spectra>` after broadening, or apply a bundled
:doc:`instrument profile <instrument_profiles>`. The
:doc:`resolution notebook <../tutorials/spectral_resolution>` compares
the resulting line shapes and integrated fluxes.

Constant width and constant resolving power
-------------------------------------------

With :meth:`~speclib.Spectrum.set_spectral_resolution` the full width at
half maximum (FWHM) stays at 5 Å. With
:meth:`~speclib.Spectrum.set_spectral_resolving_power` the width scales as
:math:`\Delta\lambda=\lambda/R`, from 4.9 to 5.1 Å in this example.

For constant resolving power the convolution uses a uniform grid in log
wavelength. Since

.. math::

   F_\lambda\,d\lambda = \lambda F_\lambda\,d\ln\lambda,

the implementation convolves :math:`\lambda F_\lambda` and then divides by
wavelength. This is the appropriate measure for preserving
wavelength-integrated flux in the continuous limit on an unbounded domain.
Finite boundaries and numerical remapping limit exact conservation over the
returned interval.

The stationary Gaussian is applied to flux per logarithmic wavelength
interval. When expressed as :math:`F_\lambda`, an isolated feature therefore
is slightly asymmetric in linear wavelength. The effect is small at
ordinary astronomical resolving powers.

Variable resolving power
------------------------

:meth:`~speclib.Spectrum.set_variable_resolving_power` linearly
interpolates :math:`R(\lambda)` between the supplied wavelengths.
The sampled curve must cover the full input wavelength range.
:math:`R(\lambda)` should vary smoothly across a local resolution element.
Rapid changes in the line-spread function require a calibrated
wavelength-dependent LSF.

Each input wavelength contributes a source-centered Gaussian with its local
resolving power. The normalized kernels use the same log-wavelength and
flux conventions as constant resolving power. A constant sampled curve
reproduces
:meth:`~speclib.Spectrum.set_spectral_resolving_power` within numerical
tolerance.

Sampling and temporary grids
----------------------------

The input sampling must be fine enough to represent the requested result.
Every input interval must provide at least two samples per target FWHM. For
constant resolving power, this criterion is evaluated in log wavelength and
is locally equivalent to two samples across :math:`\lambda/R`.
Undersampled requests raise ``ValueError``.

For variable resolving power, the adaptive grid normally uses 80 cells per
local FWHM. In tests at this density with 3500--5800 K PHOENIX spectra, the
largest error against direct convolution of the same input samples was 9 ppm
of local flux. The near-infrared windows had central resolving powers of
31--2665 and approximately two detector bins per resolution element.
At S/N 1000 this was below 1% of the per-bin uncertainty. Sharp changes in
:math:`R`, undersampled input lines and finite boundaries can give larger
errors. In the same tests, reducing the source sampling before convolution
changed some bins by up to 220 ppm. Retain well-resolved input lines for
precision fits.

For deep optical Mg b lines at :math:`R\simeq46{,}000` with only 11 native
samples per FWHM, the peak convolution error reached 103 ppm against the same
sampled reference. Integrating those sampled outputs into detector bins gave
errors up to 0.37% against exact Gaussian bin integrals. At high dispersion,
check convergence of the detector-bin flux as well as the native line profile.

If the calculation exceeds resource limits, ``speclib`` tries 40 and then 20 cells
per FWHM. A warning gives the selected density. For precision fitting, a
narrower wavelength window with real source coverage on both sides can allow
the finer grid. Plans exceeding the limits at every density raise
``ValueError``. The
`validation report <https://github.com/brackham/speclib/blob/main/development/convolution-accuracy.md>`_
gives the line-shape, detector-bin and stellar-fit results at each density.

Edges, masks and uncertainties
-------------------------------

Constant-width convolution extends the endpoint density beyond each
boundary. For constant resolving power the extended density is
:math:`\lambda F_\lambda`.
Variable resolving-power kernels are truncated and renormalized at the returned
wavelength limits. These boundary treatments alter the line-spread function
near the endpoints, where line widths, centroids, and integrated flux can
differ from their interior behavior.

Resolution methods reject spectra with masks or uncertainties because their
propagation is not implemented.

All resolution operations assume that the intrinsic input line width is
negligible relative to the requested broadening. They do not deconvolve a
known input line-spread function. The line-spread function is Gaussian;
wavelength-dependent non-Gaussian profiles are not supported.

Spectral grids
--------------

The same three methods return independent :class:`~speclib.SpectralGrid`
objects without reloading models. For example, use the curve above for
a narrow temperature grid.

.. code-block:: python

   from speclib import SpectralGrid

   grid = SpectralGrid(
       (4000, 4100), (4.5, 4.5), (0, 0), model_grid="phoenix-aces",
       wl_min=0.98 * u.um, wl_max=1.02 * u.um,
   )
   matched = grid.set_variable_resolving_power(curve_wave, curve_r)

The constructor accepts either ``spectral_resolution`` or
``spectral_resolving_power``. If you also supply ``wavelength``, the
constructor resamples **before** convolution. Retain the native samples
when they are needed to resolve the input lines.
