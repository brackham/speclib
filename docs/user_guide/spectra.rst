Spectra
=======

Create a spectrum from wavelength and flux-density quantities:

.. code-block:: python

   import astropy.units as u
   import numpy as np
   from speclib import Spectrum

   wavelength = np.linspace(5000, 5100, 1001) * u.AA
   flux = np.ones(wavelength.size) * u.erg / (u.s * u.cm**2 * u.AA)
   spectrum = Spectrum(spectral_axis=wavelength, flux=flux)
   sampled = spectrum.resample(np.linspace(5010, 5090, 81) * u.AA)

:class:`~speclib.Spectrum` extends :class:`specutils.Spectrum`.
``spectrum.wavelength`` and ``spectrum.flux`` retain their units.
``speclib`` processing methods operate on one-dimensional spectra.
For multidimensional containers, the spectral dimension defaults to last;
see the :class:`~speclib.Spectrum` constructor for overrides.

Loading models
--------------

:meth:`~speclib.Spectrum.from_grid` returns ascending wavelengths in Å and
flux density in ``erg / (s cm2 Å)``. Unit conversion preserves the source's
air/vacuum convention. Model surface fluxes are not scaled by stellar radius
or distance. See :doc:`model_libraries` for loading examples and
:doc:`../models/index` for each product's conventions.

``wl_min`` and ``wl_max`` crop during loading, including both endpoints. ``wavelength=`` then resamples the cropped spectrum.

Common operations
-----------------

These methods return new objects:

* :meth:`~speclib.Spectrum.resample` integrates flux into bins inferred from
  new wavelength centers. By default each bin must lie within the source samples.
  A center at a source endpoint averages its available half-bin. With
  ``taper=True``, flux beyond the sampled range contributes zero to the
  full-bin mean. Explicit detector coverage always takes precedence.
* :meth:`~speclib.Spectrum.regularize` resamples onto a linear wavelength
  axis in input order. The default target spacing is the smallest input
  interval. On an unrestricted axis the method includes both endpoints
  and takes the integer part of span/target spacing as its point count.
  With explicit coverage it fits whole bins inside the sampled interval.
* :meth:`~speclib.Spectrum.bin` returns a :class:`~speclib.BinnedSpectrum`
  with explicit centers, widths, limits, and mean flux densities.
* :doc:`Resolution methods <resolution>` broaden spectra on the input axis.
* :meth:`~speclib.Spectrum.select_wavelength` crops a spectrum and any
  declared detector coverage.

Cropping slices the mask and uncertainty together with the samples.
Resampling, binning and broadening reject user masks and uncertainties.
Each explicit bin needs two source samples.

Resampling, cropping, and broadening preserve the ``speclib`` class.
Inherited operations follow specutils behavior; arithmetic can return a
``specutils.Spectrum`` without the additional convenience methods.
For spectra with detector gaps, see :doc:`instrument_profiles`.
