Selecting, resampling and binning spectra
=========================================

To work with your own data, supply a wavelength array and a spectral flux
density with Astropy units. Here a shallow absorption line lies on a
nonuniform grid.

.. code-block:: python

   import astropy.units as u
   import numpy as np
   from speclib import Spectrum

   wave = np.geomspace(500, 510, 1001) * u.nm
   profile = 1 - 0.3 * np.exp(-0.5 * ((wave.to_value(u.nm) - 505) / 0.12)**2)
   flux = profile * 1e-13 * u.erg / (u.s * u.cm**2 * u.AA)
   spectrum = Spectrum(spectral_axis=wave, flux=flux)
   region = spectrum.select_wavelength(503 * u.nm, 507 * u.nm)

:meth:`~speclib.Spectrum.select_wavelength` includes samples at both limits
and slices masks, uncertainties and detector coverage with them. All the
operations below return new objects. They work on one-dimensional densities
per unit wavelength and reject user masks and uncertainties.

Choosing the sampling
---------------------

Resample the selected ``region`` two ways and locate the line minimum on
the coarser grid.

.. code-block:: python

   regular = region.regularize(0.02 * u.nm)
   centers = np.linspace(503.5, 506.5, 61) * u.nm
   sampled = region.resample(centers)
   print(sampled.wavelength[sampled.flux.argmin()])

Use :meth:`~speclib.Spectrum.regularize` for an approximately chosen spacing.
It preserves input order and defaults to the smallest input interval.
On an unrestricted axis it includes both endpoints with
:math:`\lfloor\mathrm{span}/\mathrm{spacing}\rfloor` samples.
With explicit coverage it fits whole bins inside the sampled range.

Use :meth:`~speclib.Spectrum.resample` for exact centers, here 0.05 nm
apart. Each value is a mean over a bin bounded by adjacent midpoints.
The outer edges extend half a step beyond the end centers. On an
unrestricted axis a center at a source endpoint uses the available
half-bin. Other bins must fit inside the samples unless ``taper=True``
sets the exterior flux to zero in the full-bin mean.

Measuring explicit bands
-------------------------

Compare the line core to two continuum bands using their full widths.

.. code-block:: python

   bands = region.bin([504, 505, 506] * u.nm, [0.4, 0.2, 0.4] * u.nm)
   continuum = bands.flux[[0, 2]].mean()
   print(1 - bands.flux[1] / continuum)

The fractional depth is about 27% for the 0.2 nm central bin.
:meth:`~speclib.Spectrum.bin` uses the trapezoidal mean from the first
to the last sample inside each bin, without interpolating to the edges.
Each bin needs at least two samples. Use well-sampled data and keep the
bins inside the spectrum. The :class:`~speclib.BinnedSpectrum` records
the requested limits as ``lower`` and ``upper``.

Explicit :doc:`detector coverage <instrument_profiles>` always restricts
the full bin, even with tapering. To change the line width before changing
the sampling, see :doc:`resolution`.

:class:`~speclib.Spectrum` extends ``specutils.Spectrum``. Inherited
operations such as arithmetic may return a base ``specutils.Spectrum``
without the additional methods or coverage checks.
