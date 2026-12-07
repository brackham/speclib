Synthetic photometry
====================

For a spectrum covering the J and H bands:

.. code-block:: python

   from speclib import Filter, SED, apply_filter, mag_to_flux

   j_flux = apply_filter(spectrum, Filter("2MASS J"))
   sed = SED(spectrum, [Filter(name) for name in ("2MASS J", "2MASS H")])
   mean, uncertainty = mag_to_flux(10.0, Filter("2MASS J"), mag_err=0.03)

The
:doc:`photometry notebook <../tutorials/synthetic_photometry>` supplies a
spectrum covering both filters and plots the results.

Filters and responses
---------------------

:class:`~speclib.Filter` loads a packaged response curve plus effective
wavelength, bandwidth, flux zeropoint, and zeropoint uncertainty. The response
is a dimensionless :class:`~speclib.Spectrum` tabulated in Å. Accepted
names include 2MASS J/H/Ks, Bessell UBVRI, Gaia G/G_BP/G_RP, Kepler, Spitzer
channels 1--4, and TESS; use the exact names stored in the filter table.

``Filter.resample(wavelength)`` mutates ``filter.response`` in place. This is
important when reusing one Filter instance with spectra on different axes.

Applying a response
-------------------

:func:`~speclib.apply_filter` multiplies spectrum flux density by the response,
integrates over the spectrum wavelength samples, and divides by the tabulated
filter bandwidth. If array shapes differ, it first resamples the response
onto the spectrum wavelength axis (with tapering) and therefore mutates the
filter object. The result is one flux-density quantity in the input spectrum's
flux unit.

The spectrum should cover the response band. The function does not check
coverage, propagate spectrum uncertainty, or implement detector-specific
photon-counting conventions; validate those choices for precision work.

SEDs and magnitude conversion
-----------------------------

:class:`~speclib.SED` applies a sequence of filters to a supplied spectrum and
stores effective wavelength, bandwidth, and flux arrays. ``SED.from_grid``
first loads one model with :meth:`speclib.Spectrum.from_grid`. Loader keywords,
including the :doc:`SPHINX II atmosphere selection <../models/sphinx_ii>` and NewEra ``alpha``, are
forwarded; ``SED.meta`` retains the model coordinates. See :doc:`model_libraries`.

:class:`~speclib.SEDGrid` precomputes and trilinearly interpolates SEDs. It
currently accepts PHOENIX-ACES only and always interpolates; it cannot select the
nearest model instead.
Its metallicity bounds use ``metallicity_bds`` (native [Fe/H]). ``get_SED``
uses ``metallicity`` or native ``feh``.

:func:`~speclib.mag_to_flux` converts a magnitude using the filter zeropoint
and returns ``(mean, standard_deviation)`` from Monte Carlo samples of both
magnitude and zeropoint uncertainty. ``mag_err`` is interpreted in magnitudes.
The function currently uses NumPy's process-wide random generator and has no
seed argument; set ``numpy.random.seed`` immediately before the call when an
exactly reproducible draw is required.
