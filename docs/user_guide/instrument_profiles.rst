Matching spectra to instrument profiles
=======================================

Predict what a narrow feature looks like at the nominal resolution of
JWST/NIRSpec PRISM. The bundled profiles work offline.

.. code-block:: python

   import astropy.units as u
   import numpy as np
   from speclib import Spectrum, get_profile, list_instrument_profiles

   wave = np.geomspace(0.5, 6.0, 60_000) * u.um
   line = np.exp(-0.5 * ((wave.to_value(u.um) - 3.5) / 0.00025)**2)
   unit = u.erg / (u.s * u.cm**2 * u.AA)
   source = Spectrum(spectral_axis=wave, flux=(1 - 0.5 * line) * unit)
   prism = source.observed_by("jwst/nirspec/prism/clear")
   print(prism.valid_intervals, prism.flux.min())

:meth:`~speclib.Spectrum.observed_by` broadens the continuous input before
selecting detector coverage. The absorption line becomes shallower.
Profiles approximate the line-spread function with a Gaussian of FWHM
:math:`\lambda/R`. Throughput, slit losses, detector noise and
non-Gaussian structure require separate modeling.

Choosing a configuration
------------------------

To resolve the line more finely, look up the NIRSpec G395H
configurations. The next examples use the spectrum ``source`` defined above.

.. code-block:: python

   print([name for name in list_instrument_profiles() if "g395h" in name])
   profile = get_profile("jwst/nirspec/g395h/f290lp")
   print(profile.configuration, profile.valid_intervals)
   print(profile.resolving_power_at(3.5 * u.um))

The short NIRSpec name selects BOTS/S1600A1/SUB2048. For another subarray
use a full identifier, for example
``jwst/nirspec/bots/s1600a1/sub1024a/g395h/f290lp``. Names are
case-insensitive. The :doc:`instrument reference <instrument_provenance>`
lists the 55 supported HST and JWST configurations, sources and
limitations. SOSS orders are separate profiles. Overlapping orders
require independent treatment of contamination.

Choosing output wavelengths
----------------------------

The default keeps the source samples within the recommended intervals.
Choose either a sampling density per resolution element or a
one-dimensional array of observed wavelength centers.

.. code-block:: python

   sampled = source.observed_by(profile, samples_per_resolution_element=5)
   centers = np.linspace(3.4, 3.6, 301) * u.um
   matched = source.observed_by(profile, wavelength=centers)

Generated centers have spacing near :math:`\lambda/(5R)` in this example.
Both options average the broadened flux over implicit bins. Coarse bins
can increase apparent line widths. For measured widths, use
:meth:`~speclib.Spectrum.bin` on a finely sampled result.

By default (``on_invalid="raise"``), each requested interval needs at
least two centers. The centers must be strictly monotonic and the bin
edges inferred within each interval must fit inside it. An unsupported
request raises ``ValueError``.

Explicit wavelengths can use :attr:`~speclib.InstrumentProfile.explicit_intervals`,
which include any extended coverage, such as the edges of
:ref:`SOSS order 1 <soss-coverage>`. The result's ``valid_intervals``
then describe the returned bin extents. The profile's recommended limits
remain in ``meta["instrument_profile"]["valid_intervals_um"]``.

Untrimmed observations and detector gaps
----------------------------------------

Keep the original wavelength array when it extends beyond a detector
or crosses a gap. Here a simulated wavelength grid spans the gap between
NIRSpec detectors. A single warning reports the excluded bins.

.. code-block:: python

   wavelengths = np.linspace(3.5, 4.0, 501) * u.um
   prediction = source.observed_by(profile, wavelength=wavelengths, on_invalid="nan")
   good = prediction.valid_mask
   print(good.sum(), "of", good.size, "bins modeled")
   print(prediction.valid_intervals)

   # A flat comparison spectrum with 1% errors on the same axis
   data = np.ones(wavelengths.size) * unit
   errors = 0.01 * data
   residuals = (data[good] - prediction.flux[good]) / errors[good]

``on_invalid="nan"`` preserves the requested length and order, including
descending axes. It infers edges from the **entire array** before excluding
bins. Trimming first can change neighboring bin widths. A supported bin
must fit completely within one detector interval and have calibration
coverage for convolution. A center inside the detector can still fail
this test. If no bin qualifies, the call raises ``ValueError``.

Here 400 of the 501 bins are supported. Unsupported bins contain ``NaN``.
The boolean ``valid_mask`` records coverage
independently of the flux values. The ``requested_bins`` and
``valid_bins`` entries in ``meta["instrument_profile"]`` give the counts.
Use the same mask for the model, observations and errors.

For the default and generated sampling, gaps contain no samples.
Plot each interval separately as in the
:doc:`instrument notebook <../tutorials/instrument_profiles>`.
``valid_intervals`` has shape ``(n, 2)`` or is ``None`` for unrestricted
spectra. :doc:`Resampling and binning <spectra>` reject bins crossing gaps
or sampled limits. Before regularizing, broadening or matching again,
select one continuous, supported interval with ``select_wavelength()``.
Inherited slicing, arithmetic and serialization can lose coverage limits.

Applying profiles to grids
--------------------------

Match a high-resolution grid once, then interpolate the predictions. This
example requests part of SOSS order 2, including some wavelengths beyond
its red limit.

.. code-block:: python

   import astropy.units as u
   import numpy as np
   from speclib import SpectralGrid

   grid = SpectralGrid(
       (5700, 5800), (4.5, 4.5), (0, 0), model_grid="phoenix-aces",
       wl_min=0.96 * u.um, wl_max=1.02 * u.um,
   )
   observed_wave = np.linspace(0.97, 1.01, 81) * u.um
   observed = grid.observed_by(
       "jwst/niriss/soss/order2", wavelength=observed_wave, on_invalid="nan",
   )
   model = observed.get_spectrum(5750, 4.5, metallicity=0.0, interpolate=True)
   print(model.flux[observed.valid_mask].shape)

Every model in the new grid shares one mask. Interpolation preserves
unsupported columns without affecting supported bins. ``get_spectrum()``
retains instrument metadata and coverage. ``get_flux()`` returns just the
flux densities.

Source requirements
-------------------

Supply continuous, finite flux without a user mask or uncertainty, sampled
at least twice per target FWHM. The input resolution element must be
negligible relative to the target. A numeric ``meta["native_resolving_power"]``
at or below the profile's maximum applicable resolving power raises
``ValueError``. Higher values and descriptive labels prompt a warning.
Without a value, use the library's resolution information.

The source and calibration must cover all contributing kernels, including
their normalization and bracketing samples. Source light in an output gap
can contribute wings on a detector. The default and generated axes require
padding around the full profile. For explicit centers only the requested
bin extents and local padding are needed. **Insufficient source coverage
or sampling still raises an error** with ``on_invalid="nan"``.

Supported bins agree to roundoff with strict calculations using identical
bin edges and convolution windows. Changing the window can change the
numerical integration grid. See :doc:`resolution` for the measured accuracy,
sampling limits and assumptions for high signal-to-noise fits.
