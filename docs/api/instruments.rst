Instrument profiles
===================

See the :doc:`instrument reference <../user_guide/instrument_provenance>`
for configurations, wavelength limits and calibration sources. Use
:meth:`speclib.Spectrum.observed_by` or
:meth:`speclib.SpectralGrid.observed_by` to apply a profile.

.. autofunction:: speclib.list_instrument_profiles

.. autofunction:: speclib.get_profile

.. autoclass:: speclib.InstrumentProfile
   :members: resolving_power_at, explicit_intervals, provenance
