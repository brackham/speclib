Spectral grids and binned grids
===============================

See :doc:`../user_guide/interpolation` for the rules for sparse libraries,
nearest selection and bounds.

.. currentmodule:: speclib

SpectralGrid
------------

.. autoclass:: SpectralGrid
   :members: valid_intervals, valid_mask, get_flux, get_spectrum, redden, deredden,
             set_spectral_resolution, set_spectral_resolving_power,
             set_variable_resolving_power, observed_by

BinnedSpectralGrid
------------------

.. autoclass:: BinnedSpectralGrid
   :members: get_flux, get_spectrum
