Spectral grids and binned grids
===============================

.. currentmodule:: speclib

SpectralGrid
------------

``get_flux()`` returns the nearest or interpolated flux as an Astropy Quantity. ``get_spectrum()``
uses the same parameter selection and returns an independent Speclib Spectrum,
including wavelength, flux, instrument provenance and coverage metadata.

.. autoclass:: SpectralGrid
   :members: valid_intervals, valid_mask, get_flux, get_spectrum, redden, deredden, set_spectral_resolution, set_spectral_resolving_power, set_variable_resolving_power, observed_by

BinnedSpectralGrid
------------------

``get_flux()`` returns independent flux densities aligned with the explicit
bin centers and widths.

.. autoclass:: BinnedSpectralGrid
   :members: get_flux, get_spectrum
