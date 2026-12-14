Quickstart
==========

Load a stellar spectrum and locate the minimum of Hα at a resolving power of
2000. This example uses a PHOENIX-ACES dwarf with :math:`T_\mathrm{eff}=5800` K,
:math:`\log g=4.5` (cgs) and solar [Fe/H]. The first call downloads two FITS
files over FTP (about 19 MB), one for the wavelength scale and one for the surface flux.

.. code-block:: python

   import astropy.units as u
   from speclib import Spectrum

   star = Spectrum.from_grid(
       5800, 4.5, metallicity=0.0, model_grid="phoenix-aces",
       wl_min=650 * u.nm, wl_max=665 * u.nm,
   )
   broadened = star.set_spectral_resolving_power(2000)
   line = broadened.select_wavelength(655 * u.nm, 658 * u.nm)
   i = line.flux.argmin()
   print(line.wavelength[i].to(u.nm), line.flux[i])

The deepest sample is near **656.46 nm** in vacuum. The flux density is
about :math:`4.75\times10^6` erg s⁻¹ cm⁻² Å⁻¹ at the stellar surface.
This locates the minimum on the model grid, without fitting a line profile.

The Gaussian has a full width at half maximum of about 0.33 nm near Hα.
Broadening the wider interval first keeps boundary effects away from the
line. Both operations return new spectra and leave ``star`` unchanged.

* To try the same operations without a model download, see the
  :doc:`quickstart notebook <tutorials/quickstart>`. It plots an absorption
  line before and after resampling.
* :doc:`Choose a library <models/index>` or
  :doc:`interpolate a grid <user_guide/spectral_grids>` for a different star.
* :doc:`Match an observation <user_guide/instrument_profiles>` or
  :doc:`calculate synthetic photometry <user_guide/photometry>`.
