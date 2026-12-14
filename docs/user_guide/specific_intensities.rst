Comparing specific intensities across a stellar disk
====================================================

Measure how much fainter the solar analog appears toward the limb in a
broad optical band. A :class:`~speclib.SpecificIntensityGrid` holds all
native viewing angles for a single stellar model and magnetic state.

.. code-block:: python

   import astropy.units as u
   from speclib import SpecificIntensityGrid

   print(SpecificIntensityGrid.available_models())
   print(SpecificIntensityGrid.available_magnetic_states())
   disk = SpecificIntensityGrid.from_library(
       "kostogryz2026", model="G2", metallicity=0.0, magnetic_state="ssd",
   )
   print(disk.mu, disk.intensity.shape)

   center = disk.at_mu(1.0)
   limb = disk.at_mu(0.5)
   band = [550] * u.nm
   width = [100] * u.nm
   ratio = limb.bin(band, width).intensity / center.bin(band, width).intensity
   print(ratio[0])

Here :math:`\mu=\cos\theta` measures the viewing angle from the surface
normal. Over 500–600 nm, the mean intensity at :math:`\mu=0.5` is about 70%
of its disk-center value. This average gives equal weight per wavelength.
:math:`I_\lambda(\mu)` retains a per-steradian unit, which cancels in the
ratio. Surface flux :math:`F_\lambda` integrates intensity over direction
with a projection factor.

:meth:`~speclib.SpecificIntensityGrid.at_mu` selects an exact native value.
Indexing, iteration and selection return independent spectra. See
:doc:`../models/kostogryz2026` for the available simulations and an
example of loading just one position.

Working with one direction
---------------------------

Broaden the ``limb`` spectrum from the previous example to :math:`R=50`
in the optical.

.. code-block:: python

   optical = limb.select_wavelength(400 * u.nm, 800 * u.nm)
   broadened = optical.set_spectral_resolving_power(50)
   print(broadened.intensity.unit)

Wavelength selection, regularization, resampling and convolution preserve
the specific-intensity class and unit. Binning returns a
:class:`~speclib.BinnedSpecificIntensitySpectrum`. The nonuniform,
low-resolution sampling suits broad bands. For convolution, choose a
target width much larger than the input resolution element.
