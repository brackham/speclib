Building and querying spectral grids
====================================

Load a :class:`~speclib.SpectralGrid` once to evaluate many stellar models
on the same wavelength axis. This small PHOENIX-ACES grid spans two
temperatures and two gravities at solar metallicity.

.. code-block:: python

   import astropy.units as u
   from speclib import SpectralGrid

   grid = SpectralGrid(
       teff_bds=(3900, 4000), logg_bds=(4.5, 5.0), metallicity_bds=(0, 0),
       model_grid="phoenix-aces", wl_min=1.1 * u.um, wl_max=1.4 * u.um,
   )
   print(grid.points, grid.data.shape)
   model = grid.get_spectrum(3950, 4.75, metallicity=0.0, interpolate=True)
   flux = grid.get_flux(3950, 4.75, metallicity=0.0, interpolate=True)

Each row of ``grid.points`` gives the temperature, log g and native
metallicity for a row of ``grid.data``. Columns correspond to
``grid.wavelength``. With ``interpolate=True`` the four models contribute
equally to this midpoint. By default both calls return the
:doc:`nearest native model <interpolation>`. The grid emits a
``UserWarning`` the first time that model differs from the request.

:meth:`~speclib.SpectralGrid.get_spectrum` returns an independent
:class:`~speclib.Spectrum` with coordinates, metadata and any instrument
coverage. :meth:`~speclib.SpectralGrid.get_flux` returns just the independent
flux density array with its unit.

Choosing the grid size
----------------------

Memory use grows with the number of models and wavelengths. Limit the
wavelength range while loading and choose any :doc:`fixed parameters <model_libraries>`
such as C/O before constructing the grid. Inspect ``grid.teffs``,
``grid.loggs`` and ``grid.metallicities`` for the selected axes.
``grid.points`` shows which combinations exist. A sparse grid can have
missing corners even inside its :doc:`aligned bounds <interpolation>`.

Use :doc:`resolution` to broaden the whole grid or
:doc:`instrument_profiles` to predict observations on a detector axis.
The :doc:`grid notebook <../tutorials/spectral_grids>` illustrates
interpolation without a model download.

Precomputing wavelength bins
-----------------------------

When every fit uses the same channels, keep just the
:doc:`binned flux densities <spectra>` for each model. The example uses the
same stellar parameters as above.

.. code-block:: python

   import astropy.units as u
   from speclib import BinnedSpectralGrid

   channels = BinnedSpectralGrid(
       (3900, 4000), (4.5, 5.0), (0, 0), model_grid="phoenix-aces",
       center=[1.20, 1.25, 1.30] * u.um, width=[0.02, 0.02, 0.02] * u.um,
   )
   fluxes = channels.get_flux(3950, 4.75, metallicity=0.0, interpolate=True)
   print(channels.center, fluxes)

The three values follow the order of the supplied centers. For
transmission-weighted passbands, use an :doc:`SED grid <photometry>`.
