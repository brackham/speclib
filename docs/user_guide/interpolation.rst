Interpolation and boundaries
============================

Compare a temperature between two PHOENIX-ACES models with its nearest
native spectrum. The fixed gravity and metallicity reduce this example to
interpolation along a single axis.

.. code-block:: python

   from speclib import SpectralGrid

   grid = SpectralGrid((5700, 5800), (4.5, 4.5), (0, 0), model_grid="phoenix-aces")
   interpolated = grid.get_spectrum(5740, 4.5, metallicity=0.0)
   nearest = grid.get_spectrum(5740, 4.5, metallicity=0.0, interpolate=False)
   print(interpolated.meta["teff"], nearest.meta["teff"])

The first spectrum combines 60% of the 5700 K flux and 40% of the
5800 K flux. The second returns the 5700 K model.

Interpolation is linear at each wavelength in the three axes
:math:`T_\mathrm{eff}`, :math:`\log g`, and metallicity. It assumes that the
corner spectra share a wavelength axis. Both SPHINX libraries hold C/O fixed.
SPHINX II also fixes cloud treatment, opacity, and mixing length. NewEra fixes
alpha enhancement, and MPS-ATLAS fixes the selected model set.

Exact, nearest, and interpolated requests
-----------------------------------------

An exact query returns the stored flux. Otherwise the default
``interpolate=True`` requires every corner bracketing the query, up to
eight spectra. A missing corner in a loaded grid raises ``ValueError``.

With ``interpolate=False`` the grid selects the available row in
``grid.points`` with the smallest Euclidean distance. Differences on each
axis are divided by the median spacing of its distinct loaded coordinates.
The first tied row wins. The distance accounts for grid spacing only.
It does not measure spectral similarity.

Bounds and extrapolation
------------------------

Spectral, binned and SED grids expand finite, ordered bounds outward
to the bracketing axis values. Bounds beyond the axis limits are clipped
with a ``UserWarning``. Queries outside the resulting ``teff_bds``, ``logg_bds`` or
``metallicity_bds`` raise ``ValueError`` for both retrieval methods.

``Spectrum.from_grid`` does not run the constructor clipping step. MPS-ATLAS
and SPHINX II reject values beyond the selected set or slice's indexed axes.
:doc:`Reduced NewEra <../models/newera>` rejects metallicities outside
its interpolation range with
``FileNotFoundError``, except when an exact one-decimal native lookup succeeds.
Interpolated requests require bracketing temperature and gravity coordinates.
