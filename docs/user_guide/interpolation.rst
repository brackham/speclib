Interpolation and boundaries
============================

Compare a temperature between two PHOENIX-ACES models with its nearest
native spectrum. The fixed gravity and metallicity reduce this example to
interpolation along a single axis.

.. code-block:: python

   from speclib import SpectralGrid

   grid = SpectralGrid((5700, 5800), (4.5, 4.5), (0, 0), model_grid="phoenix-aces")
   nearest = grid.get_spectrum(5740, 4.5, metallicity=0.0)
   interpolated = grid.get_spectrum(5740, 4.5, metallicity=0.0, interpolate=True)
   print(nearest.meta["teff"], interpolated.meta["teff"])

The first call returns the 5700 K model and warns that it differs from the
request. The second combines 60% of the 5700 K flux and 40% of the
5800 K flux.

Interpolation is linear at each wavelength in the three axes
:math:`T_\mathrm{eff}`, :math:`\log g`, and metallicity. It assumes that the
corner spectra share a wavelength axis. Both SPHINX libraries hold C/O fixed.
SPHINX II also fixes cloud treatment, opacity, and mixing length. NewEra fixes
alpha enhancement, and MPS-ATLAS fixes the selected model set.

Exact, nearest, and interpolated requests
-----------------------------------------

An exact query returns the stored flux. Otherwise the default
``interpolate=False`` returns the nearest available model, with a
``UserWarning`` naming the requested and returned parameters.
``interpolate=True`` requires every corner bracketing the query, up to
eight spectra. A missing corner in a loaded grid raises ``ValueError``.

For nearest selection, the grid takes the available row in
``grid.points`` with the smallest Euclidean distance. Differences on each
axis are divided by the median spacing of its distinct loaded coordinates.
The first tied row wins. The distance accounts for grid spacing only.
It does not measure spectral similarity.

A library can lack a combination even when each value lies on its axes. For
example, the reduced NewEra archives have no model at 4600 K, log g = 4.5, and
[M/H] = +0.5, so the default warns and returns the 4500 K model.
``get_spectrum()`` and ``Spectrum.from_grid`` record the returned parameters in
``meta``; ``get_flux()`` returns only the flux. To require the exact model from
``Spectrum.from_grid``, turn the warning into an error:

.. code-block:: python

   import warnings
   from speclib import Spectrum

   with warnings.catch_warnings():
       warnings.filterwarnings("error", message="No .* model available at")
       spectrum = Spectrum.from_grid(
           4600, 4.5, metallicity=0.5, model_grid="newera-jwst",
       )

``Spectrum.from_grid`` warns for each different substitution. A grid warns only
for its first, so that a retrieval can call ``get_flux()`` many times. Later
substitutions by that grid, or by grids derived from it, are silent. Check
``grid.points`` for the models a grid holds.

Nearest selection makes the flux a step function of the stellar parameters. Use
``interpolate=True`` when a fit or sampler must resolve parameters more finely
than the grid spacing.

Bounds and extrapolation
------------------------

Spectral, binned and SED grids expand finite, ordered bounds outward
to the bracketing axis values. Bounds beyond the axis limits are clipped
with a ``UserWarning``. Queries outside the resulting ``teff_bds``, ``logg_bds`` or
``metallicity_bds`` raise ``ValueError`` for both retrieval methods.

``Spectrum.from_grid`` does not run the constructor clipping step. MPS-ATLAS
and SPHINX II reject values beyond the selected set or slice's indexed axes.
By default, PHOENIX-ACES, NewEra and SPHINX I select the nearest available
model for a request beyond their axes and warn as above. Interpolated
requests require bracketing coordinates.
:doc:`Reduced NewEra <../models/newera>` then rejects metallicities outside
its interpolation range with
``FileNotFoundError``, except when an exact one-decimal native lookup succeeds.
