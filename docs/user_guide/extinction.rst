Interstellar extinction
=======================

How much fainter will a cool dwarf look in Gaia *G* because of dust along
the line of sight? Let’s start with a PHOENIX model of a 3500 K star.
We’ll keep enough of the spectrum to predict its near-infrared flux as
well.

.. code-block:: python

   import astropy.units as u
   from speclib import Filter, SED, Spectrum, band_extinction

   star = Spectrum.from_grid(
       teff=3500, logg=5.0, metallicity=0.0,
       wl_min=0.25 * u.um, wl_max=3.0 * u.um,
   )
   dust = dict(ebv=0.10, rv=3.1, law="G23")
   reddened = star.redden(**dust)

We’ve assumed a color excess of :math:`E(B-V) = 0.10` mag. If you know
:math:`A_V` instead, you can pass it directly to :meth:`~speclib.Spectrum.redden`.
Since :math:`A_V = R_V E(B-V)`, the following call gives you the same
spectrum with the default extinction law and :math:`R_V = 3.1`.

.. code-block:: python

   reddened = star.redden(av=0.31 * u.mag)

Both calls leave ``star`` unchanged. To remove the extinction, use the
same dust parameters with :meth:`~speclib.Spectrum.deredden`.

.. code-block:: python

   recovered = reddened.deredden(**dust)

If you’re using `dustmaps <https://dustmaps.readthedocs.io/en/latest/examples.html>`_,
check which quantity and units your map returns and how much of the
sightline it covers. For a nearby star, you may need the reddening out to
its distance. Follow the map authors’ calibration to convert the estimate
to :math:`E(B-V)` or :math:`A_V` in magnitudes before passing it to Speclib.

Predicting and correcting photometry
------------------------------------

You can now use the reddened spectrum to predict the mean flux density
in Gaia *G* and 2MASS *J*. The model gives you the flux at the stellar
surface. To predict the flux at Earth, you’ll also need to multiply by
:math:`(R_\star/d)^2`, where :math:`d` is the distance to the star.

.. code-block:: python

   g = Filter("GAIA/GAIA3.G")
   j = Filter("2MASS/2MASS.J")
   sed = SED(reddened, [g, j])
   print(sed.flux)

For a catalog correction, all you need from the model is the shape of
the intrinsic spectrum. :func:`~speclib.band_extinction` integrates the
flux with and without extinction through the same filter. The overall
scale cancels in the ratio.

.. code-block:: python

   a_g = band_extinction(star, g, **dust)
   a_j = band_extinction(star, j, **dust)
   print(a_g, a_j)

For this star, you should find about 0.218 mag in *G* and 0.085 mag
in *J*. A hotter star contributes more of its *G*-band photons at short
wavelengths, where the dust removes more light. That’s why the same dust
can give you a different :math:`A_G` for each star in a cluster.

Suppose you measure :math:`G = 12.345` mag and a *J*-band flux density
of 85 mJy. Subtract the extinction from the magnitude and multiply the
flux density by the inverse transmission in its band.

.. code-block:: python

   g_intrinsic = 12.345 * u.mag - a_g
   j_intrinsic = 85 * u.mJy * 10**(0.4 * a_j.to_value(u.mag))

Use a spectrum that resolves the stellar features across the filter,
including its wings. ``band_extinction`` uses the same :doc:`detector
weighting <photometry>` as :func:`~speclib.apply_filter`. It also evaluates
the dust transmission between samples. This matters for coarse spectra,
where reddening just the sampled wavelengths can miss features in the
extinction curve.

Choosing a law and wavelength range
------------------------------------

The default, ``G23`` (`Gordon et al. 2023 <https://doi.org/10.3847/1538-4357/accb59>`_),
covers 0.0912–32 µm and :math:`2.3 \le R_V \le 5.6`. Speclib uses the
`default normalization <https://dust-extinction.readthedocs.io/en/stable/dust_extinction/normalization_details.html>`_
in ``dust_extinction`` (`Gordon 2024 <https://doi.org/10.21105/joss.07023>`_).
The law’s :math:`A_V` sets the scale of the curve. For the extinction
through a particular *V* filter, use ``band_extinction`` with that filter.

To compare with a study that adopted the Fitzpatrick law and
:math:`R_V = 4`, you can hold :math:`A_V` fixed and recalculate the
correction. Use :func:`~speclib.extinction_curve` to inspect
:math:`A_\lambda/A_V` at wavelengths of interest.

.. code-block:: python

   from speclib import extinction_curve

   a_g_f99 = band_extinction(star, g, av=0.31, rv=4.0, law="F99")
   curve = extinction_curve([0.44, 0.55, 1.25] * u.um, rv=4.0, law="F99")

``F99`` (`Fitzpatrick 1999 <https://doi.org/10.1086/316293>`_),
``CCM89`` (`Cardelli et al. 1989 <https://doi.org/10.1086/167900>`_) and
``O94`` (`O’Donnell 1994 <https://doi.org/10.1086/173713>`_) each cover
0.1 to :math:`3\frac{1}{3}` µm and :math:`2 \le R_V \le 6`.

The native PHOENIX spectrum starts at 500 Å, beyond the UV limit of
all four laws. That’s why we selected a wavelength range when loading
the model. By default, ``redden`` and ``deredden`` raise an error if any
wavelength falls outside the law’s range. To keep the full axis, use
``on_invalid="nan"``. Speclib warns you and marks unsupported samples
with NaN and a false ``valid_mask`` entry. For a band correction, only
the contributing passband needs to be covered.

Comparing with an observed spectrum
-----------------------------------

Suppose you’d like to model part of the 1.4 µm water band with
JWST/NIRISS SOSS. Apply the extinction before you convolve the model
and bin it onto the observed wavelengths. Here we’ll use a short stretch
of order 1 with illustrative bin centers.

.. code-block:: python

   import numpy as np

   centers = np.linspace(1.36, 1.44, 81) * u.um
   soss = reddened.observed_by("jwst/niriss/soss/order1", wavelength=centers)

For a spotted star, first combine the spectra of the photosphere and
spots, then redden the composite spectrum. If you’re comparing a grid
of models behind the same dust, :meth:`~speclib.SpectralGrid.redden`
applies one extinction curve to all of them. You can then match the
reddened grid to the :doc:`instrument profile <instrument_profiles>`.
