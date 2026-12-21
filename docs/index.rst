Speclib
========

.. rubric:: Working with stellar model spectra in Python

Speclib is a Python package for comparing stellar atmosphere models with
observations. It gives you a common interface to libraries such as
PHOENIX-ACES, NewEra, and SPHINX. You can load a single spectrum or build
a grid and interpolate in effective temperature, surface gravity, and
metallicity. Speclib can download the models you need automatically and
save them locally so you can use them again offline.

Suppose you’re fitting the near-infrared spectrum of an M dwarf. How much
does the temperature you infer depend on your choice of model library?
With Speclib, you can broaden high-resolution spectra from each library
to match the resolution of your observations, then resample or bin them
on the same wavelength grid as your data. The built-in
:doc:`instrument profiles <user_guide/instrument_profiles>` for HST and
JWST account for variations in resolving power with wavelength.

If you also have broadband observations of the star, you can calculate
:doc:`synthetic photometry <user_guide/photometry>` using filter curves
from the SVO Filter Profile Service. For studies of limb darkening,
you can use :doc:`specific intensity spectra <user_guide/specific_intensities>`
to see how the spectrum changes from the center of the stellar disk
toward the limb.

Getting started
---------------

Once you’ve :doc:`installed Speclib <installation>`, you can follow along
with the :doc:`quickstart`. We’ll load a model spectrum of a Sun-like star,
broaden it to a resolving power of 2,000, and find the wavelength where
the Hα absorption line is deepest.

You can read the :doc:`tutorials <tutorials/index>` online or download
them as Jupyter notebooks. For example, you can compare an
interpolated spectrum with the nearest model in a grid or see how the
gap between the two NIRSpec detectors affects the wavelength coverage
of an observation.

Documentation
-------------

* The :doc:`user guide <user_guide/index>` has short examples you can
  adapt to your own data.
* The :doc:`model library reference <models/index>` helps you choose a
  grid that covers the stellar parameters and wavelengths you’re interested in.
* The :doc:`instrument reference <user_guide/instrument_provenance>` lists
  the supported HST and JWST configurations, their wavelength coverage,
  and the sources of the resolution estimates.
* The :doc:`API reference <api/index>` gives the arguments, units, and
  return values for individual functions and methods.

Citing Speclib
--------------

If you use Speclib in your research, please cite the software and the
model libraries that contributed to your results. The
:doc:`citation guide <citation>` lists the relevant papers and data releases.

.. toctree::
   :hidden:
   :caption: Getting started

   installation
   quickstart

.. toctree::
   :hidden:
   :maxdepth: 2

   tutorials/index
   user_guide/index

.. toctree::
   :hidden:
   :caption: Scientific reference
   :maxdepth: 2

   models/index
   user_guide/instrument_provenance

.. toctree::
   :hidden:
   :maxdepth: 2

   api/index

.. toctree::
   :hidden:
   :caption: Project

   citation
   contributing
   changelog
