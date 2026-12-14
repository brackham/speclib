Citation
========

If ``speclib`` contributes to published work, cite both:

#. the Zenodo record for the version used and
#. Rackham & de Wit (2024), *Toward Robust Corrections for Stellar
   Contamination in JWST Exoplanet Transmission Spectra*,
   `doi:10.3847/1538-3881/ad5833
   <https://doi.org/10.3847/1538-3881/ad5833>`_.

The `concept DOI <https://doi.org/10.5281/zenodo.7868049>`_ in
``CITATION.cff`` identifies speclib across releases. Open the archive's
version list and select the tag matching ``speclib.__version__``. For example,
`v0.1.0b16 <https://doi.org/10.5281/zenodo.24949647>`_ has version DOI
``10.5281/zenodo.24949647``.

Model library citations
-----------------------

Also cite the data product underlying your result:

* PHOENIX-ACES-AGSS-COND-2011 (``phoenix-aces``): `Husser et al. (2013)
  <https://doi.org/10.1051/0004-6361/201219058>`_.
* SPHINX I V4 (``sphinx-i``): `Zenodo data record 11392341
  <https://doi.org/10.5281/zenodo.11392341>`_ and `Iyer et al. (2023)
  <https://doi.org/10.3847/1538-4357/acabc2>`_, as requested by the data
  record.
* SPHINX II V3 (``sphinx-ii``): `Iyer et al. (2026)
  <https://doi.org/10.3847/1538-4357/ae285d>`_ and the `V3 spectral archives
  <https://doi.org/10.5281/zenodo.18476556>`_.
* MPS-ATLAS: `Kostogryz et al. (2023)
  <https://doi.org/10.3847/2515-5172/acc180>`_, the `Edmond v3 data release
  <https://doi.org/10.17617/3.NJ56TR>`_, `Witzke et al. (2021)
  <https://doi.org/10.1051/0004-6361/202140275>`_, and `Kostogryz et al.
  (2022) <https://doi.org/10.1051/0004-6361/202243722>`_.
* Smitha et al. stellar surface components: `Smitha et al. (2025)
  <https://doi.org/10.3847/2041-8213/ad9aaa>`_ and the `Edmond v1.0 data
  release <https://doi.org/10.17617/3.HS2EE6>`_.
* Kostogryz et al. specific intensities: `Kostogryz et al. (2026)
  <https://arxiv.org/abs/2606.21912>`_ and the `Kostogryz Edmond V1.0 release
  <https://doi.org/10.17617/3.FBTIYY>`_.
* PHOENIX/1D NewEra V3 (HSR, Gaia, JWST, and LowRes): `Hauschildt et al. (2025)
  <https://doi.org/10.1051/0004-6361/202554171>`_ and `FDR release 3.5
  <https://doi.org/10.25592/uhhfdm.18108>`_ of the V3 spectral products.
  When using supplemental HSR models, also cite the
  `additional-model record 17936 <https://doi.org/10.25592/uhhfdm.17936>`_.

See :doc:`models/index` for each selector's product and
:ref:`legacy-libraries` for DRIFT-PHOENIX and NextGen references.

Data licenses and attribution
-----------------------------

The MIT license covers speclib's software. Models are downloaded into the
library cache from the archives cited above. The SPHINX I and II records and
both NewEra records specify CC BY 4.0. The three Edmond records for MPS-ATLAS,
Smitha and Kostogryz specify CC0 1.0. Cite the authors and version of each
dataset you use. For PHOENIX-ACES, a redistribution license for the original
FITS library could not be verified; consult the
`Göttingen archive <https://phoenix.astro.physik.uni-goettingen.de/>`_
before redistributing cached spectra.

Instrument profiles
-------------------

Report the mode and configuration, then cite the resolving-power and
coverage sources listed in the :doc:`instrument reference
<user_guide/instrument_provenance>`. The profile's ``provenance`` gives
the calibration identifiers and checksums. The installed package includes
attributions in ``speclib/data/instruments/NOTICE.md``.

Filter profiles
---------------

When using SVO profiles, cite the SVO Filter Profile Service
(`Rodrigo et al. 2024 <https://doi.org/10.1051/0004-6361/202449998>`_)
and the survey's response and calibration references. A filter's ``meta``
contains ``ProfileReference`` and ``CalibrationReference`` when SVO supplies
them. Record the exact filter ID and the snapshot hash with the result.
