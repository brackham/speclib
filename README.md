# Speclib

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.7868049-blue)](https://doi.org/10.5281/zenodo.7868049)
[![Documentation Status](https://app.readthedocs.org/projects/speclib/badge/?version=latest)](https://speclib.readthedocs.io/en/latest/)
[![Installation smoke test](https://github.com/brackham/speclib/actions/workflows/installation.yml/badge.svg?branch=main)](https://github.com/brackham/speclib/actions/workflows/installation.yml)
[![License: MIT](https://img.shields.io/github/license/brackham/speclib)](https://github.com/brackham/speclib/blob/main/LICENSE)

**Tools for working with stellar spectral libraries.**

Speclib is a Python package for accessing and working with stellar spectral libraries. It provides a consistent interface to stellar atmosphere models, along with tools for spectral interpolation, resolution matching, and synthetic photometry.

## Installation

Speclib supports Python 3.11–3.13.

The PyPI distribution name is `astrospeclib`. After the first PyPI release, install it with `python -m pip install astrospeclib` and use `import speclib`. The unrelated PyPI project named `speclib` uses the same import name and needs a separate environment.

To install the published GitHub beta in a fresh environment:

```bash
python -m pip install git+https://github.com/brackham/speclib.git@v0.1.0b16
```

Or install the latest development version from `main`:

```bash
python -m pip install git+https://github.com/brackham/speclib.git@main
```

When moving from a GitHub beta to the renamed distribution, use a fresh environment or remove the old beta before [installing Speclib](https://speclib.readthedocs.io/en/latest/installation.html). You can [reuse your cached models](https://speclib.readthedocs.io/en/latest/user_guide/model_libraries.html#library-cache) in the new environment.

## Documentation

Documentation, tutorials, model library descriptions, and the API reference are available at **[speclib.readthedocs.io](https://speclib.readthedocs.io/)**.

## Citation

If you use Speclib in published work, please cite both:

1. The [Zenodo software archive](https://doi.org/10.5281/zenodo.7868049), preferably the DOI for the specific version used.
2. Rackham & de Wit (2024), [AJ, 168, 82](https://doi.org/10.3847/1538-3881/ad5833).

Please also cite the underlying stellar model libraries used in your analysis. See the [citation guide](https://speclib.readthedocs.io/en/latest/citation.html) for the appropriate references.

## License

Speclib code is distributed under the [MIT License](LICENSE). Downloaded model grids and filter profiles retain their upstream terms. Bundled instrument tables carry [calibration attributions](src/speclib/data/instruments/NOTICE.md).
