"""
speclib: Tools for working with stellar spectral libraries.
"""

from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import tomllib

try:
    __version__ = version("astrospeclib")
except PackageNotFoundError:
    try:
        with open(Path(__file__).resolve().parents[2] / "pyproject.toml", "rb") as f:
            _project = tomllib.load(f)["project"]
        __version__ = _project["version"] if _project["name"] == "astrospeclib" else "unknown"
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        __version__ = "unknown"

from .core import (
    Spectrum,
    BinnedSpectrum,
    SpecificIntensitySpectrum,
    BinnedSpecificIntensitySpectrum,
    SpecificIntensityGrid,
    SpectralGrid,
    BinnedSpectralGrid,
)
from .photometry import Filter, SED, SEDGrid, apply_filter, band_extinction, mag_to_flux
from .extinction import extinction_curve
from .instruments import InstrumentProfile, get_profile, list_instrument_profiles
from .utils import (
    download_file,
    download_kostogryz2026_spectra,
    download_mps_atlas_grid,
    download_newera_grid,
    download_phoenix_grid,
    download_smitha2025_spectra,
    download_sphinx_grid,
    download_sphinx_ii_grid,
    available_sphinx_ii_models,
)

__all__ = [
    "InstrumentProfile",
    "get_profile",
    "list_instrument_profiles",
    "Spectrum",
    "BinnedSpectrum",
    "SpecificIntensitySpectrum",
    "BinnedSpecificIntensitySpectrum",
    "SpecificIntensityGrid",
    "SpectralGrid",
    "BinnedSpectralGrid",
    "Filter",
    "SED",
    "SEDGrid",
    "apply_filter",
    "band_extinction",
    "extinction_curve",
    "mag_to_flux",
    "download_file",
    "download_kostogryz2026_spectra",
    "download_phoenix_grid",
    "download_mps_atlas_grid",
    "download_newera_grid",
    "download_smitha2025_spectra",
    "download_sphinx_grid",
    "available_sphinx_ii_models",
    "download_sphinx_ii_grid",
]
