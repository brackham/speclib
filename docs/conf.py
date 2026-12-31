# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import speclib

# Keep published mode/source tables synchronized with the packaged metadata.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _instrument_tables import write_tables

write_tables(Path(__file__).resolve().parent)

project = "Speclib"
copyright = "2021–2026, Benjamin V. Rackham"
author = "Benjamin V. Rackham"
release = speclib.__version__
version = release

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "_notebook_downloads",
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
]

myst_enable_extensions = [
    "dollarmath",
]

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
templates_path = ["_templates"]
autosummary_generate = True
autodoc_typehints = "description"
# The class already heads each group in the page navigation.
toc_object_entries_show_parents = "hide"
autodoc_member_order = "bysource"

# Notebook kernels inherit the tutorial-only SVO snapshots during the build.
os.environ["SPECLIB_LIBRARY_PATH"] = str(Path(__file__).parent.resolve() / "tutorials/_data")

# Every tutorial is deliberately lightweight and offline.  Executing notebooks
# here keeps rendered output synchronized with the source checkout without
# committing generated notebook output.
nb_execution_mode = "auto"
nb_execution_timeout = 120
nb_execution_raise_on_error = True


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "furo"
html_title = f"Speclib {release}"
html_theme_options = {
    "top_of_page_buttons": ["view"],
    "source_repository": "https://github.com/brackham/speclib/",
    "source_branch": os.environ.get("READTHEDOCS_GIT_COMMIT_HASH", "main"),
    "source_directory": "docs/",
}
