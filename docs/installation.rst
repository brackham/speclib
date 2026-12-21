Installation
============

Speclib supports Python 3.11 through 3.13. You can install it with
``pip`` and start working with your own spectra right away. Speclib can
also download stellar model spectra automatically as you need them.

Installing from GitHub
----------------------

Speclib isn’t available on PyPI yet, so we’ll install the latest
development version directly from GitHub. You’ll need Git for this,
and ``pip`` will take care of the Python dependencies.

In a terminal, activate the Python environment you’d like to use and
run the following command.

.. code-block:: bash

   python -m pip install git+https://github.com/brackham/speclib.git@main

Installing from a local copy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If you’d like to explore or modify the source code, you can install
Speclib from a local copy of the repository instead.

.. code-block:: bash

   git clone https://github.com/brackham/speclib.git
   cd speclib
   python -m pip install -e .

The ``-e`` option makes this an *editable* installation. Python imports
Speclib directly from your local copy, so you can try out changes in
a new Python session without reinstalling the package.

Checking your installation
--------------------------

You’ll see Speclib listed as ``astrospeclib`` in the output from ``pip``.
In Python, you import it as ``speclib``. To check that the installation
worked, try asking Speclib for its version in a Python session or a
Jupyter notebook.

.. code-block:: python

   import speclib
   print(speclib.__version__)

If you see a version number, you’re ready for the :doc:`quickstart`.
We’ll load a PHOENIX model spectrum of a Sun-like star and find the
wavelength where the Hα absorption line is deepest.
