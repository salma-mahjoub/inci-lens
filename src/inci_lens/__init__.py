"""Read cosmetic ingredient lists from product photos."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("inci-lens")
except PackageNotFoundError:  # run from a source folder without installing, e.g. on Colab
    __version__ = "0+unknown"
