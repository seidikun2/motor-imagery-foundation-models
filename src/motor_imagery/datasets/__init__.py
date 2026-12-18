"""Readers emit individual EEG trials, including explicit exclusion records."""

from .core import Trial, validated
from .download import download_stieger
from .stieger import read_stieger
from .wap import read_wap

__all__ = ["Trial", "validated", "download_stieger", "read_stieger", "read_wap"]
