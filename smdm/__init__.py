"""
Purpose: Vendored SMDM GPT pieces used by the 19M backbone.
Inputs: Imported by model/backbone.py.
Outputs: Config and GPT classes.
"""

from smdm.config import Config
from smdm.model import GPT

__all__ = ["Config", "GPT"]
