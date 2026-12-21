"""OMC inference. Import Gain first to initialize the bundled atombit source path."""
from gain import Candidate as LegacyGainPredictor
from gain_direct import Candidate as GainPredictor

__all__ = ["GainPredictor", "LegacyGainPredictor"]
