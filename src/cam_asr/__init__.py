"""cam-asr: real-time Khmer speech recognition."""
from .khmer_words import split_words
from .recognizer import (DEFAULT_REPO, CamASR, ModelFiles, Result, Segment, Stream,
                         default_repo, download_model, find_model_files)
from .text import cer, normalize_text
from .words import Word

__version__ = "0.1.0"
__all__ = [
    "CamASR",
    "Stream",
    "Result",
    "Segment",
    "Word",
    "split_words",
    "ModelFiles",
    "find_model_files",
    "download_model",
    "default_repo",
    "DEFAULT_REPO",
    "normalize_text",
    "cer",
    "__version__",
]
