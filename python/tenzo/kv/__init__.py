"""KV-cache fake-quantization simulator for Hugging Face models.

    from tenzo.kv import HFRunner, score_windows
    runner = HFRunner("Qwen/Qwen2.5-0.5B", device="cuda", dtype="fp32")
    score_windows(runner, {"en": "en.ids", "uk": "uk.ids"}, ["fp", "S3+s4r32"], "out", model_name="qwen2.5-0.5b")

Submodules: `schemes` (quantizers), `attention` (the architecture-independent HF hook), `runners` (HFRunner,
BitNetRunner), `llamacpp` (LlamaCppRunner: the real KV cache types of llama.cpp), `ggml_quant` (the cache types of llama.cpp as simulator schemes), `scoring` (score files), `data` (ids and windows). Importing this package does not import
transformers; the runners do.
"""
__version__ = "0.1.0"

from . import schemes  # noqa: F401  (torch only)
from . import ggml_quant  # noqa: F401  (registers the ggml:* and cmp:* schemes of the T54 bridge; torch only)


def __getattr__(name):
    if name in ("HFRunner", "BitNetRunner"):
        from . import runners

        return getattr(runners, name)
    if name == "LlamaCppRunner":
        from .llamacpp import LlamaCppRunner

        return LlamaCppRunner
    if name == "score_windows":
        from .scoring import score_windows

        return score_windows
    raise AttributeError(name)
