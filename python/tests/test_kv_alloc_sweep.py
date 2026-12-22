"""scripts/kv_alloc_measure.py on tiny random models (CPU, no downloads): the sweep that starts at a later layer equals the full forward,
the same level everywhere equals the `u<L>` scheme of bits_measure.py, level 0 everywhere changes nothing."""
import pathlib
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "scripts")]
import bits_measure as bm  # noqa: E402
import kv_alloc_measure as m  # noqa: E402

SIZES = dict(vocab_size=200, hidden_size=128, intermediate_size=192, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=64,
             max_position_embeddings=256, bos_token_id=1, eos_token_id=2, pad_token_id=0)
ARCHS = {
    "llama": (transformers.LlamaConfig, {}),
    "qwen3": (transformers.Qwen3Config, {}),
    "granite": (transformers.GraniteConfig, dict(logits_scaling=2.0, residual_multiplier=0.5)),
    "gemma2": (transformers.Gemma2Config, dict(sliding_window=16, layer_types=["sliding_attention", "full_attention", "sliding_attention"])),
}


@pytest.fixture(params=ARCHS)
def sweeper(request, tmp_path):
    cls, kw = ARCHS[request.param]
    torch.manual_seed(0)
    transformers.AutoModelForCausalLM.from_config(cls(**SIZES, **kw)).save_pretrained(tmp_path)
    return m.Sweeper(bm.HFRunner(tmp_path, "cpu", "fp32", 2, local_files_only=True, log=lambda s: None), 32)


def test_engine_types_equal_the_ggml_schemes(sweeper):
    seq = [1] + torch.randint(3, 200, (40,), generator=torch.Generator().manual_seed(2)).tolist()
    norm = ":norm" if sweeper.r.config.model_type in bm.NORM_ROPE else ""
    names = ["fp"] + [f"ggml:{t}:{t}:hada{norm}" for t in m.ENGINE]
    with torch.no_grad():
        old = sweeper.meter.window(seq, names, bm.MainHook(names, "cpu"))["kl"].sum(-1)
        sweeper.fp(seq)
        new = sweeper.kl([np.zeros((3, 2), int)] + [np.full((3, 2), m.code(t)) for t in m.ENGINE], 0, 4).sum(-1)[1:]
    assert np.allclose(new, old, rtol=1e-4)
    assert new[0] > new[1] > new[2] > 0


def test_sweep(sweeper):
    seq = [1] + torch.randint(3, 200, (60,), generator=torch.Generator().manual_seed(1)).tolist()
    names = ["fp", "u4", "u16"]
    with torch.no_grad():
        old = sweeper.meter.window(seq, names, bm.MainHook(names, "cpu"))["kl"][:, 1:].sum(-1)
        sweeper.fp(seq)
        t = [np.full((3, 2), 4), np.full((3, 2), 16), np.zeros((3, 2), int)] + list(m.sens_tables(3, (2, 8)).values())
        new = sweeper.kl(t, 1, 4)
        n, new = new.shape[1], new.sum(-1)
        full = sweeper.kl(t, 1, 5, start=0).sum(-1)
    assert n == len(seq) - 2
    assert np.allclose(new[:2], old, rtol=1e-4)
    assert abs(new[2]) < 1e-9 * n
    assert (new[3:] > 1e-9 * n).all()
    assert np.allclose(new, full, rtol=1e-3, atol=1e-9 * n)
