#!/usr/bin/env python3
"""bits_measure.py for models that do not fit the card (results/2026-12-23_big/PLAN.md): the weights are never compressed, part of the layers waits in host memory.

    python scripts/big_measure.py --model gemma-3-12b-pt --stage ntrex --no-lstar --levels 8,11,16,23,32,64 --extra noq,q4_0 --out OUT
    BIG_WEIGHTS_GB=4 python scripts/big_measure.py --model llama-3.2-3b ...      force offloading (gates)

The measurement (schemes, hooks, KL, files) is bits_measure.py itself; only the runner is replaced:
  - regime legacy32 as before: Linear weights bf16, cast to fp32 per call, every activation fp32;
  - decoder layers: the first ones stay on the card, each of the others is copied to the card before its forward and dropped after it (outside of it its parameters are empty tensors,
    so a use at the wrong moment fails instead of giving a wrong number);
  - the embedding is looked up in host memory in bf16 and cast to fp32 before any scaling, which equals the fp32 table of legacy32; the LM head is a bf16 copy on the card;
  - the number of resident layers is chosen for the longest window of a language; out of memory halves it and starts the language again.
"""
import json
import os
import sys

import torch

import bits_measure as B
from tenzo.kv.runners import HFRunner

BIG = B.ROOT / "results/2026-12-23_big"
B.MODELS.update({
    "nemo-12b": ("mistralai/Mistral-Nemo-Base-2407", "a4477a2f977929a969745b69bbd62e03043551a5", "nemo", "Mistral", 0),
    "phi-4-14b": ("microsoft/phi-4", "2db69c1c3e91a05d2c64a3185acfbaf36f744e25", "phi4", "Phi", 0),
    "falcon3-10b": ("tiiuae/Falcon3-10B-Base", "34bb99a889fe0426412da3dd2b46e6f64c8fd003", "falcon3", "Falcon3", 0),
    "olmo-2-13b": ("allenai/OLMo-2-1124-13B", "3fefddc1bf18a30e1d9b91000271630718f2aa8b", "olmo2", "OLMo-2", 0),
    "gemma-3-27b-pt": ("unsloth/gemma-3-27b-pt", "eb493e07419db4938e915c619689bb513181aebb", "gemma3", "Gemma-3", 0),
    "mistral-small-24b": ("mistralai/Mistral-Small-24B-Base-2501", "b0a2e4ed093c26997495ae625528f81ea04b749f", "mistral_small", "Mistral", 0),
    "gemma-3-12b-it": ("unsloth/gemma-3-12b-it", "9478e665381f42974aa06177b019352fb6291876", "gemma3", "Gemma-3", 0),
    "mamaylm-12b": ("INSAIT-Institute/MamayLM-Gemma-3-12B-IT-v2.0", "3cb02013b6b37cfe10f4b3da0fcddc1acef7f244", "gemma3", "Gemma-3", 0),
    "pllum-12b": ("CYFRAGOVPL/PLLuM-12B-base", "9bca997ec8cdd7bfb87c668dcd52199a091f66e3", "nemo", "Mistral", 0),
})
NEW_GROUPS = ("nemo", "phi4", "mistral_small")
GB = 1e9


class StreamRunner(HFRunner):
    def __init__(self, model, device="cuda", dtype="legacy32", threads=None, device_map=None, **kw):
        assert dtype == "legacy32" and device_map is None
        super().__init__(model, "cpu", dtype, threads, **kw)
        self.device = dev = torch.device(device)
        cuda = dev.type == "cuda"
        self.lm_w = self.lm_w.data.to(torch.bfloat16).to(dev)                    # exact: legacy32 only widened it
        self.lm_b = None if self.lm_b is None else self.lm_b.data.to(dev)
        self._embedding()
        for name, child in self.inner.named_children():
            if name != "layers" and child is not self.model.get_input_embeddings():
                child.to(dev)
        head = self.model.get_output_embeddings()
        head.weight = torch.nn.Parameter(torch.empty(0), requires_grad=False)     # its own copy is no longer needed
        self.layers, self.store = list(self.inner.layers), []
        for layer in self.layers:
            for b in layer.buffers():
                b.data = b.data.to(dev)
            pars = []
            for p in layer.parameters():
                x = p.data
                if cuda:
                    try:
                        x = x.pin_memory()
                    except RuntimeError as e:                                    # slower copies, same numbers
                        print("not pinned:", str(e)[:100], flush=True)
                        cuda = False
                p.data = torch.empty(0)
                pars.append((p, x))
            self.store.append(pars)
        self.size = [sum(x.numel() * x.element_size() for _, x in pars) for pars in self.store]
        self.resident, self.streamed = 0, 0
        for i, layer in enumerate(self.layers):
            layer.register_forward_pre_hook(lambda m, a, i=i: self._load(i))
            layer.register_forward_hook(lambda m, a, o, i=i: self._drop(i))

    def _embedding(self):
        emb = self.model.get_input_embeddings()
        w = emb.weight.data.to(torch.bfloat16)
        assert torch.equal(w.float(), emb.weight.data)
        scale = getattr(emb, "embed_scale", None)                                # Gemma 3 scales inside the module, in the dtype of the table (fp32 in legacy32)
        scale = None if scale is None else torch.as_tensor(scale).float().to(self.device)
        emb.weight = torch.nn.Parameter(torch.empty(0), requires_grad=False)

        def forward(ids):
            x = torch.nn.functional.embedding(ids.cpu(), w).to(self.device).float()
            return x if scale is None else x * scale

        emb.forward = forward

    def _load(self, i):
        if i >= self.resident:
            for p, x in self.store[i]:
                p.data = x.to(self.device, non_blocking=True)
            self.streamed += self.size[i]

    def _drop(self, i):
        if i >= self.resident:
            for p, _ in self.store[i]:
                p.data = torch.empty(0)

    def place(self, budget):
        """Keep the first layers that fit into `budget` bytes on the card."""
        for i in range(len(self.layers)):                                        # drop first: no two placements at once
            for p, _ in self.store[i]:
                p.data = torch.empty(0)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self.resident, used = 0, 0
        for i, s in enumerate(self.size):
            if used + s > budget:
                break
            for p, x in self.store[i]:
                p.data = x.to(self.device)
            used += s
            self.resident = i + 1
        return used

    def budget(self, tokens, rows):
        """Bytes left for weights when the longest window has `tokens` tokens: attention scores of all rows in about four copies, activations, one streamed layer."""
        if "BIG_WEIGHTS_GB" in os.environ:
            return float(os.environ["BIG_WEIGHTS_GB"]) * GB
        if self.device.type != "cuda":
            return sum(self.size) / 2
        c = self.config.get_text_config()
        torch.cuda.empty_cache()
        free = torch.cuda.mem_get_info()[0] + sum(self.size[:self.resident])
        need = 4.5 * rows * c.num_attention_heads * tokens ** 2 * 4 + 6 * rows * tokens * c.intermediate_size * 4 + 2 * max(self.size) + 1.5 * GB
        return max(0, free - need)


_read_ids, _run_pair = B.read_ids, B.run_pair


def read_ids(corpus, group, lang, limit):
    keep = B.IDS
    try:
        B.IDS = BIG / "ids" if group in NEW_GROUPS else keep
        return _read_ids(corpus, group, lang, limit)
    finally:
        B.IDS = keep


def run_pair(meter, corpus, lang, group, batches, out, limit, eager, log):
    r = meter.r
    seqs, _ = B.read_ids(corpus.removesuffix("iso").removesuffix("wq"), group, lang, limit)
    b = r.budget(max(map(len, seqs)), max(len(rows) for rows, _ in batches))
    while True:
        used, r.streamed = r.place(b), 0
        log(f"{corpus} {lang}: {r.resident} of {len(r.layers)} layers on the card ({used / GB:.1f} of {sum(r.size) / GB:.1f} GB)")
        try:
            res = _run_pair(meter, corpus, lang, group, batches, out, limit, eager, log)
            return dict(res, resident_layers=r.resident, layers=len(r.layers), resident_gb=round(used / GB, 2), streamed_gb=round(r.streamed / GB, 1))
        except torch.cuda.OutOfMemoryError:
            if not r.resident:
                raise
        b = used / 2
        log("out of memory, fewer layers on the card")


def main():
    B.HFRunner, B.read_ids, B.run_pair = StreamRunner, read_ids, run_pair
    B.main()


if __name__ == "__main__":
    main()
