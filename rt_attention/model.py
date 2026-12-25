"""One set of GPT-NeoX weights. Switch only the post-rotary attention operation."""

import numpy as np

from .attention import attention

MODEL = "EleutherAI/pythia-70m"
REVISION = "a39f36b100fe8a5377810d56c3f4789b9c53ac42"
DATASET = "Salesforce/wikitext"
SPLIT = "wikitext-2-raw-v1/validation-00000-of-00001.parquet"


def validation_tokens():
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    import pyarrow.parquet as pq

    path = hf_hub_download(DATASET, SPLIT, repo_type="dataset")
    rows = pq.read_table(path, columns=["text"])["text"].to_pylist()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    ids = tokenizer.encode("\n\n".join(rows), add_special_tokens=False, verbose=False)
    return np.asarray(ids, dtype=np.int64)


def _backend(module, query, key, value, attention_mask, scaling, **kwargs):
    if module.training or kwargs.get("head_mask") is not None:
        raise ValueError("Only inference without head masking is supported")
    # We own the causal mask. The runner never supplies padding or a KV cache.
    window, reference = module.config.rt_mode
    result = attention(query, key, value, window, reference=reference, scale=scaling)
    return result.transpose(1, 2).contiguous(), None


class Pythia:
    def __init__(self, threads, model=None):
        import torch
        from transformers import GPTNeoXForCausalLM
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        torch.set_num_threads(threads)
        torch.manual_seed(5)
        ALL_ATTENTION_FUNCTIONS.register("rt_cpu", _backend)
        if model is None:
            model = GPTNeoXForCausalLM.from_pretrained(
                MODEL,
                revision=REVISION,
                attn_implementation="eager",
                torch_dtype=torch.float32,
                use_safetensors=True,
            )
        self.model = model.cpu().eval()
        self.vocab = model.config.vocab_size
        self.switch(0)

    def switch(self, window, reference=False, original=False):
        config = self.model.config
        config.rt_mode = (window, reference)
        config._attn_implementation = "eager" if original else "rt_cpu"

    def prepare(self, ids):
        import torch

        return torch.as_tensor(ids, dtype=torch.long).unsqueeze(0)

    def logits(self, inputs):
        import torch

        with torch.inference_mode():
            return self.model(inputs, use_cache=False).logits[0]

    def nll(self, ids):
        """Chunk the vocabulary projection to limit memory during validation."""
        import torch
        from torch.nn.functional import cross_entropy

        inputs = self.prepare(ids)
        with torch.inference_mode():
            hidden = self.model.gpt_neox(inputs, use_cache=False).last_hidden_state[0, :-1]
            targets = inputs[0, 1:]
            total = 0.0
            for start in range(0, len(hidden), 128):
                part = slice(start, start + 128)
                logits = self.model.embed_out(hidden[part])
                total += (
                    cross_entropy(logits, targets[part], reduction="none").double().sum().item()
                )
            return total


class Demo:
    """Small deterministic NumPy attention model for disconnected pipeline tests."""

    vocab = 37

    def __init__(self):
        rng = np.random.default_rng(42)
        self.emb = rng.normal(size=(self.vocab, 24)).astype("f")
        self.head = rng.normal(size=(8, self.vocab)).astype("f") * 0.25
        self.switch(0)

    def switch(self, window, reference=False, original=False):
        self.mode = window, reference, original

    def prepare(self, ids):
        return np.asarray(ids, dtype=np.int64)

    def logits(self, inputs):
        q, k, v = np.split(self.emb[inputs], 3, axis=-1)
        window, reference, original = self.mode
        if original:
            # Independent per-position oracle without a mask.
            out = []
            for i, row in enumerate(q):
                s = k[: i + 1] @ row / np.sqrt(8)
                p = np.exp(s - s.max())
                out.append((p / p.sum()) @ v[: i + 1])
            return np.stack(out) @ self.head
        tensors = [x[None, None] for x in (q, k, v)]
        return attention(*tensors, window, reference=reference)[0, 0] @ self.head

    def nll(self, ids):
        logits = self.logits(ids)[:-1].astype(float)
        return (
            np.logaddexp.reduce(logits, axis=1) - logits[np.arange(len(ids) - 1), ids[1:]]
        ).sum()
