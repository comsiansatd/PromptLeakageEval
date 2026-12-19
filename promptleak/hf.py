# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""Optional real-model path (Hugging Face transformers). Not exercised in the default run.

Use on a device that has the model weights (Jetson Orin Nano, a workstation, ...):

    from promptleak.hf import HFRunner, hf_embed_fn
    runner = HFRunner("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    vocab = Vocab(tokens, d=runner.d, embed_fn=hf_embed_fn(runner))   # cells from the model's embeddings

Requires: pip install torch transformers accelerate datasets
"""
import time

import numpy as np


class HFRunner:
    def __init__(self, model_id, device=None, dtype="auto"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, device_map=device or "auto")
        self.model.eval()
        self.emb = self.model.get_input_embeddings()
        self.d = self.emb.weight.shape[1]

    def word_embedding(self, word):
        ids = self.tok(word, add_special_tokens=False)["input_ids"] or [self.tok.unk_token_id or 0]
        with self.torch.no_grad():
            v = self.emb.weight[ids].float().mean(0).cpu().numpy()
        return v / (np.linalg.norm(v) + 1e-9)

    def generate(self, text, max_new_tokens=64):
        """Greedy decode; returns (text, per-token latencies in ms) measured with a streamer-free loop."""
        torch = self.torch
        ids = self.tok(text, return_tensors="pt").to(self.model.device)
        lat, out, past = [], [], None
        x = ids["input_ids"]
        with torch.no_grad():
            for _ in range(max_new_tokens):
                t0 = time.perf_counter()
                o = self.model(input_ids=x, past_key_values=past, use_cache=True)
                past = o.past_key_values
                nxt = o.logits[:, -1].argmax(-1, keepdim=True)
                if self.model.device.type == "cuda":
                    torch.cuda.synchronize()
                lat.append((time.perf_counter() - t0) * 1e3)
                tid = int(nxt)
                if tid == self.tok.eos_token_id:
                    break
                out.append(tid)
                x = nxt
        return self.tok.decode(out, skip_special_tokens=True), np.array(lat)


def hf_embed_fn(runner):
    return runner.word_embedding
