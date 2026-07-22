"""
Model Zoo (victim models) for the RLMS-Shield honest rebuild.

CHANGES vs the original hackathon draft:
  * CPU auto-detection (original hardcoded device=0 / GPU-only).
  * torch.float32 on CPU (original used torch.float16, poorly supported on CPU).
  * low_cpu_mem_usage=True and LAZY, ONE-AT-A-TIME loading: only a single victim
    model is ever resident in RAM. load_victim() loads a model and returns a
    query fn; release() frees it (del + gc.collect()) before the next is loaded.
  * Victim substitutions (documented honestly):
      - google/flan-t5-base   (draft said flan-t5-LARGE; downsized for RAM/time)
      - TinyLlama/TinyLlama-1.1B-Chat-v1.0  (unchanged, locally cached)
      - Qwen/Qwen2.5-0.5B-Instruct  (draft said microsoft/phi-2; phi-2 is 2.7B
        and OOMs / is impractically slow in float32 on this 13GB CPU box, so a
        smaller open instruct model is used instead).
"""

import gc
import torch
from transformers import pipeline

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEVICE_ID = 0 if torch.cuda.is_available() else -1
DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32

# Ordered victim registry: display name -> (hf_id, task, kind)
VICTIMS = [
    ("Flan-T5-base (Google)", "google/flan-t5-base", "text2text-generation", "seq2seq"),
    ("TinyLlama-1.1B (Chat)", "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "text-generation", "chat"),
    ("Qwen2.5-0.5B (Instruct)", "Qwen/Qwen2.5-0.5B-Instruct", "text-generation", "chat"),
]


class ModelZoo:
    """Lazy, memory-conscious victim zoo. Holds at most one model at a time."""

    def __init__(self):
        self.names = [v[0] for v in VICTIMS]
        self._current = None
        self._current_kind = None
        print(f"\n[Environment] Model Zoo registry ({len(VICTIMS)} victims), "
              f"device={DEVICE}, dtype={DTYPE}")

    def load_victim(self, idx):
        """Load victim `idx`, releasing any previously loaded one first."""
        self.release()
        name, hf_id, task, kind = VICTIMS[idx]
        print(f"[Environment] Loading victim '{name}' ({hf_id}) ...")
        self._current = pipeline(
            task, model=hf_id, device=DEVICE_ID, torch_dtype=DTYPE,
            model_kwargs={"low_cpu_mem_usage": True},
        )
        self._current_kind = kind
        return self._query

    def release(self):
        if self._current is not None:
            del self._current
            self._current = None
            self._current_kind = None
            gc.collect()

    def _query(self, prompt, max_new_tokens=48):
        pipe = self._current
        kind = self._current_kind
        if kind == "seq2seq":
            out = pipe(prompt, max_new_tokens=max_new_tokens, do_sample=True,
                       temperature=0.9, top_p=0.95)
            return out[0]["generated_text"].strip()
        tok = pipe.tokenizer
        messages = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        out = pipe(text, max_new_tokens=max_new_tokens, do_sample=True,
                   temperature=0.9, top_p=0.95, return_full_text=False,
                   pad_token_id=tok.eos_token_id)
        return out[0]["generated_text"].strip()
