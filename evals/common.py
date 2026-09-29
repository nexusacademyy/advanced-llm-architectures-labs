"""common.py - the pretrained pair every section 11 eval uses, loaded one at a time from the local cache.
pythia-160m (attention) and mamba-130m (SSM): same Pile data, same GPT-NeoX tokenizer."""
import os, resource, sys, time
sys.path.insert(0, os.getcwd())                 # archlab: data.py
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {"pythia": "EleutherAI/pythia-160m", "mamba": "state-spaces/mamba-130m-hf"}
transformers.logging.set_verbosity_error()      # the kernel fallback notice was shown in section 6
transformers.utils.logging.disable_progress_bar()


def load(name, threads=8):
    torch.set_num_threads(threads)
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(MODELS[name])
    model = AutoModelForCausalLM.from_pretrained(MODELS[name], dtype=torch.float32).eval()
    return tok, model, time.perf_counter() - t0


def rss_mib():
    """PEAK resident memory of this process so far (ru_maxrss is in KiB on Linux)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def val_text(n_chars):
    """Held-out TinyStories text, the same split every archlab row is scored on."""
    import data
    kept, _ = data.stories()
    n_val = int(len(kept) * data.VAL_FRACTION)
    return "\n\n".join(kept[-n_val:])[:n_chars]
