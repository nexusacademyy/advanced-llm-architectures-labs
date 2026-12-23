"""pt_common.py - the two pretrained models of lecture 57, loaded one at a time, from the local cache."""
import os, sys, time
sys.path.insert(0, os.getcwd())                 # archlab: data.py
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
import resource
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {"mamba": "state-spaces/mamba-130m-hf", "pythia": "EleutherAI/pythia-160m"}
torch.set_num_threads(8)


def load(name):
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(MODELS[name])
    model = AutoModelForCausalLM.from_pretrained(MODELS[name], dtype=torch.float32).eval()
    return tok, model, time.perf_counter() - t0


def rss_mib():
    """PEAK resident memory of this process so far (ru_maxrss is in KiB on Linux)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def val_text(n_chars):
    """The same held-out TinyStories stories every archlab row is scored on."""
    import data
    kept, _ = data.stories()
    n_val = int(len(kept) * data.VAL_FRACTION)
    return "\n\n".join(kept[-n_val:])[:n_chars]
