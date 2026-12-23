"""gr_common.py - Granite 3.1 1B-A400M for lecture 74: one model, loaded once per script, from the local cache."""
import os, sys, time, resource
sys.path.insert(0, os.getcwd())                 # archlab: data.py
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
import torch

REPO = "ibm-granite/granite-3.1-1b-a400m-instruct"
ROUTES = "checkpoints/granite-routes.pt"
torch.set_num_threads(8)


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(REPO, clean_up_tokenization_spaces=False)


def load():
    from transformers import AutoModelForCausalLM
    t0 = time.perf_counter()
    tok = tokenizer()
    model = AutoModelForCausalLM.from_pretrained(REPO, dtype=torch.float32).eval()
    return tok, model, time.perf_counter() - t0


def rss_gib():
    """PEAK resident memory of this process so far (ru_maxrss is in KiB on Linux)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def val_text(n_chars):
    """The same held-out TinyStories stories every archlab row is scored on."""
    import data
    kept, _ = data.stories()
    n_val = int(len(kept) * data.VAL_FRACTION)
    return "\n\n".join(kept[-n_val:])[:n_chars]
