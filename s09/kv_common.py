"""kv_common.py - SmolLM2-135M (Apache-2.0) for section 9: fp32, from the local cache."""
import os, sys, time, json, glob
sys.path.insert(0, os.getcwd())                 # archlab: data.py
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
import torch
import transformers
transformers.utils.logging.disable_progress_bar()

REPO = "HuggingFaceTB/SmolLM2-135M"
torch.set_num_threads(8)


def config_path(repo=REPO):
    d = os.path.expanduser("~/.cache/huggingface/hub/models--" + repo.replace("/", "--"))
    return glob.glob(d + "/snapshots/*/config.json")[0]


def load():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(REPO)
    model = AutoModelForCausalLM.from_pretrained(REPO, dtype=torch.float32).eval()
    return tok, model


def val_ids(tok, n):
    """the first n tokens of the held-out TinyStories text every archlab row is scored on"""
    import data
    kept, _ = data.stories()
    text = "\n\n".join(kept[-int(len(kept) * data.VAL_FRACTION):])[:20000]
    return tok(text, return_tensors="pt").input_ids[:, :n]


def cache_bytes(cache):
    return sum(l.keys.nbytes + l.values.nbytes for l in cache.layers)
