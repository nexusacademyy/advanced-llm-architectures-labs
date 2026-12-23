"""gr_trace.py - load Granite, route a short prompt and 2,048 tokens of validation text through all 24
layers, record every router choice (to checkpoints/granite-routes.pt), then answer one question."""
import textwrap, time
from gr_common import REPO, ROUTES, load, rss_gib, val_text
import torch
import transformers

PROMPT = "The cat sat on the mat. def add(a, b): return a + b"
print(f"torch {torch.__version__}   transformers {transformers.__version__}   threads {torch.get_num_threads()}")
tok, model, secs = load()
print(f"loaded {REPO} in fp32 in {secs:.1f} s")
layers = model.model.layers
seen = []
for layer in layers:
    layer.block_sparse_moe.router.register_forward_hook(lambda m, i, o: seen.append(o))


def route(ids):
    seen.clear()
    with torch.no_grad():
        model(ids)
    idx = torch.stack([o[0] for o in seen]).to(torch.int8)             # layer, token, 8 expert ids
    w = torch.stack([o[1] for o in seen]).half()                         # layer, token, 8 weights
    mass = torch.stack([torch.softmax(o[2], -1).topk(8, -1).values.sum(-1) for o in seen]).half()
    return idx, w, mass


p_ids = tok(PROMPT, return_tensors="pt").input_ids
p_idx, p_w, _ = route(p_ids)
print(f"prompt       {p_ids.shape[1]} tokens routed through {len(layers)} layers")
v_ids = tok(val_text(12000), return_tensors="pt").input_ids[:, :2048]
t0 = time.perf_counter()
v = [route(v_ids[:, s:s + 512]) for s in range(0, 2048, 512)]
v_idx, v_w, v_mass = (torch.cat([c[j] for c in v], 1) for j in range(3))
print(f"validation   {v_ids.shape[1]:,} tokens routed in {time.perf_counter() - t0:.1f} s   "
      f"= {v_idx.numel():,} expert picks recorded")
torch.save({"prompt_ids": p_ids[0], "prompt_idx": p_idx, "prompt_w": p_w,
            "val_ids": v_ids[0], "val_idx": v_idx, "val_w": v_w, "val_mass": v_mass}, ROUTES)
print(f"saved        {ROUTES}")
chat = tok.apply_chat_template([{"role": "user", "content": "In one sentence, what does a router do?"}],
                               add_generation_prompt=True, return_tensors="pt", return_dict=True)
t0 = time.perf_counter()
with torch.no_grad():
    out = model.generate(**chat, max_new_tokens=24, do_sample=False)
dt, n = time.perf_counter() - t0, out.shape[1] - chat["input_ids"].shape[1]
text = tok.decode(out[0, chat["input_ids"].shape[1]:], skip_special_tokens=True).strip()
print("answer       " + "\n             ".join(textwrap.wrap(text, 86)))
print(f"generate     {n} new tokens in {dt:.1f} s = {n / dt:.1f} tokens per second, greedy")
print(f"peak RSS     {rss_gib():.2f} GiB")
