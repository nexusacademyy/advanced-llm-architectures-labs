"""sink_gen.py - generate far past a 48-token cache: full, window only, window plus 4 sinks."""
from kv_common import load, val_ids
from sinks import evict
import textwrap, torch

tok, model = load()
prompt, NEW, W = val_ids(tok, 32), 160, 48


@torch.no_grad()
def generate(sinks, window):
    rows = len(sinks)
    ids, kv, t = prompt.expand(rows, -1), None, 0
    out = []
    for step in range(NEW):
        x = ids if kv is None else out[-1]
        pos = torch.arange(t, t + x.shape[1]).expand(rows, -1)
        r = model(x, past_key_values=kv, use_cache=True, position_ids=pos)
        kv, t = r.past_key_values, t + x.shape[1]
        out.append(r.logits[:, -1].argmax(-1, keepdim=True))
        evict(kv, sinks, window)
    return torch.cat(out, 1), kv.get_seq_length()


full, n_full = generate([0], 10 ** 9)
cut, n_cut = generate([0, 4], W)
print(textwrap.fill(f"prompt: {tok.decode(prompt[0])}", 99))
print(f"greedy, {NEW} new tokens; showing the last 50 of each\n")
for name, row, n in (("full cache", full[0], n_full), ("window 48, no sinks", cut[0], n_cut),
                     ("window 48 = 4 sinks + 44", cut[1], n_cut)):
    print(f"--- {name}  (cache holds {n} tokens)")
    text = tok.decode(row[NEW - 50:]).replace("\n", " ").encode("ascii", "replace").decode()
    print(textwrap.fill(text.strip(), 96, initial_indent="   ", subsequent_indent="   "))
