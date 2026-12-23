"""lin_gen.py - generate with the RECURRENT form: one token in, the state updated, one token out.
Checked against the parallel form on the same text. Greedy, so every run prints the same."""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
import bench, data
import linear_attn as la

_, vocab = data.load("train")
m = bench.checkpoint("linear", "checkpoints/linear.pt", vocab).eval()
stoi = {c: i for i, c in enumerate(vocab)}


@torch.no_grad()
def step(tok, pos, states):
    """One token through the model, each attention layer carrying (S, z) instead of a cache."""
    x = m.tok(torch.tensor([[tok]])) + m.pos(torch.tensor([pos]))
    for i, blk in enumerate(m.blocks):
        a, h = blk.attn, blk.attn.h
        q, kk, v = a.qkv(blk.ln1(x)).split(x.size(-1), dim=2)
        q, kk, v = (t.view(1, 1, h, -1).transpose(1, 2) for t in (q, kk, v))
        S, z = states[i]
        qf, kf = la.phi(q[:, :, 0]), la.phi(kk[:, :, 0])
        S = S + kf[..., None] * v[:, :, 0, None, :]
        z = z + kf
        y = (qf[:, :, None, :] @ S).squeeze(-2) / ((qf * z).sum(-1, keepdim=True) + 1e-6)
        states[i] = (S, z)
        x = x + a.proj(y.reshape(1, 1, -1))
        x = x + blk.mlp(blk.ln2(x))
    return m.head(m.ln_f(x))[0, -1], states


prompt = "Once upon a time"
hd = m.blocks[0].attn.qkv.out_features // 3 // m.blocks[0].attn.h
states = [(torch.zeros(1, 6, hd, hd), torch.zeros(1, 6, hd)) for _ in m.blocks]
toks = [stoi[c] for c in prompt]
for pos, t in enumerate(toks):
    logits, states = step(t, pos, states)
while len(toks) < 200:
    toks.append(int(logits.argmax()))
    logits, states = step(toks[-1], len(toks) - 1, states)
text = "".join(vocab[t] for t in toks)
print("recurrent form, greedy, 200 characters:")
for i in range(0, 200, 80):
    print("  " + text[i:i + 80].replace("\n", " "))
with torch.no_grad():
    par = m(torch.tensor([toks[:199]]))[0][0].argmax(-1).tolist()
same = sum(a == b for a, b in zip(par[len(prompt) - 1:], toks[len(prompt):]))
print(f"parallel form agrees on {same} of {200 - len(prompt)} generated characters")
print(f"state carried at the end: {len(states)} layers x {tuple(states[0][0].shape[1:])}, "
      f"the same size as after the first token")
