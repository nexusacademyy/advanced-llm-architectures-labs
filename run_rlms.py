"""run_rlms.py - the official rlms library on the same needle task, root model served by
ra-ollama. The library is the authors'; this driver and its printing are ours."""
import sys, time
from importlib.metadata import version
from rlm import RLM
from rlm.logger import RLMLogger
from needle import haystack, QUERY, EXPECTED

ROOT = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-coder:7b"
ITERS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
t0 = time.time()


class Trace(RLMLogger):
    """Print each iteration as the library logs it: what the root wrote, what ran."""
    def log(self, it):
        super().log(it)
        n = self.iteration_count
        tag = f"iteration {n}" if n <= ITERS else "out of iterations, asked for an answer"
        print(f"{tag}  at {time.time() - t0:.0f} s  reply {len(it.response)} chars"
              f"  code blocks {len(it.code_blocks)}")
        if not it.code_blocks and it.response.strip():
            print(f"   reply starts: {it.response.strip()[:62]!r}")
        for b in it.code_blocks[:2]:
            for line in b.code.strip().splitlines()[:4]:
                print(f"   | {line[:86]}")
            out = (b.result.stdout or "") + (b.result.stderr or "")
            print(f"   output {len(out)} chars: {out.strip()[:62]!r}")


rlm = RLM(backend="openai",
          backend_kwargs={"model_name": ROOT, "base_url": "http://ra-ollama:11434/v1",
                          "api_key": "ollama"},
          environment="local",          # exec() in THIS process - a throwaway container
          max_iterations=ITERS,
          sampling_args={"temperature": 0, "seed": 1337},
          logger=Trace())
context, at = haystack()
print(f"rlms {version('rlms')}   root {ROOT}   max_iterations {ITERS}")
print(f"query: {QUERY}")
res = rlm.completion(context, root_prompt=QUERY)
print()
print(f"answer {res.response.strip()[:40]!r}   expected {EXPECTED!r}   "
      f"correct {EXPECTED in (res.response or '')}")
print(f"wall {time.time() - t0:.0f} s")
