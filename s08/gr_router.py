"""gr_router.py - Granite's router, straight from the installed transformers source (comments dropped)."""
import inspect, re, textwrap
import transformers
from transformers.models.granitemoe import modeling_granitemoe as g

src, start = inspect.getsourcelines(g.GraniteMoeTopKRouter)
keep = [(i, l) for i, l in enumerate(src, start) if i >= start + 9]           # after the class docstring
print(f"transformers {transformers.__version__}   granitemoe/modeling_granitemoe.py   "
      f"lines {keep[0][0]}-{keep[-1][0]}, class {g.GraniteMoeTopKRouter.__name__}")
body = textwrap.dedent("".join(re.sub(r"\s+# .*$", "", l.rstrip()) + "\n" for _, l in keep))
print("\n".join(l for l in body.splitlines() if l.strip() and not l.strip().startswith("super()")))
