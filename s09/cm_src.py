"""cm_src.py - how each cache stores a new token, from the installed transformers source."""
import inspect
from transformers.cache_utils import DynamicLayer, StaticLayer

for cls, needle in ((DynamicLayer, "torch.cat"), (StaticLayer, "index_copy_")):
    lines, start = inspect.getsourcelines(cls.update)
    print(f"{cls.__name__}.update  ({inspect.getsourcefile(cls).split('site-packages/')[1]})")
    for i, l in enumerate(lines):
        if needle in l and not l.strip().startswith("#"):
            print(f"   {start + i:4d}  {l.strip()}")
