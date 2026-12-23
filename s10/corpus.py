"""rag/corpus.py - the section-ten corpus: the docstrings of the Python standard library.
Built from the interpreter that runs it (PSF License 2.0), one document per module, so it
is identical on every run with the same Python and needs no download."""
import importlib, inspect, json, pkgutil, re, sys, warnings

SKIP = {"antigravity", "this", "idlelib", "tkinter", "turtle", "turtledemo", "lib2to3", "pydoc_data",
        "ensurepip", "venv", "msilib", "winreg", "winsound", "msvcrt", "nt", "_winapi"}


def sig(obj):
    try:
        return re.sub(r" at 0x[0-9a-f]+", "", str(inspect.signature(obj)))
    except Exception:
        return "(...)"


def modules():
    for m in sorted(sys.stdlib_module_names):
        if m.startswith("_") or m in SKIP:
            continue
        mod = load(m)
        if mod is None:
            continue
        yield mod
        for info in pkgutil.walk_packages(getattr(mod, "__path__", []), m + "."):
            if any(p.startswith("_") or p in ("test", "tests") for p in info.name.split(".")):
                continue
            sub = load(info.name)
            if sub is not None:
                yield sub


def load(name):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return importlib.import_module(name)
    except BaseException:
        return None


def entries(mod):
    for name, obj in sorted(vars(mod).items()):
        if name.startswith("_") or getattr(obj, "__module__", None) != mod.__name__:
            continue
        if inspect.isfunction(obj) or inspect.isclass(obj) or inspect.isbuiltin(obj):
            doc = inspect.getdoc(obj)
            if doc and len(doc) > 40:
                yield f"{mod.__name__}.{name}{sig(obj)}", doc
            if inspect.isclass(obj):
                for mname, meth in sorted(vars(obj).items()):
                    if mname.startswith("_") or not callable(meth):
                        continue
                    mdoc = inspect.getdoc(meth)
                    if mdoc and len(mdoc) > 40:
                        yield f"{mod.__name__}.{name}.{mname}{sig(meth)}", mdoc


def build():
    docs = []
    for mod in modules():
        m = mod.__name__
        parts = [f"# {m}\n\n{inspect.getdoc(mod) or ''}".rstrip()]
        parts += [f"## {head}\n\n{doc}" for head, doc in entries(mod)]
        text = "\n\n".join(parts)
        if len(text) > 200:
            docs.append({"id": m, "text": text})
    return docs


if __name__ == "__main__":
    import os
    os.makedirs("data/rag", exist_ok=True)
    docs = build()
    with open("data/rag/pydocs.jsonl", "w") as f:
        for d in docs:
            f.write(json.dumps(d) + "\n")
    n = sum(len(d["text"]) for d in docs)
    heads = sum(d["text"].count("\n## ") for d in docs)
    print(f"python {sys.version.split()[0]}   modules {len(docs)}   entries {heads:,}   characters {n:,}")
