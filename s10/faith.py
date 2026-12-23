"""rag/faith.py - a check you can read: is every name in the answer in a source it cites?"""
import re

CITE = re.compile(r"\[(\d+)\]")
NAME = re.compile(r"\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+")      # a dotted name: shutil.copytree


def check(answer, sources):
    if answer.strip() == "NOT IN SOURCES":
        return "REFUSED", "the model said the sources do not answer it"
    cited = sorted({int(n) for n in CITE.findall(answer)})
    if not cited:
        return "NO CITATION", "an answer with nothing to check it against"
    if any(n < 1 or n > len(sources) for n in cited):
        return "BAD CITATION", f"cites {cited}, only 1 to {len(sources)} exist"
    text = "\n".join(sources[n - 1] for n in cited)
    names = sorted(set(NAME.findall(CITE.sub("", answer))))
    missing = [x for x in names if x not in text]
    if missing:
        return "UNSUPPORTED", f"{', '.join(missing)} not in cited {cited}"
    return "GROUNDED", f"cites {cited}; names {', '.join(names) or 'none'} found there"
