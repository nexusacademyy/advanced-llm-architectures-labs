"""rag/chunkers.py - fixed, recursive and sentence-aware chunking, at most SIZE characters each."""
import re

SIZE, OVERLAP = 800, 100


def fixed(text, size=SIZE, overlap=OVERLAP):
    """Every size characters, stepping back overlap each time. Blind to words and sentences."""
    step = size - overlap
    return [text[i:i + size] for i in range(0, max(len(text) - overlap, 1), step)]


def recursive(text, size=SIZE, seps=("\n\n", "\n", " ", "")):
    """Split on the first separator present, merge pieces up to size, recurse into any piece
    still too big with the next separator - paragraph, then line, then word, then character.
    The separator stays at the start of the piece that follows it."""
    if len(text) <= size:
        return [text] if text.strip() else []
    sep = next(s for s in seps if s == "" or s in text)
    rest = seps[seps.index(sep) + 1:]
    pieces = list(text) if sep == "" else re.split(f"(?={re.escape(sep)})", text)
    out, cur = [], ""
    for p in pieces:
        if len(p) > size:
            if cur.strip():
                out.append(cur)
            cur = ""
            out += recursive(p, size, rest)
        elif len(cur) + len(p) <= size:
            cur += p
        else:
            if cur.strip():
                out.append(cur)
            cur = p
    if cur.strip():
        out.append(cur)
    return [c.strip() for c in out if c.strip()]


def headings(text, size=SIZE):
    """The recursive splitter told about this corpus: cut before a '## ' heading first."""
    return recursive(text, size, ("\n## ", "\n\n", "\n", " ", ""))


SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(`])|\n\s*\n")


def sentences(text, size=SIZE):
    """Pack whole sentences (paragraph breaks count as boundaries) up to size characters.
    A single sentence longer than size falls back to the fixed cut."""
    out, cur = [], ""
    for s in (x.strip() for x in SENT.split(text)):
        if not s:
            continue
        if len(s) > size:
            if cur:
                out.append(cur)
                cur = ""
            out += fixed(s, size, 0)
        elif not cur:
            cur = s
        elif len(cur) + 1 + len(s) <= size:
            cur += " " + s
        else:
            out.append(cur)
            cur = s
    if cur:
        out.append(cur)
    return out


STRATEGIES = {"fixed-0": lambda t: fixed(t, overlap=0), "fixed-100": fixed, "recursive": recursive,
              "sentences": sentences, "headings": headings}
