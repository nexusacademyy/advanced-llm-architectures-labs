"""show_meta.py - everything the root model is sent on its first turn, and nothing else."""
from rlm_min import SYSTEM, metadata
from needle import haystack, QUERY

context, _ = haystack()
first = SYSTEM + metadata(context) + "\n\nQuery: " + QUERY
print(metadata(context))
print()
print(f"system prompt {len(SYSTEM)} chars + metadata and query = {len(first):,} chars")
print(f"the context itself: {len(context):,} chars, {len(context) / len(first):,.0f} x more")
