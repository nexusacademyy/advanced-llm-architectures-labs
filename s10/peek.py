"""peek.py MODULE [LINES] - the first lines of one corpus document."""
import json, sys
name, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16
doc = next(json.loads(l) for l in open("data/rag/pydocs.jsonl") if json.loads(l)["id"] == name)
print(f"document '{name}': {len(doc['text']):,} characters, {doc['text'].count(chr(10) + '## ')} entries\n")
for line in doc["text"].split("\n")[:n]:
    print(line[:96])
