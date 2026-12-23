"""outside.py - can code in this container reach the model server, and the internet?"""
import urllib.request

for url in ("http://ra-ollama:11434/api/version", "https://pypi.org/simple/"):
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            print(f"{url:38s} reached, HTTP {r.status}")
    except OSError as e:
        print(f"{url:38s} refused: {type(e).__name__}")
