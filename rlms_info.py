"""rlms_info.py - what is inside the rlms image, and how long each system prompt is."""
import sys
from importlib.metadata import metadata, version
from rlm.utils.prompts import RLM_SYSTEM_PROMPT, ORCHESTRATOR_ADDENDUM
from rlm_min import SYSTEM

print(f"python {sys.version.split()[0]}   rlms {version('rlms')}   openai {version('openai')}")
print(f"rlms licence: {metadata('rlms')['License-Expression']}")
print(f"rlms system prompt      {len(RLM_SYSTEM_PROMPT):>5,} chars")
print(f"  + orchestrator part   {len(ORCHESTRATOR_ADDENDUM):>5,} chars")
print(f"our rlm_min.py SYSTEM   {len(SYSTEM):>5,} chars")
