"""Write down the machine every number in results.md was measured on."""
import datetime, os, platform
import torch, transformers

flags = open("/proc/cpuinfo").read().split("flags")[1].split("\n")[0].split()
model = [l for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
kb = [l for l in open("/proc/meminfo") if l.startswith("MemTotal")][0].split()[1]
print("# BENCH - the machine behind every row of results.md")
print()
print(f"- recorded:      {datetime.date.today().isoformat()}")
print(f"- cpu:           {model.split(':', 1)[1].strip()}")
print(f"- logical cpus:  {os.cpu_count()}")
print(f"- avx2 / avx512: {'avx2' in flags} / {'avx512f' in flags}")
print(f"- memory:        {int(kb) / 1024 ** 2:.1f} GiB, no swap relied on")
print(f"- gpu:           none (cuda available: {torch.cuda.is_available()})")
print(f"- python:        {platform.python_version()}")
print(f"- torch:         {torch.__version__} ({torch.get_num_threads()} threads)")
print(f"- transformers:  {transformers.__version__}")
