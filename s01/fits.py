"""Which model sizes fit in this machine's memory? Weights only - arithmetic, no guessing."""
mem = {}
for line in open("/proc/meminfo"):
    k, v = line.split(":")
    mem[k] = int(v.split()[0]) * 1024
GiB = 1024 ** 3
avail = mem["MemAvailable"]
print(f"MemTotal      {mem['MemTotal'] / GiB:5.1f} GiB")
print(f"MemAvailable  {avail / GiB:5.1f} GiB   (right now - other work shares this box)")
print()
print("params    fp32 weights   fits?     bf16 weights   fits?")
for p in (0.1e9, 0.4e9, 1.3e9, 3e9, 7e9):
    row = f"{p / 1e9:4.1f} B "
    for nbytes in (4, 2):
        need = p * nbytes
        row += f"   {need / GiB:6.1f} GiB     {'yes' if need < avail else 'NO ':3s}"
    print(row)
print()
print("weights only: activations, the KV cache and the runtime come on top")
