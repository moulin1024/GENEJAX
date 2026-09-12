"""Sample NUMA-node physical occupancy; topology identifies Grace vs HBM."""
import json
from pathlib import Path
import time

paths = sorted(Path('/sys/devices/system/node').glob('node[0-9]*/meminfo'))
while True:
    nodes = {}
    for path in paths:
        values = {}
        for line in path.read_text().splitlines():
            fields = line.split()
            if len(fields) >= 4 and fields[2] in {'MemTotal:', 'MemFree:', 'MemUsed:'}:
                values[fields[2].rstrip(':')] = int(fields[3]) * 1024
        nodes[path.parent.name] = values
    print(json.dumps({'time': time.time(), 'numa_bytes': nodes}), flush=True)
    time.sleep(1)
