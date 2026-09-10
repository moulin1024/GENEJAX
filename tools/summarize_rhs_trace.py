"""Summarize Nsight CUDA kernels; optionally emit the hottest kernel name."""
import argparse
import json
import sqlite3

p = argparse.ArgumentParser()
p.add_argument("database")
p.add_argument("--hottest", action="store_true")
args = p.parse_args()
db = sqlite3.connect(f"file:{args.database}?mode=ro", uri=True)
rows = db.execute('''
SELECT s.value, COUNT(*), SUM(k.end-k.start)*1e-6,
AVG(k.end-k.start)*1e-6, MAX(k.registersPerThread),
MAX(k.staticSharedMemory), MAX(k.dynamicSharedMemory),
MAX(k.blockX), MAX(k.blockY), MAX(k.blockZ), MAX(k.gridX),
MAX(k.localMemoryPerThread), MAX(k.localMemoryTotal)
FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName
GROUP BY s.value ORDER BY SUM(k.end-k.start) DESC
''').fetchall()
if args.hottest:
    print(rows[0][0])
else:
    keys = ('kernel', 'calls', 'total_ms', 'mean_ms', 'registers_per_thread',
            'static_shared_bytes', 'dynamic_shared_bytes', 'block_x', 'block_y',
            'block_z', 'grid_x', 'local_bytes_per_thread', 'local_bytes_total')
    print(json.dumps([dict(zip(keys, row)) for row in rows], indent=2))
