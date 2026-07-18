"""Benchmark subsystem (stub).

Reserved for on-hardware performance measurements of catalogued models.
No implementation yet — interface intentionally undefined.

Planned scope (subject to change):
  - per-model timings: prompt eval (tok/s), generation (tok/s), load time
  - per-quant comparison (Q4_K_M vs Q5_K_M vs BF16 …) on a fixed hardware target
  - separate `data/benchmark.db` (one .db per subsystem, by convention)

See README.md in this folder.
"""
from __future__ import annotations
