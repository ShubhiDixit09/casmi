"""Audit canonical candidate keys from a replay against a fixed held-out manifest.

Usage: python candidate_coverage.py truth.json stages.jsonl
truth.json maps molecule IDs to canonical structure keys. Each JSONL record
contains molecule_id, retrieved, shortlist and final (ordered key lists).
"""
import json
import sys
from collections import Counter
from pathlib import Path


def audit(truth, traces):
    counts = Counter()
    rr_sum = 0.0
    seen = set()
    for row in traces:
        query = row["molecule_id"]
        if query in seen or query not in truth:
            raise ValueError(f"Duplicate or unexpected query {query}")
        seen.add(query)
        key = truth[query]
        stages = [row[name] for name in ("retrieved", "shortlist", "final")]
        for values in stages:
            if not isinstance(values, list) or any(not isinstance(x, str) or not x for x in values):
                raise ValueError(f"Invalid candidate keys for {query}")
        final = stages[-1]
        if len(set(final)) != len(final) or len(final) > 25:
            raise ValueError(f"Invalid final list for {query}")
        # The path also captures candidates introduced after initial retrieval.
        path = "".join("1" if key in values else "0" for values in stages)
        counts[path] += 1
        if path[-1] == "1":
            rr_sum += 1.0 / (final.index(key) + 1)
    if not truth or seen != set(truth):
        raise ValueError(f"Trace coverage {len(seen)}/{len(truth)}")
    hits = sum(n for path, n in counts.items() if path[-1] == "1")
    return dict(n=len(seen), stage_paths=dict(sorted(counts.items())),
                mrr25=rr_sum / len(seen), recall25=hits / len(seen),
                max_gain_from_reordering=(hits - rr_sum) / len(seen))


if __name__ == "__main__":
    truth_path, trace_path = map(Path, sys.argv[1:])
    with trace_path.open(encoding="utf-8") as stream:
        result = audit(json.loads(truth_path.read_text(encoding="utf-8")),
                       (json.loads(line) for line in stream if line.strip()))
    print(json.dumps(result, indent=2))
