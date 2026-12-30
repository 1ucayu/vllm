# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional pytest counters for the unordered-load traffic test only."""

import json
from collections import Counter

import pytest


@pytest.fixture(autouse=True)
def observe_traffic(request, monkeypatch):
    transfers = request.module._Transfers
    start = transfers.start
    counts = Counter()

    def observe(self, step, offload_meta, peer_loads):
        start(self, step, offload_meta, peer_loads)
        new_jobs = offload_meta.store_jobs
        new = set().union(*(self.store_blocks[job] for job in new_jobs))
        pending = set().union(*self.store_blocks.values())
        counts["steps"] += 1
        counts["stores"] += len(new_jobs)
        for blocks in peer_loads.values():
            counts["peer_loads"] += 1
            counts["with_pending_stores"] += bool(pending)
            counts["with_new_stores"] += bool(new)
            counts["overlaps"] += not blocks.isdisjoint(pending)
            counts["same_step_overlaps"] += not blocks.isdisjoint(new)

    monkeypatch.setattr(transfers, "start", observe)
    yield
    print("TRAFFIC", json.dumps({"case": request.node.name, **counts}, sort_keys=True))
