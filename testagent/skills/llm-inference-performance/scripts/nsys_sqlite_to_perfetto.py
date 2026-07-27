#!/usr/bin/env python3
"""Convert an Nsight Systems SQLite export to Perfetto/Chrome Trace JSON."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any, Iterable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("sqlite", type=Path, help="NSYS SQLite export")
    parser.add_argument("output", type=Path, help="Perfetto trace JSON")
    return parser.parse_args()


def table_names(db: sqlite3.Connection) -> set[str]:
    return {row[0] for row in db.execute("select name from sqlite_master where type='table'")}


def columns(db: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in db.execute(f"pragma table_info({table})")}


def host_ids(global_tid: int | None) -> tuple[int, int]:
    # NSYS stores GlobalTid as (globalPid << 24) | tid.
    value = int(global_tid or 0)
    return value >> 24, value & 0xFFFFFF


def complete_event(name: str, category: str, start: int, end: int,
                   pid: int, tid: int, args: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "name": name,
        "cat": category,
        "ph": "X",
        "ts": start / 1000.0,
        "dur": max(end - start, 0) / 1000.0,
        "pid": pid,
        "tid": tid,
        "args": args or {},
    }


def rows(db: sqlite3.Connection, query: str) -> Iterable[sqlite3.Row]:
    try:
        yield from db.execute(query)
    except sqlite3.OperationalError as error:
        raise RuntimeError(f"SQLite query failed: {query}") from error


def convert(source: Path, output: Path) -> tuple[int, dict[str, int]]:
    db = sqlite3.connect(source)
    db.row_factory = sqlite3.Row
    available = table_names(db)
    string_ids = dict(db.execute("select id,value from StringIds")) if "StringIds" in available else {}
    events: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    metadata: set[tuple[str, int, int]] = set()

    def add(event: dict[str, Any]) -> None:
        events.append(event)
        counts[event.get("cat", "metadata")] = counts.get(event.get("cat", "metadata"), 0) + 1

    def host_metadata(pid: int, tid: int) -> None:
        if ("process", pid, 0) not in metadata:
            metadata.add(("process", pid, 0))
            name = next((r[0] for r in db.execute("select name from PROCESSES where pid=? limit 1", (pid,))), f"Host process {pid}") if "PROCESSES" in available else f"Host process {pid}"
            events.append({"name": "process_name", "ph": "M", "pid": pid, "tid": 0, "args": {"name": name}})
        if ("thread", pid, tid) not in metadata:
            metadata.add(("thread", pid, tid))
            events.append({"name": "thread_name", "ph": "M", "pid": pid, "tid": tid, "args": {"name": f"Host thread {tid}"}})

    def gpu_metadata(device: int, stream: int) -> tuple[int, int]:
        pid = 1_000_000 + device
        if ("process", pid, 0) not in metadata:
            metadata.add(("process", pid, 0))
            events.append({"name": "process_name", "ph": "M", "pid": pid, "tid": 0, "args": {"name": f"GPU {device}"}})
        if ("thread", pid, stream) not in metadata:
            metadata.add(("thread", pid, stream))
            events.append({"name": "thread_name", "ph": "M", "pid": pid, "tid": stream, "args": {"name": f"CUDA stream {stream}"}})
        return pid, stream

    if "NVTX_EVENTS" in available:
        nvtx_cols = columns(db, "NVTX_EVENTS")
        text_id = "textId" if "textId" in nvtx_cols else "NULL as textId"
        text = "text" if "text" in nvtx_cols else "NULL as text"
        for row in rows(db, f"select start,end,globalTid,{text},{text_id},domainId from NVTX_EVENTS where end is not null and end>=start"):
            pid, tid = host_ids(row["globalTid"])
            host_metadata(pid, tid)
            name = row["text"] or string_ids.get(row["textId"], "NVTX range")
            add(complete_event(str(name), "NVTX", row["start"], row["end"], pid, tid, {"domain": row["domainId"]}))

    for table, category in (("CUPTI_ACTIVITY_KIND_RUNTIME", "CUDA Runtime"),
                            ("CUPTI_ACTIVITY_KIND_DRIVER", "CUDA Driver"),
                            ("OSRT_API", "OS Runtime"),
                            ("CUDA_GRAPH_EVENTS", "CUDA Graph Host")):
        if table not in available:
            continue
        for row in rows(db, f"select start,end,globalTid,nameId from {table} where end>=start"):
            pid, tid = host_ids(row["globalTid"])
            host_metadata(pid, tid)
            add(complete_event(string_ids.get(row["nameId"], table), category,
                               row["start"], row["end"], pid, tid))

    if "CUPTI_ACTIVITY_KIND_KERNEL" in available:
        for row in rows(db, "select start,end,deviceId,streamId,shortName,demangledName,correlationId,gridX,gridY,gridZ,blockX,blockY,blockZ from CUPTI_ACTIVITY_KIND_KERNEL where end>=start"):
            pid, tid = gpu_metadata(row["deviceId"], row["streamId"])
            name = string_ids.get(row["shortName"]) or string_ids.get(row["demangledName"], "CUDA kernel")
            args = {key: row[key] for key in ("correlationId", "gridX", "gridY", "gridZ", "blockX", "blockY", "blockZ")}
            add(complete_event(name, "GPU Kernel", row["start"], row["end"], pid, tid, args))

    if "CUPTI_ACTIVITY_KIND_GRAPH_TRACE" in available:
        for row in rows(db, "select start,end,deviceId,streamId,correlationId,graphId,graphExecId from CUPTI_ACTIVITY_KIND_GRAPH_TRACE where end>=start"):
            pid, tid = gpu_metadata(row["deviceId"], row["streamId"])
            add(complete_event("CUDA Graph", "GPU Graph", row["start"], row["end"], pid, tid,
                               {"correlationId": row["correlationId"], "graphId": row["graphId"], "graphExecId": row["graphExecId"]}))

    for table, category, label in (("CUPTI_ACTIVITY_KIND_MEMCPY", "GPU Memcpy", "CUDA memcpy"),
                                   ("CUPTI_ACTIVITY_KIND_MEMSET", "GPU Memset", "CUDA memset"),
                                   ("CUPTI_ACTIVITY_KIND_SYNCHRONIZATION", "GPU Sync", "CUDA synchronization")):
        if table not in available:
            continue
        cols = columns(db, table)
        extras = [name for name in ("bytes", "copyKind", "value", "syncType", "correlationId") if name in cols]
        query = f"select start,end,deviceId,streamId{''.join(',' + name for name in extras)} from {table} where end>=start"
        for row in rows(db, query):
            pid, tid = gpu_metadata(row["deviceId"], row["streamId"])
            add(complete_event(label, category, row["start"], row["end"], pid, tid,
                               {name: row[name] for name in extras}))

    db.close()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        json.dump({"traceEvents": events, "displayTimeUnit": "ns", "otherData": {"source": str(source)}},
                  stream, ensure_ascii=False, separators=(",", ":"))
    return len(events), counts


def main() -> int:
    args = parse_args()
    if not args.sqlite.is_file():
        raise SystemExit(f"SQLite file not found: {args.sqlite}")
    total, counts = convert(args.sqlite, args.output)
    print(f"wrote {args.output} ({total} events: {counts})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
