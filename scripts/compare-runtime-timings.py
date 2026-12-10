"""Compare two sets of completed Ludium runtime timing reports in milliseconds."""

import argparse
from collections import Counter, defaultdict
from html import escape
import json
from math import ceil
from pathlib import Path
from statistics import median


def read_reports(directory: Path):
    samples = defaultdict(list)
    statuses = Counter()
    for path in sorted(directory.glob("*.json")):
        report = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(report, dict) or report.get("schema_version") != 1:
            raise ValueError(f"Unsupported runtime report: {path}")
        operation = report["operation"]
        status = report["status"]
        statuses[(operation, status)] += 1
        if status != "ready":
            continue
        stages = {**report["stages_ms"], "total": report["total_ms"]}
        for stage, duration in stages.items():
            if type(duration) is not int or duration < 0:
                raise ValueError(f"Invalid duration for {stage} in {path}")
            samples[(operation, stage)].append(duration)
    return samples, statuses


def percentile95(values):
    return sorted(values)[ceil(len(values) * 0.95) - 1]


def stats(values):
    if not values:
        return ("—", "—", "—")
    return (len(values), f"{median(values):.1f}", percentile95(values))


def cell(value):
    return escape(str(value)).replace("|", "\\|").replace("\n", " ").replace("\r", "")


def row(*values):
    return "| " + " | ".join(map(cell, values)) + " |"


def comparison(before, after):
    print(row("Режим", "Этап", "До, n", "До, p50 мс", "До, p95 мс",
              "После, n", "После, p50 мс", "После, p95 мс", "Снижение p50"))
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for operation, stage in sorted(before.keys() | after.keys()):
        old = before.get((operation, stage), [])
        new = after.get((operation, stage), [])
        change = "—"
        if old and new and median(old) > 0:
            change = f"{100 * (1 - median(new) / median(old)):+.1f}%"
        print(row(operation, stage, *stats(old), *stats(new), change))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path, help="directory of baseline runtime-timings JSON files")
    parser.add_argument("after", type=Path, help="directory of candidate runtime-timings JSON files")
    args = parser.parse_args()
    for directory in (args.before, args.after):
        if not directory.is_dir():
            parser.error(f"not a directory: {directory}")
    try:
        before, before_status = read_reports(args.before)
        after, after_status = read_reports(args.after)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    print(row("Режим", "Статус", "До, n", "После, n"))
    print("|---|---|---:|---:|")
    for key in sorted(before_status.keys() | after_status.keys()):
        print(row(*key, before_status[key], after_status[key]))
    print()
    comparison(before, after)


if __name__ == "__main__":
    main()
