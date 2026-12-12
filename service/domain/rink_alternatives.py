"""Rank resurfacing windows with protected reservations and relocation parking constraints."""
from collections import defaultdict
from heapq import heappop, heappush

from . import diagnostics as diag, inventory as fields

REQUIRED = ("rink", "latest_start", "duration", "earliest_start", "max_travel", "group_size")
OPTIONAL = ("limit",)


def asset(data):
    fields.fields(data, ("id", "edges", "capacity", "service_from", "service_until", "surface", "buffer"))
    start, end = fields.interval(data, "service_from", "service_until")
    entries = data["edges"]
    if not isinstance(entries, dict) or len(entries) > 8:
        raise ValueError("Supply up to eight adjacent rink travel costs")
    name = fields.token(data["id"], "id")
    edges = {fields.token(item, "adjacent rink"): fields.number(cost, "travel seconds", 30, 18000) for item, cost in entries.items()}
    if name in edges:
        raise ValueError("The rink cannot be its own adjacent rink")
    return {"id": name, "edges": edges, "capacity": fields.number(data["capacity"], "capacity", 1, 200),
            "service_from": start, "service_until": end, "surface": fields.number(data["surface"], "surface", 0, 100),
            "buffer": fields.number(data["buffer"], "buffer", 0, 1200)}


def measurement(data):
    fields.fields(data, ("event", "kind", "rink", "start_at", "end_at", "people"))
    start, end = fields.interval(data)
    kind = data["kind"]
    if kind not in ("booking", "maintenance", "closure"):
        raise ValueError("Observation must be booking, maintenance or closure")
    people = fields.number(data["people"], "people", 0, 400)
    if (kind == "booking") != (people > 0):
        raise ValueError("People count is used only for bookings")
    return {"event": fields.token(data["event"], "event"), "kind": kind, "rink": fields.token(data["rink"], "rink"),
            "start_at": start, "end_at": end, "people": people}


def shared_seconds(a, b):
    return max(0, min(a["end_at"], b["end_at"]) - max(a["start_at"], b["start_at"]))


def occupancy(rows, start, end):
    cuts = {start, end}
    for row in rows:
        if shared_seconds(row, {"start_at": start, "end_at": end}):
            cuts.add(max(start, row["start_at"]))
            cuts.add(min(end, row["end_at"]))
    timeline = sorted(cuts)
    for low, high in zip(timeline, timeline[1:]):
        people = sum(row["people"] for row in rows if row["start_at"] <= low < row["end_at"])
        yield low, high, people


def analyze(catalog, rows):
    by_rink, findings = defaultdict(list), []
    for row in rows:
        rink = catalog.get(row["rink"])
        if not rink:
            findings.append(diag.finding("unknown_rink", row["event"], 1, {"rink": row["rink"]}))
            continue
        by_rink[rink["id"]].append(row)
    for rink, activity in sorted(by_rink.items()):
        cap = catalog[rink]["capacity"]
        for i, row in enumerate(activity):
            for previous in activity[:i]:
                shared = shared_seconds(row, previous)
                if shared and (row["kind"] == "booking") != (previous["kind"] == "booking"):
                    key = "+".join(sorted((row["event"], previous["event"])))
                    findings.append(diag.finding("surface_reservation_overlap", key, shared, {"rink": rink}))
        start, end = min(row["start_at"] for row in activity), max(row["end_at"] for row in activity)
        over = [(a, b, used - cap) for a, b, used in occupancy(activity, start, end) if used > cap]
        if over:
            residual = sum((end - start) * extra for start, end, extra in over)
            findings.append(diag.finding("surface_capacity_person_seconds", rink, residual, {"capacity": cap, "windows": over}))
    return findings


def distances(catalog, source, limit):
    found, heap = {}, [(0, source)]
    while heap:
        cost, rink = heappop(heap)
        if cost > limit or rink in found:
            continue
        found[rink] = cost
        for neighbor, seconds in catalog[rink]["edges"].items():
            if neighbor in catalog and neighbor not in found:
                heappush(heap, (cost + seconds, neighbor))
    return found


def query(data):
    first = fields.timestamp(data["earliest_start"], "earliest_start")
    deadline = fields.timestamp(data["latest_start"], "latest_start")
    if deadline < first:
        raise ValueError("Latest start must follow the earliest start")
    return {"rink": fields.token(data["rink"], "rink"), "earliest_start": first, "latest_start": deadline,
            "duration": fields.number(data["duration"], "duration", 60, 7200), "max_travel": fields.number(data["max_travel"], "max_travel", 0, 12000),
            "group_size": fields.number(data["group_size"], "group_size", 1, 200),
            "limit": fields.number(data.get("limit", 4), "limit", 1, 8)}


def compatible_destination(rink, activity, first, last, demand):
    window = {"start_at": first, "end_at": last}
    if not rink["service_from"] <= first < last <= rink["service_until"]:
        return False
    if any(row["kind"] != "booking" and shared_seconds(row, window) for row in activity):
        return False
    return all(count + demand <= rink["capacity"] for _, _, count in occupancy(activity, first, last))


def rank(catalog, rows, request, at):
    source = catalog.get(request["rink"])
    if source is None:
        return []
    travel = distances(catalog, source["id"], request["max_travel"])
    by_rink = {key: [row for row in rows if row["rink"] == key] for key in travel}
    own = by_rink[source["id"]]
    from_at = max(at, request["earliest_start"], source["service_from"])
    length = request["duration"] + source["buffer"]
    candidates = sorted({from_at, *(row["end_at"] for row in own if row["end_at"] >= from_at),
                         *(row["end_at"] - offset for key, offset in travel.items() if key != source["id"]
                           for row in by_rink[key] if row["end_at"] - offset >= from_at),
                         *(catalog[key]["service_from"] - offset for key, offset in travel.items() if key != source["id"]
                           and catalog[key]["service_from"] - offset >= from_at)})
    options = []
    for start in candidates:
        finish = start + length
        if start > request["latest_start"] or finish > source["service_until"]:
            continue
        window = {"start_at": start, "end_at": finish}
        if any(shared_seconds(row, window) for row in own):
            continue
        for neighbor, offset in travel.items():
            if neighbor == source["id"]:
                continue
            if not compatible_destination(catalog[neighbor], by_rink[neighbor], start + offset, finish + offset, request["group_size"]):
                continue
            objective = (start + offset, -catalog[neighbor]["surface"], offset, neighbor, start)
            options.append((objective, {"id": f"{neighbor}:{start}", "rink": source["id"], "alternative": neighbor,
                                        "resurface_at": start, "reopen_at": finish, "travel_seconds": offset,
                                        "move_group": request["group_size"], "release_until": start}))
    return [choice for _, choice in sorted(options)[:request["limit"]]]
