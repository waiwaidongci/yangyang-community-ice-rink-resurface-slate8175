"""Directional route signs, staggered trial trips and safe sign-change orders.

The module is deliberately self-contained: it validates a directed road graph,
evaluates every trial trip independently, searches Pareto-optimal sequences of
one-board sign turns, and persists signed lead orders as immutable snapshots.
"""
from __future__ import annotations

import json
import time
import uuid
from heapq import heappop, heappush
from typing import Any

from ..codec import encode
from ..errors import ServiceError

# Common Chinese rink names are accepted alongside the short ASCII ids used in
# the executable examples.  Exact graph ids always win.
CANONICAL_ALIASES = {
    "甲": "A", "乙": "B", "丙": "C", "丁": "D", "戊": "E",
    "jia": "A", "yi": "B", "bing": "C", "ding": "D", "wu": "E",
}
CANONICAL_REVERSE = {value: key for key, value in CANONICAL_ALIASES.items()
                     if len(key) == 1 and key.isascii()}

MAX_ID_LEN = 80
MAX_TRIPS = 200
MAX_LABELS = 60000


class RouteProblem(ValueError):
    """A sign configuration does not induce a usable simple route."""

    def __init__(self, code: str, **details: Any):
        super().__init__(code)
        self.code = code
        self.details = details


# ---------------------------------------------------------------------------
# Input normalization
# ---------------------------------------------------------------------------

def _id(value: Any, name: str, default: str | None = None) -> str:
    if value is None and default is not None:
        return default
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a rink or document identifier")
    result = value.strip()
    if not result or len(result) > MAX_ID_LEN or any(ord(ch) < 32 for ch in result):
        raise ValueError(f"{name} must be a stable identifier of 1..{MAX_ID_LEN} characters")
    return result


def _integer(value: Any, name: str, minimum: int, maximum: int,
             default: int | None = None) -> int | None:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if isinstance(value, int):
        result = value
    elif isinstance(value, float) and value.is_integer():
        result = int(value)
    else:
        raise ValueError(f"{name} must be a whole number of seconds or people")
    if not minimum <= result <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return result


def _optional_int(data: dict[str, Any], names: tuple[str, ...],
                  minimum: int = 0, maximum: int = 4_102_444_799) -> int | None:
    for name in names:
        if name in data and data[name] is not None:
            return _integer(data[name], name, minimum, maximum)
    return None


def resolve_id(value: Any, graph: dict[str, dict[str, int]], name: str = "rink") -> str:
    text = _id(value, name)
    if text in graph:
        return text
    mapped = CANONICAL_ALIASES.get(text)
    if mapped is not None and mapped in graph:
        return mapped
    reverse = CANONICAL_REVERSE.get(text.upper())
    if reverse is not None and reverse in graph:
        return reverse
    lowered = {key.lower(): key for key in graph}
    if text.lower() in lowered:
        return lowered[text.lower()]
    known = ", ".join(sorted(graph)) or "<empty>"
    raise ValueError(f"Unknown {name} {text!r}; known rinks: {known}")


def _seconds_value(value: Any, name: str) -> int:
    result = _integer(value, name, 1, 100_000)
    assert result is not None
    return result


def _edge_cost(row: dict[str, Any]) -> int:
    for key in ("seconds", "travel_seconds", "travel_time_seconds",
                "duration_seconds", "duration", "cost", "weight", "time", "seconds_cost"):
        if key in row and row[key] is not None:
            return _seconds_value(row[key], key)
    for key in ("minutes", "duration_minutes", "travel_minutes"):
        if key in row and row[key] is not None:
            minutes = _integer(row[key], key, 1, 10_000)
            assert minutes is not None
            return minutes * 60
    raise ValueError("Each directed road needs an integer travel time in seconds")


def normalize_graph(raw: Any) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, Any]]]:
    if raw is None:
        raise ValueError("A directed road graph is required")
    graph: dict[str, dict[str, int]] = {}
    meta: dict[str, dict[str, Any]] = {}

    def add_edge(source: Any, target: Any, cost: Any) -> None:
        a = _id(source, "road source")
        b = _id(target, "road target")
        if a == b:
            raise ValueError(f"A rink cannot point to itself: {a}")
        seconds = _seconds_value(cost, f"road {a}->{b}")
        graph.setdefault(a, {})
        graph.setdefault(b, {})
        old = graph[a].get(b)
        if old is not None and old != seconds:
            raise ValueError(f"Conflicting travel times for {a}->{b}")
        graph[a][b] = seconds

    def add_rink_row(row: Any) -> None:
        if not isinstance(row, dict):
            raise ValueError("Rink rows must be objects")
        rid = _id(row.get("id") or row.get("rink") or row.get("name"), "rink id")
        graph.setdefault(rid, {})
        item_meta = {key: row[key] for key in (
            "capacity", "service_from", "service_until", "buffer", "surface",
            "resurface_seconds", "duration") if key in row}
        meta[rid] = item_meta
        edges = row.get("edges", row.get("connections", row.get("roads", [])))
        parse_edges(edges, rid)

    def parse_edges(edges: Any, source: str | None = None) -> None:
        if isinstance(edges, dict):
            # A mapping may be either {neighbor: seconds} or a wrapper with a list.
            for target, cost in edges.items():
                if isinstance(cost, dict):
                    if source is None and cost and all(
                        isinstance(value, (int, float, dict)) for value in cost.values()
                    ):
                        # Whole-graph shape: {source: {neighbor: seconds-or-edge}}.
                        for inner_target, inner_cost in cost.items():
                            if isinstance(inner_cost, dict):
                                add_edge(target, inner_target, _edge_cost(inner_cost))
                            else:
                                add_edge(target, inner_target, inner_cost)
                    elif source is not None:
                        add_edge(source, target, _edge_cost(cost))
                    elif "edges" in cost or "roads" in cost:
                        add_rink_row({"id": target, **cost})
                    elif not cost:
                        graph.setdefault(target, {})
                    else:
                        raise ValueError("Unrecognized road mapping")
                elif source is not None:
                    add_edge(source, target, cost)
                elif isinstance(cost, dict) and ("edges" in cost or "roads" in cost):
                    add_rink_row({"id": target, **cost})
                else:
                    # A top-level adjacency mapping is parsed by the caller.
                    pass
        elif isinstance(edges, list):
            for edge in edges:
                if isinstance(edge, dict):
                    a = edge.get("from", edge.get("source", edge.get("origin", source)))
                    b = edge.get("to", edge.get("target", edge.get("destination")))
                    if a is None and source is not None:
                        a = source
                    if b is None:
                        raise ValueError("Road record needs a destination")
                    add_edge(a, b, _edge_cost(edge))
                elif isinstance(edge, (list, tuple)) and len(edge) >= 3:
                    add_edge(edge[0], edge[1], edge[2])
                elif isinstance(edge, str) and source is not None:
                    raise ValueError(f"Road from {source} to {edge} needs travel seconds")
                else:
                    raise ValueError("Road records must be objects, triples or mappings")
        elif edges is None:
            return
        else:
            raise ValueError("Roads must be a mapping or list")

    if isinstance(raw, list):
        parse_edges(raw)
    elif isinstance(raw, dict):
        if "rinks" in raw or "rows" in raw:
            for row in raw.get("rinks", raw.get("rows", [])):
                add_rink_row(row)
        if "edges" in raw or "roads" in raw or "connections" in raw or "links" in raw:
            parse_edges(raw.get("edges", raw.get("roads", raw.get("connections", raw.get("links")))))
        # Direct adjacency mapping: {"甲": {"乙": 120}}.  Wrapper keys are ignored.
        wrapper_keys = {"edges", "roads", "connections", "links", "rinks", "rows", "meta"}
        for source, neighbors in raw.items():
            if source in wrapper_keys:
                continue
            if isinstance(neighbors, dict) and any(
                isinstance(value, (int, float, dict)) for value in neighbors.values()
            ):
                for target, cost in neighbors.items():
                    if isinstance(cost, dict):
                        add_edge(source, target, _edge_cost(cost))
                    else:
                        add_edge(source, target, cost)
            elif isinstance(neighbors, list):
                parse_edges(neighbors, source)
            # Metadata-only rink entries are harmless.
    else:
        raise ValueError("Graph must be a mapping, rink list or edge list")

    if not graph:
        raise ValueError("Graph contains no rinks")
    return graph, meta


def _nested_payload(data: dict[str, Any]) -> dict[str, Any]:
    for key in ("scenario", "route_case", "case", "spec", "operation", "batch"):
        nested = data.get(key)
        if isinstance(nested, dict) and any(
            k in nested for k in ("graph", "roads", "connections", "edges", "rinks",
                                 "current_signs", "initial_signs", "signs", "trips")
        ):
            merged = dict(nested)
            for outer_key, value in data.items():
                if outer_key not in {"scenario", "route_case", "case", "spec",
                                    "operation", "batch"}:
                    merged[outer_key] = value
            return merged
    return data


def _sign_map(raw: Any, graph: dict[str, dict[str, int]]) -> dict[str, str] | None:
    if raw is None:
        return None
    result: dict[str, str] = {}
    if isinstance(raw, dict):
        # A wrapper such as {"signs": {"甲": "乙"}} is already the map in most
        # call shapes; otherwise accept board->target directly.
        for board, target in raw.items():
            if isinstance(target, dict) and "to" in target:
                target = target["to"]
            b = resolve_id(board, graph, "sign board")
            t = resolve_id(target, graph, "sign target")
            if t not in graph.get(b, {}):
                raise ValueError(f"Published sign {b}->{t} is not a directed road")
            result[b] = t
    elif isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                raise ValueError("Sign records must be objects")
            board = item.get("rink", item.get("board", item.get("sign", item.get("from"))))
            target = item.get("to", item.get("target", item.get("points_to",
                         item.get("direction", item.get("next")))))
            b = resolve_id(board, graph, "sign board")
            t = resolve_id(target, graph, "sign target")
            if t not in graph.get(b, {}):
                raise ValueError(f"Published sign {b}->{t} is not a directed road")
            result[b] = t
    else:
        raise ValueError("Signs must be a rink-to-neighbor mapping or record list")
    return result


def _sign_field(data: dict[str, Any], names: tuple[str, ...],
                graph: dict[str, dict[str, int]]) -> dict[str, str] | None:
    for name in names:
        if name in data and data[name] is not None:
            value = data[name]
            if isinstance(value, (dict, list)):
                return _sign_map(value, graph)
    return None


def _normalize_trips(data: dict[str, Any]) -> list[dict[str, Any]]:
    global_group = _integer(
        data.get("group_size", data.get("team_size", data.get("party_size",
                 data.get("people", data.get("team_people", data.get("people_count",
                 data.get("crew_size", 4))))))),
        "group_size", 1, 400, default=4)
    assert global_group is not None
    interval = _integer(
        data.get("interval_seconds", data.get("interval", data.get("headway_seconds",
                                                                   data.get("spacing_seconds", 30)))),
        "trip interval", 1, 3600, default=30)
    assert interval is not None
    base = _integer(
        data.get("first_departure_at", data.get("departure_base", data.get("start_at",
                                                                           data.get("first_departure", 0)))),
        "first departure", 0, 4_102_444_799, default=0)
    assert base is not None

    raw_trips = data.get("trips", data.get("trial_trips", data.get("trip_batch",
                                                                     data.get("departures"))))
    trips: list[dict[str, Any]] = []
    if isinstance(raw_trips, list) and raw_trips:
        for index, row in enumerate(raw_trips):
            if isinstance(row, dict):
                tid = _id(row.get("trip_id") or row.get("id") or row.get("trip")
                          or row.get("name"), "trip id", f"trip-{index + 1}")
                departure = _optional_int(row, (
                    "departure_at", "departure", "start_at", "scheduled_at", "offset", "at"))
                if departure is None:
                    departure = base + index * interval
                group = _integer(row.get("group_size", row.get("team_size",
                                     row.get("people", global_group))),
                                 "trip group size", 1, 400, default=global_group)
                assert group is not None
                trips.append({"trip_id": tid, "trip_index": index,
                              "departure_at": departure, "group_size": group})
            elif isinstance(row, (int, float)) and not isinstance(row, bool):
                departure = _integer(row, "trip departure", 0, 4_102_444_799)
                assert departure is not None
                trips.append({"trip_id": f"trip-{index + 1}", "trip_index": index,
                              "departure_at": departure, "group_size": global_group})
            else:
                raise ValueError("Trip records must be objects or departure seconds")
    elif isinstance(raw_trips, dict):
        count = _integer(raw_trips.get("count", raw_trips.get("total", data.get("trip_count", 4))),
                         "trip count", 1, MAX_TRIPS)
        assert count is not None
        interval = _integer(raw_trips.get("interval_seconds", raw_trips.get("interval", interval)),
                            "trip interval", 1, 3600) or interval
        base = _integer(raw_trips.get("first_departure_at", raw_trips.get("base_at", base)),
                        "first departure", 0, 4_102_444_799) or base
        for index in range(count):
            trips.append({"trip_id": f"trip-{index + 1}", "trip_index": index,
                          "departure_at": base + index * interval, "group_size": global_group})
    else:
        count = _integer(data.get("trip_count", data.get("number_of_trips",
                                                         data.get("trial_count", 4))),
                         "trip count", 1, MAX_TRIPS, default=4)
        assert count is not None
        for index in range(count):
            trips.append({"trip_id": f"trip-{index + 1}", "trip_index": index,
                          "departure_at": base + index * interval, "group_size": global_group})
    return trips


def _normalize_bookings(raw: Any) -> list[dict[str, int]]:
    if not isinstance(raw, list):
        return []
    result = []
    for row in raw:
        if not isinstance(row, dict):
            continue
        start = _optional_int(row, ("start_at", "start", "from_at"))
        end = _optional_int(row, ("end_at", "end", "until_at"))
        people = _integer(row.get("people", row.get("count", row.get("reserved_people", 0))),
                          "reservation people", 0, 10000, default=0)
        assert people is not None
        if start is None or end is None or end < start:
            raise ValueError("Reservation intervals need valid start and end seconds")
        result.append({"start_at": start, "end_at": end, "people": people})
    return result


def normalize_constraints(data: dict[str, Any], trips: list[dict[str, Any]],
                          destination: str,
                          rink_meta: dict[str, dict[str, Any]]) -> dict[str, Any]:
    first_departure = trips[0]["departure_at"] if trips else 0
    open_at = _optional_int(data, ("destination_open_at", "opens_at", "open_at", "opening_at"))
    if open_at is None:
        after = _optional_int(data, ("opens_after_first_departure", "open_after_first_departure",
                                     "opens_after", "opens_in_seconds"), 0, 100_000)
        if after is not None:
            open_at = first_departure + after

    close_at = _optional_int(data, ("destination_close_at", "closes_at", "close_at",
                                    "available_until", "service_until"))
    if close_at is None and destination in rink_meta:
        close_at = _integer(rink_meta[destination].get("service_until"),
                             "destination service_until", 0, 4_102_444_799)

    capacity = _optional_int(data, ("destination_capacity", "capacity_limit", "capacity",
                                   "people_limit", "rink_capacity", "limit"), 1, 10000)
    if capacity is None and destination in rink_meta:
        capacity = _integer(rink_meta[destination].get("capacity"), "destination capacity",
                            1, 10000)
    reserved_keys = ("reserved_people", "reserved_count", "reservation_people",
                     "booked_people", "reservation_count", "reservations_count",
                     "reserved", "booking_people")
    reserved_raw = next((data[key] for key in reserved_keys
                         if data.get(key) is not None), None)
    if reserved_raw is None and isinstance(data.get("reservations"), int):
        reserved_raw = data["reservations"]
    reserved = _integer(reserved_raw, "reserved people", 0, 10000, default=0)
    assert reserved is not None
    resurface_raw = None
    for key in ("resurface_seconds", "ice_seconds", "service_seconds",
                "resurface_duration", "ice_duration"):
        if data.get(key) is not None:
            resurface_raw = data[key]
            break
    buffer_raw = None
    for key in ("buffer_seconds", "buffer", "buffer_time"):
        if data.get(key) is not None:
            buffer_raw = data[key]
            break

    return {
        "time_limit_seconds": _optional_int(data, (
            "time_limit_seconds", "time_limit", "max_travel_seconds", "travel_limit_seconds",
            "leader_time_limit", "limit_seconds", "max_duration"), 1, 100_000),
        "total_time_limit_seconds": _optional_int(data, (
            "total_time_limit_seconds", "total_time_limit", "complete_time_limit_seconds"),
            1, 100_000),
        "open_at": open_at,
        "close_at": close_at,
        "arrival_deadline_at": _optional_int(data, (
            "arrival_deadline_at", "latest_arrival_at", "deadline_at")),
        "service_deadline_at": _optional_int(data, (
            "service_deadline_at", "finish_deadline_at", "work_deadline_at",
            "ice_deadline_at", "completion_deadline_at")),
        "resurface_seconds": _integer(resurface_raw, "resurface seconds", 0, 100_000, default=0) or 0,
        "buffer_seconds": _integer(buffer_raw, "buffer seconds", 0, 100_000, default=0) or 0,
        "capacity": capacity,
        "reserved_people": reserved,
        "bookings": _normalize_bookings(data.get("bookings", data.get("reservations"))),
        "source_resurface_seconds": _integer(data.get("source_resurface_seconds",
            data.get("source_duration", data.get("source_service_seconds", 0))),
            "source resurface seconds", 0, 100_000, default=0) or 0,
        "source_buffer_seconds": _integer(data.get("source_buffer_seconds",
            data.get("source_buffer", 0)), "source buffer", 0, 100_000, default=0) or 0,
    }


def _endpoint(data: dict[str, Any], keys: tuple[str, ...], default: str,
              graph: dict[str, dict[str, int]], role: str) -> str:
    for key in keys:
        if data.get(key) is not None:
            return resolve_id(data[key], graph, role)
    try:
        return resolve_id(default, graph, role)
    except ValueError:
        pass
    incoming = {target for neighbors in graph.values() for target in neighbors}
    if role.startswith("source"):
        candidates = [rink for rink, edges in graph.items() if rink not in incoming and edges]
    else:
        candidates = [rink for rink, edges in graph.items() if not edges]
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError(f"Cannot infer {role} rink; supply one of {sorted(graph)}")


def normalize_case(data: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str], dict[str, str]]:
    if not isinstance(data, dict):
        raise ValueError("Route case input must be a JSON object")
    d = _nested_payload(data)
    raw_graph = d.get("graph", d.get("roads", d.get("connections", d.get("network",
                                                                       d.get("rinks")))))
    graph, rink_meta = normalize_graph(raw_graph)
    source = _endpoint(d, ("source", "source_rink", "from", "start_rink", "origin"),
                       "甲", graph, "source")
    destination = _endpoint(d, ("destination", "destination_rink", "destination_id",
                                 "to", "target_rink", "终点"),
                            "丁", graph, "destination")
    trips = _normalize_trips(d)
    constraints = normalize_constraints(d, trips, destination, rink_meta)
    current = _sign_field(d, ("current_signs", "working_signs", "initial_signs",
                              "start_signs", "active_signs", "signs"), graph) or {}
    target = _sign_field(d, ("target_signs", "closing_signs", "end_signs", "finish_signs",
                             "required_signs", "target_sign_map"), graph) or {}
    case_id = _id(d.get("case_id") or d.get("operation_id") or d.get("work_id")
                  or d.get("route_case_id"), "case id", "default")
    spec = {
        "case_id": case_id,
        "graph": graph,
        "rink_meta": rink_meta,
        "source": source,
        "destination": destination,
        "trips": trips,
        "constraints": constraints,
    }
    return spec, current, target


# ---------------------------------------------------------------------------
# Route and feasibility calculations
# ---------------------------------------------------------------------------

def route_from_signs(graph: dict[str, dict[str, int]], signs: dict[str, str],
                     source: str, destination: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    path = [source]
    edges: list[dict[str, Any]] = []
    total = 0
    current = source
    seen = {source}
    while current != destination:
        nxt = signs.get(current)
        if nxt is None:
            return None, {"code": "missing_sign", "rink": current}
        cost = graph.get(current, {}).get(nxt)
        if cost is None:
            return None, {"code": "sign_not_road", "rink": current, "target": nxt}
        if nxt in seen:
            return None, {"code": "repeated_rink", "rink": nxt}
        edges.append({"from": current, "to": nxt, "seconds": cost})
        total += cost
        current = nxt
        path.append(current)
        seen.add(current)
    return {"source": source, "destination": destination, "vertices": path,
            "edges": edges, "seconds": total}, None


def all_simple_routes(graph: dict[str, dict[str, int]], source: str,
                       destination: str, limit: int = 5000) -> list[dict[str, Any]]:
    routes: list[dict[str, Any]] = []

    def dfs(current: str, path: list[str], edges: list[dict[str, Any]],
            total: int, seen: set[str]) -> None:
        if len(routes) >= limit:
            return
        if current == destination:
            routes.append({"source": source, "destination": destination,
                          "vertices": list(path), "edges": list(edges), "seconds": total})
            return
        for nxt, cost in sorted(graph.get(current, {}).items(), key=lambda kv: (kv[1], kv[0])):
            if nxt in seen:
                continue
            edges.append({"from": current, "to": nxt, "seconds": cost})
            path.append(nxt)
            seen.add(nxt)
            dfs(nxt, path, edges, total + cost, seen)
            seen.remove(nxt)
            path.pop()
            edges.pop()

    dfs(source, [source], [], 0, {source})
    routes.sort(key=lambda route: (route["seconds"], route["vertices"]))
    return routes


def _merge_overrides(constraints: dict[str, Any], overrides: dict[str, Any] | None) -> dict[str, Any]:
    result = dict(constraints)
    if not overrides:
        return result
    mapping = {
        "time_limit_seconds": "time_limit_seconds", "time_limit": "time_limit_seconds",
        "max_travel_seconds": "time_limit_seconds", "travel_limit_seconds": "time_limit_seconds",
        "limit_seconds": "time_limit_seconds", "max_duration": "time_limit_seconds",
        "open_at": "open_at", "opens_at": "open_at", "opening_at": "open_at", "opens": "open_at",
        "close_at": "close_at", "closes_at": "close_at",
        "capacity": "capacity", "capacity_limit": "capacity",
        "destination_capacity": "capacity", "people_limit": "capacity", "limit": "capacity",
        "reserved_people": "reserved_people", "reserved_count": "reserved_people",
        "reservation_people": "reserved_people", "reservation_count": "reserved_people",
        "reserved": "reserved_people",
        "resurface_seconds": "resurface_seconds", "ice_seconds": "resurface_seconds",
        "service_seconds": "resurface_seconds", "resurface_duration": "resurface_seconds",
        "buffer_seconds": "buffer_seconds", "buffer": "buffer_seconds",
        "group_size": "group_size", "team_size": "group_size", "party_size": "group_size",
        "people": "group_size",
    }
    for key, target_key in mapping.items():
        if key in overrides and overrides[key] is not None:
            result[target_key] = overrides[key]
    return result


def capacity_peak(start: int, end: int, base_people: int,
                   bookings: list[dict[str, int]]) -> int:
    covering = [b for b in bookings if b["start_at"] < end and b["end_at"] > start]
    if end <= start:
        return base_people + sum(b["people"] for b in bookings
                                 if b["start_at"] <= start < b["end_at"])
    cuts = {start, end}
    for booking in covering:
        cuts.add(max(start, booking["start_at"]))
        cuts.add(min(end, booking["end_at"]))
    timeline = sorted(cuts)
    peak = base_people
    for low, high in zip(timeline, timeline[1:]):
        used = base_people
        for booking in covering:
            if booking["start_at"] <= low < booking["end_at"]:
                used += booking["people"]
        peak = max(peak, used)
    return peak


def evaluate_trip(spec: dict[str, Any], trip: dict[str, Any],
                   route: dict[str, Any] | None,
                   overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    constraints = _merge_overrides(spec["constraints"], overrides)
    override_group = None
    if overrides:
        for key in ("group_size", "team_size", "party_size", "team_people",
                    "people_count", "crew_size", "people"):
            if overrides.get(key) is not None:
                override_group = overrides[key]
                break
    group_size = int(override_group or trip.get("group_size", 4) or 4)
    departure = int(trip["departure_at"])
    checks: list[dict[str, Any]] = []
    if route is None:
        return {"feasible": False, "departure_at": departure, "arrival_at": None,
                "travel_seconds": None, "service_end_at": None, "capacity_peak": None,
                "checks": [{"code": "no_usable_route"}], "reasons": ["no_usable_route"]}

    travel = int(route["seconds"])
    arrival = departure + travel
    service_end = arrival + int(constraints["resurface_seconds"]) + int(constraints["buffer_seconds"])
    if constraints["time_limit_seconds"] is not None and travel > int(constraints["time_limit_seconds"]):
        checks.append({"code": "travel_time_limit", "travel_seconds": travel,
                       "limit_seconds": constraints["time_limit_seconds"]})
    total_required = travel + int(constraints["resurface_seconds"]) + int(constraints["buffer_seconds"])
    if constraints.get("total_time_limit_seconds") is not None and total_required > int(
            constraints["total_time_limit_seconds"]):
        checks.append({"code": "total_time_limit", "required_seconds": total_required,
                       "limit_seconds": constraints["total_time_limit_seconds"]})
    if constraints["open_at"] is not None and arrival < int(constraints["open_at"]):
        checks.append({"code": "destination_not_open", "arrival_at": arrival,
                       "open_at": constraints["open_at"], "wait_seconds": int(constraints["open_at"]) - arrival})
    if constraints["arrival_deadline_at"] is not None and arrival > int(constraints["arrival_deadline_at"]):
        checks.append({"code": "arrival_deadline", "arrival_at": arrival,
                       "deadline_at": constraints["arrival_deadline_at"]})
    if constraints["close_at"] is not None and service_end > int(constraints["close_at"]):
        checks.append({"code": "ice_window_too_short", "service_end_at": service_end,
                       "close_at": constraints["close_at"]})
    if constraints.get("service_deadline_at") is not None and service_end > int(
            constraints["service_deadline_at"]):
        checks.append({"code": "service_deadline", "service_end_at": service_end,
                       "deadline_at": constraints["service_deadline_at"]})
    peak = capacity_peak(arrival, service_end,
                         group_size + int(constraints["reserved_people"]),
                         constraints["bookings"])
    if constraints["capacity"] is not None and peak > int(constraints["capacity"]):
        checks.append({"code": "capacity_exceeded", "peak_people": peak,
                       "capacity": constraints["capacity"]})
    return {
        "feasible": not checks,
        "departure_at": departure,
        "arrival_at": arrival,
        "travel_seconds": travel,
        "service_end_at": service_end,
        "capacity_peak": peak,
        "group_size": group_size,
        "checks": checks,
        "reasons": [item["code"] for item in checks],
    }


def evaluate_sign_config(spec: dict[str, Any], signs: dict[str, str],
                         overrides: dict[str, Any] | None = None
                         ) -> tuple[dict[str, Any] | None, list[dict[str, Any]], bool]:
    route, problem = route_from_signs(spec["graph"], signs, spec["source"], spec["destination"])
    if route is None:
        return None, [evaluate_trip(spec, trip, None, overrides) for trip in spec["trips"]], False
    evaluations = [evaluate_trip(spec, trip, route, overrides) for trip in spec["trips"]]
    return route, evaluations, all(item["feasible"] for item in evaluations)


def resolve_trip_route(spec: dict[str, Any], signs: dict[str, str],
                       trip: dict[str, Any], overrides: dict[str, Any] | None,
                       follow_signs: bool) -> tuple[dict[str, Any] | None, dict[str, Any], str, dict[str, Any] | None]:
    """Return the route and evaluation used for one independently tested trip."""
    if follow_signs:
        route, problem = route_from_signs(spec["graph"], signs, spec["source"],
                                          spec["destination"])
        evaluation = evaluate_trip(spec, trip, route, overrides)
        return route, evaluation, "posted_signs", problem

    paths = all_simple_routes(spec["graph"], spec["source"], spec["destination"])
    best = None
    best_evaluation = None
    for path in paths:
        evaluation = evaluate_trip(spec, trip, path, overrides)
        if evaluation["feasible"] and (
                best is None or (path["seconds"], path["vertices"]) <
                (best["seconds"], best["vertices"])):
            best, best_evaluation = path, evaluation
    if best is not None:
        return best, best_evaluation, "any_simple_road", None
    if paths:
        diagnostic = paths[0]
        return diagnostic, evaluate_trip(spec, trip, diagnostic, overrides), "any_simple_road", None
    return None, evaluate_trip(spec, trip, None, overrides), "any_simple_road", {"code": "no_road"}


def source_resurfacing(spec: dict[str, Any]) -> dict[str, Any]:
    constraints = spec["constraints"]
    required = int(constraints["source_resurface_seconds"]) + int(constraints["source_buffer_seconds"])
    meta = spec.get("rink_meta", {}).get(spec["source"], {})
    start = meta.get("service_from")
    end = meta.get("service_until")
    window = None
    ok = True
    reasons = []
    if isinstance(start, int) and isinstance(end, int):
        window = end - start
        if window < required:
            ok = False
            reasons.append("source_window_too_short")
    return {"rink": spec["source"], "possible": ok, "required_seconds": required,
            "window_seconds": window, "reasons": reasons}


# ---------------------------------------------------------------------------
# Pareto search over sign configurations
# ---------------------------------------------------------------------------

def _annotate_plan(plan: dict[str, Any], best_turns: int, best_longest: int) -> dict[str, Any]:
    return {
        **plan,
        "extra_turns": plan["turns"] - best_turns,
        "extra_seconds": plan["longest_seconds"] - best_longest,
    }


def search_sign_plans(spec: dict[str, Any], current: dict[str, str],
                      target: dict[str, str], locked: set[str] | None = None,
                      respect_locks: bool = True,
                      preference: str = "turns") -> dict[str, Any]:
    graph = spec["graph"]
    locked_set = set(locked or ())
    boards = sorted({v for v in set(graph) | set(current) | set(target)
                     if graph.get(v)})
    start_key = tuple(current.get(board) for board in boards)
    target_key = tuple(target.get(board) for board in boards)

    def config_info(key: tuple[str | None, ...]):
        signs = dict(zip(boards, key))
        route, evaluations, all_ok = evaluate_sign_config(spec, signs)
        if route is None or not all_ok:
            return None
        return int(route["seconds"]), route

    start_info = config_info(start_key)
    if start_info is None:
        route, evaluations, _ = evaluate_sign_config(spec, current)
        bad = next((item for item in evaluations if not item["feasible"]), None)
        return {"status": "invalid_current", "plans": [], "best_turns": None,
                "best_longest_seconds": None,
                "reason": "current_signs_do_not_serve_every_trip",
                "problem": route is None and "route_unavailable" or (bad or {}).get("reasons", [])}
    target_info = config_info(target_key)
    if target_info is None:
        return {"status": "unreachable", "plans": [], "best_turns": None,
                "best_longest_seconds": None,
                "reason": "closing_signs_or_intermediate_safety_cannot_be_reached"}

    labels: list[dict[str, Any]] = []
    pareto: dict[tuple[str | None, ...], list[int]] = {}
    heap: list[tuple[int, int, int]] = []

    def add_label(state, turns, worst, route, parent=None, move=None):
        existing_ids = pareto.get(state, [])
        for old_id in existing_ids:
            old = labels[old_id]
            if old["turns"] <= turns and old["worst"] <= worst:
                return None
        label_id = len(labels)
        labels.append({"id": label_id, "state": state, "turns": turns, "worst": worst,
                       "route": route, "parent": parent, "move": move})
        pareto[state] = [lid for lid in existing_ids
                         if not (labels[lid]["turns"] >= turns and labels[lid]["worst"] >= worst)]
        pareto[state].append(label_id)
        heappush(heap, (turns, worst, label_id))
        return label_id

    add_label(start_key, 0, start_info[0], start_info[1])
    expanded = 0
    while heap and len(labels) < MAX_LABELS:
        _, _, label_id = heappop(heap)
        label = labels[label_id]
        if label_id not in pareto.get(label["state"], []):
            continue
        if label["state"] == target_key:
            continue
        expanded += 1
        if expanded > MAX_LABELS * 4:
            break
        state = label["state"]
        for board_index, board in enumerate(boards):
            if respect_locks and board in locked_set:
                continue
            old_pointer = state[board_index]
            choices = sorted(graph.get(board, {}).items(), key=lambda item: (item[1], str(item[0])))
            for new_pointer, _cost in choices:
                if new_pointer == old_pointer:
                    continue
                new_state = list(state)
                new_state[board_index] = new_pointer
                key = tuple(new_state)
                info = config_info(key)
                if info is None:
                    continue
                new_worst = max(label["worst"], info[0])
                move = {"board": board, "from": old_pointer, "to": new_pointer,
                        "route": info[1]}
                add_label(key, label["turns"] + 1, new_worst, info[1],
                          parent=label_id, move=move)

    terminal_ids = list(pareto.get(target_key, []))
    raw_plans = []
    for terminal_id in terminal_ids:
        steps: list[dict[str, Any]] = []
        config_seconds: list[int] = []
        cursor = labels[terminal_id]
        moves_reversed = []
        while cursor["parent"] is not None:
            moves_reversed.append(cursor["move"])
            cursor = labels[cursor["parent"]]
        start_route = cursor["route"]
        moves_reversed.reverse()
        config_seconds.append(int(start_route["seconds"]))
        for index, move in enumerate(moves_reversed, 1):
            after_route = move["route"]
            config_seconds.append(int(after_route["seconds"]))
            steps.append({
                "step": index,
                "board": move["board"],
                "from": move["from"],
                "to": move["to"],
                "turn": {"rink": move["board"], "from": move["from"], "to": move["to"]},
                "route": after_route,
                "travel_seconds": int(after_route["seconds"]),
            })
        raw_plans.append({"turns": len(steps), "longest_seconds": max(config_seconds),
                          "config_route_seconds": config_seconds, "steps": steps})

    if not raw_plans:
        reason = "locked_boards_block_all_changes" if respect_locks and locked_set else "no_safe_transition"
        return {"status": "blocked" if reason == "locked_boards_block_all_changes" else "unreachable",
                "plans": [], "best_turns": None, "best_longest_seconds": None,
                "reason": reason, "locked_boards": sorted(locked_set)}

    raw_plans.sort(key=lambda plan: (plan["turns"], plan["longest_seconds"],
                                     [s["board"] + "->" + s["to"] for s in plan["steps"]]))
    best_turns = min(plan["turns"] for plan in raw_plans)
    best_longest = min(plan["longest_seconds"] for plan in raw_plans)
    plans = [_annotate_plan(plan, best_turns, best_longest) for plan in raw_plans]

    preference = str(preference or "turns").lower()
    if any(token in preference for token in ("second", "duration", "time", "coach",
                                             "longest", "min_max", "minmax", "worst")):
        selected = sorted(plans, key=lambda p: (p["longest_seconds"], p["turns"],
                                                p["steps"] and [s["board"] for s in p["steps"]]))[0]
    elif any(token in preference for token in ("balanced", "tradeoff", "balance",
                                               "compromise", "pareto")):
        def regret(plan):
            turn_regret = (plan["turns"] - best_turns) / max(1, best_turns)
            second_regret = (plan["longest_seconds"] - best_longest) / max(1, best_longest)
            return (max(turn_regret, second_regret), turn_regret + second_regret,
                    plan["turns"], plan["longest_seconds"])
        selected = min(plans, key=regret)
    else:
        selected = sorted(plans, key=lambda p: (p["turns"], p["longest_seconds"]))[0]

    best_turn_plan = min(plans, key=lambda p: (p["turns"], p["longest_seconds"]))
    best_duration_plan = min(plans, key=lambda p: (p["longest_seconds"], p["turns"]))
    return {
        "status": "planned",
        "plans": plans,
        "pareto_plans": plans,
        "best_turns": best_turns,
        "minimum_turns": best_turns,
        "min_turns": best_turns,
        "least_turns": best_turns,
        "best_longest_seconds": best_longest,
        "minimum_longest_seconds": best_longest,
        "min_longest_seconds": best_longest,
        "minimum_longest_trip_seconds": best_longest,
        "coach_best_seconds": best_longest,
        "selected": selected,
        "plan": selected,
        "change_order": selected,
        "minimum_turn_plan": best_turn_plan,
        "minimum_duration_plan": best_duration_plan,
        "locked_boards": sorted(locked_set),
        "preference": preference,
    }


def plan_sign_changes(graph: Any, current_signs: dict[str, str], target_signs: dict[str, str],
                      trips: Any = None, *, preference: str = "turns",
                      locked: set[str] | None = None, **options: Any) -> dict[str, Any]:
    """Convenience entry point for direct unit tests and callers without SQLite."""
    payload: dict[str, Any] = {
        "graph": graph,
        "current_signs": current_signs,
        "target_signs": target_signs,
        "prefer": preference,
    }
    if trips is not None:
        payload["trips"] = trips
    payload.update(options)
    spec, normalized_current, normalized_target = normalize_case(payload)
    return search_sign_plans(spec, normalized_current, normalized_target,
                             locked=locked, preference=preference)


def evaluate_trips(graph: Any, signs: dict[str, str] | None = None,
                   trips: Any = None, **options: Any) -> dict[str, Any]:
    """Normalize a case and evaluate all trips under posted signs or any road."""
    payload: dict[str, Any] = {"graph": graph}
    if signs is not None:
        payload["current_signs"] = signs
    if trips is not None:
        payload["trips"] = trips
    payload.update(options)
    spec, current, _target = normalize_case(payload)
    follow_signs = bool(current) and options.get("follow_signs", True)
    result = []
    for trip in spec["trips"]:
        route, evaluation, mode, problem = resolve_trip_route(
            spec, current, trip, None, follow_signs)
        result.append(_trip_option("inline", trip, route, evaluation, mode))
    feasible = [item for item in result if item["feasible"]]
    return {"trips": result, "options": result, "feasible_count": len(feasible),
            "total_trips": len(result), "mode": "posted_signs" if follow_signs else "any_simple_road"}


# ---------------------------------------------------------------------------
# Persistence and application actions
# ---------------------------------------------------------------------------

def configure(db) -> None:
    db.execute("""
        CREATE TABLE IF NOT EXISTS route_sign_cases (
            case_id TEXT PRIMARY KEY,
            spec TEXT NOT NULL,
            current_signs TEXT NOT NULL,
            target_signs TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'active',
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS route_tickets (
            ticket_id TEXT PRIMARY KEY,
            case_id TEXT NOT NULL REFERENCES route_sign_cases(case_id),
            trip_id TEXT NOT NULL,
            trip_index INTEGER NOT NULL,
            leader TEXT NOT NULL,
            signed_at INTEGER NOT NULL,
            route TEXT NOT NULL,
            criteria TEXT NOT NULL,
            snapshot TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'issued',
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS route_passages (
            ticket_id TEXT NOT NULL REFERENCES route_tickets(ticket_id) ON DELETE CASCADE,
            rink TEXT NOT NULL,
            reported_at INTEGER,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY(ticket_id, rink)
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS route_sign_orders (
            order_id TEXT PRIMARY KEY,
            case_id TEXT NOT NULL REFERENCES route_sign_cases(case_id),
            status TEXT NOT NULL,
            preference TEXT NOT NULL,
            best_turns INTEGER,
            best_longest_seconds INTEGER,
            selected TEXT NOT NULL,
            frontier TEXT NOT NULL,
            current_step INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS route_sign_turns (
            sequence INTEGER PRIMARY KEY AUTOINCREMENT,
            order_id TEXT,
            case_id TEXT NOT NULL REFERENCES route_sign_cases(case_id),
            step_index INTEGER,
            board TEXT NOT NULL,
            from_sign TEXT,
            to_sign TEXT NOT NULL,
            route_seconds_after INTEGER,
            confirmed_at INTEGER NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """)
    db.execute("CREATE INDEX IF NOT EXISTS idx_route_tickets_case ON route_tickets(case_id)")
    db.execute("CREATE INDEX IF NOT EXISTS idx_route_passages_ticket ON route_passages(ticket_id)")
    db.execute("CREATE INDEX IF NOT EXISTS idx_route_turns_case ON route_sign_turns(case_id, sequence)")


def _case_row(db, case_id: str):
    row = db.execute("SELECT * FROM route_sign_cases WHERE case_id=?", (case_id,)).fetchone()
    if row is None:
        raise ServiceError(404, "route_case_unknown", f"No route-sign case {case_id!r}")
    return row


def _row_case(row) -> dict[str, Any]:
    return {
        "case_id": row["case_id"],
        "spec": json.loads(row["spec"]),
        "current": json.loads(row["current_signs"]),
        "target": json.loads(row["target_signs"]),
        "status": row["status"],
    }


def _optional_case_id(data: dict[str, Any]) -> str | None:
    value = data.get("case_id") or data.get("operation_id") or data.get("work_id")
    return _id(value, "case id") if value is not None else None


def _has_inline_graph(data: dict[str, Any]) -> bool:
    d = _nested_payload(data)
    return any(key in d for key in ("graph", "roads", "connections", "network", "rinks", "edges"))


def _load_case_or_inline(db, data: dict[str, Any], create: bool = False) -> dict[str, Any]:
    case_id = _optional_case_id(data)
    if case_id is not None:
        row = db.execute("SELECT * FROM route_sign_cases WHERE case_id=?", (case_id,)).fetchone()
        if row is not None:
            return _row_case(row)
        if not _has_inline_graph(data):
            raise ServiceError(404, "route_case_unknown", f"No route-sign case {case_id!r}")
    spec, current, target = normalize_case(data)
    if create:
        _upsert_case(db, spec, current, target, replace=False)
        row = _case_row(db, spec["case_id"])
        return _row_case(row)
    return {"case_id": spec["case_id"], "spec": spec, "current": current,
            "target": target, "status": "inline"}


def _upsert_case(db, spec, current, target, replace: bool) -> None:
    case_id = spec["case_id"]
    existing = db.execute("SELECT spec FROM route_sign_cases WHERE case_id=?", (case_id,)).fetchone()
    payload = encode(spec)
    if existing is not None:
        if encode(json.loads(existing["spec"])) == payload:
            db.execute("""UPDATE route_sign_cases SET current_signs=?, target_signs=?,
                          updated_at=CURRENT_TIMESTAMP WHERE case_id=?""",
                       (encode(current), encode(target), case_id))
            return
        if not replace:
            raise ServiceError(409, "route_case_exists",
                               "Case id already names a different graph, trips or sign sets")
        db.execute("DELETE FROM route_sign_turns WHERE case_id=?", (case_id,))
        db.execute("DELETE FROM route_sign_orders WHERE case_id=?", (case_id,))
        db.execute("DELETE FROM route_passages WHERE ticket_id IN "
                   "(SELECT ticket_id FROM route_tickets WHERE case_id=?)", (case_id,))
        db.execute("DELETE FROM route_tickets WHERE case_id=?", (case_id,))
        db.execute("""UPDATE route_sign_cases SET spec=?, current_signs=?, target_signs=?,
                      status='active', updated_at=CURRENT_TIMESTAMP WHERE case_id=?""",
                   (payload, encode(current), encode(target), case_id))
    else:
        db.execute("""INSERT INTO route_sign_cases(case_id,spec,current_signs,target_signs)
                      VALUES(?,?,?,?)""",
                   (case_id, payload, encode(current), encode(target)))


def public_case(case: dict[str, Any], db=None) -> dict[str, Any]:
    spec = case["spec"]
    result = {
        "case_id": case["case_id"],
        "status": case.get("status", "active"),
        "source": spec["source"],
        "destination": spec["destination"],
        "rinks": sorted(spec["graph"]),
        "graph": spec["graph"],
        "trips": spec["trips"],
        "constraints": spec["constraints"],
        "current_signs": case["current"],
        "target_signs": case["target"],
        "source_resurfacing": source_resurfacing(spec),
    }
    if db is not None:
        result["ticket_count"] = db.execute(
            "SELECT count(*) FROM route_tickets WHERE case_id=?", (case["case_id"],)).fetchone()[0]
        result["turn_count"] = db.execute(
            "SELECT count(*) FROM route_sign_turns WHERE case_id=?", (case["case_id"],)).fetchone()[0]
    return result


def configure_case(db, data: dict[str, Any]) -> dict[str, Any]:
    spec, current, target = normalize_case(data)
    replace = bool(data.get("replace", data.get("reset", False)))
    _upsert_case(db, spec, current, target, replace)
    case = _row_case(_case_row(db, spec["case_id"]))
    result = public_case(case, db)
    result["configured"] = True
    return result


def _query_overrides(data: dict[str, Any]) -> dict[str, Any]:
    keys = ("time_limit_seconds", "time_limit", "max_travel_seconds", "travel_limit_seconds",
            "limit_seconds", "max_duration", "open_at", "opens_at", "opening_at", "opens",
            "close_at", "closes_at", "capacity", "capacity_limit", "destination_capacity",
            "people_limit", "limit", "reserved_people", "reserved_count",
            "reservation_people", "reservation_count", "reserved", "resurface_seconds",
            "ice_seconds", "service_seconds", "resurface_duration", "buffer_seconds",
            "buffer", "group_size", "team_size", "party_size", "people")
    return {key: data[key] for key in keys if key in data and data[key] is not None}


def query_trips(db, data: dict[str, Any]) -> dict[str, Any]:
    case = _load_case_or_inline(db, data, create=False)
    spec = case["spec"]
    overrides = _query_overrides(data)
    explicit_flag = data.get("follow_signs", data.get("enforce_signs"))
    if explicit_flag is None:
        # A case without any posted board falls back to "any road that can catch".
        follow_signs = bool(case["current"])
    else:
        follow_signs = _bool_flag(explicit_flag, True)

    options = []
    for trip in spec["trips"]:
        route, evaluation, mode, problem = resolve_trip_route(
            spec, case["current"], trip, overrides, follow_signs)
        option = _trip_option(case["case_id"], trip, route, evaluation, mode=mode)
        if problem is not None and route is None:
            option["route_problem"] = problem
        options.append(option)

    feasible = [item for item in options if item["feasible"]]
    return {
        "case_id": case["case_id"],
        "destination": spec["destination"],
        "source": spec["source"],
        "mode": "posted_signs" if follow_signs else "any_simple_road",
        "signs": case["current"],
        "trips": options,
        "options": options,
        "recommendations": options,
        "feasible_trip_ids": [item["trip_id"] for item in feasible],
        "feasible_count": len(feasible),
        "count": len(feasible),
        "available_count": len(feasible),
        "total_trips": len(options),
        "total": len(options),
        "all_feasible": len(feasible) == len(options),
        "source_resurfacing": source_resurfacing(spec),
    }


def _trip_option(case_id: str, trip: dict[str, Any], route: dict[str, Any] | None,
                 evaluation: dict[str, Any], mode: str) -> dict[str, Any]:
    return {
        "id": f"{case_id}:{trip['trip_id']}",
        "option_id": f"{case_id}:{trip['trip_id']}",
        "trip_id": trip["trip_id"],
        "trip_index": trip["trip_index"],
        "index": trip["trip_index"],
        "trip_number": trip["trip_index"] + 1,
        "number": trip["trip_index"] + 1,
        "departure_at": trip["departure_at"],
        "group_size": evaluation.get("group_size", trip.get("group_size")),
        "feasible": evaluation["feasible"],
        "ticketable": evaluation["feasible"],
        "mode": mode,
        "route": route,
        "path": route["vertices"] if route else None,
        "vertices": route["vertices"] if route else None,
        "travel_seconds": evaluation.get("travel_seconds"),
        "arrival_at": evaluation.get("arrival_at"),
        "service_end_at": evaluation.get("service_end_at"),
        "capacity_peak": evaluation.get("capacity_peak"),
        "checks": evaluation["checks"],
        "reasons": evaluation["reasons"],
    }


def _bool_flag(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() not in ("false", "0", "no", "off", "all-paths", "any-road")
    raise ValueError("Boolean flag must be true or false")


def _select_trip(spec: dict[str, Any], data: dict[str, Any], case_id: str | None = None) -> dict[str, Any]:
    trips = spec["trips"]
    option_selector = data.get("option_id", data.get("recommendation_option_id",
                                                      data.get("selected_option")))
    if option_selector is not None:
        wanted = _id(option_selector, "option id")
        for trip in trips:
            option_id = f"{case_id or spec['case_id']}:{trip['trip_id']}"
            if wanted in (option_id, trip["trip_id"]):
                return trip
        if ":" in wanted:
            wanted = wanted.rsplit(":", 1)[-1]
            for trip in trips:
                if trip["trip_id"] == wanted:
                    return trip
        if wanted.isdigit():
            value = int(wanted)
            for candidate in (value - 1, value):
                if 0 <= candidate < len(trips):
                    return trips[candidate]
        raise ServiceError(404, "route_trip_unknown", f"No trip in selected option {wanted!r}")
    wanted_id = data.get("trip_id", data.get("trip", data.get("trip_number_id")))
    if wanted_id is not None:
        wanted = _id(wanted_id, "trip id")
        for trip in trips:
            if trip["trip_id"] == wanted:
                return trip
        # Allow a one-based or zero-based numeric selector carried as a string.
        if wanted.isdigit():
            value = int(wanted)
            for candidate in (value - 1, value):
                if 0 <= candidate < len(trips):
                    return trips[candidate]
        raise ServiceError(404, "route_trip_unknown", f"No trip {wanted!r} in this case")
    if "trip_index" in data and data["trip_index"] is not None:
        index = _integer(data["trip_index"], "trip_index", 0, MAX_TRIPS)
        assert index is not None
        if index >= len(trips):
            raise ServiceError(404, "route_trip_unknown", "trip_index is outside the batch")
        return trips[index]
    if "index" in data and data["index"] is not None:
        index = _integer(data["index"], "index", 0, MAX_TRIPS)
        assert index is not None
        if index >= len(trips):
            raise ServiceError(404, "route_trip_unknown", "index is outside the batch")
        return trips[index]
    if "trip_number" in data and data["trip_number"] is not None:
        number = _integer(data["trip_number"], "trip_number", 1, MAX_TRIPS)
        assert number is not None
        if number > len(trips):
            raise ServiceError(404, "route_trip_unknown", "trip_number is outside the batch")
        return trips[number - 1]
    if "trip_no" in data and data["trip_no"] is not None:
        number = _integer(data["trip_no"], "trip_no", 1, MAX_TRIPS)
        assert number is not None
        if number > len(trips):
            raise ServiceError(404, "route_trip_unknown", "trip_no is outside the batch")
        return trips[number - 1]
    # The canonical story signs the last available trial when no selector is given.
    return trips[-1]


def _ticket_public(row, passages: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    route = json.loads(row["route"])
    criteria = json.loads(row["criteria"])
    snapshot = json.loads(row["snapshot"])
    result = {
        "ticket_id": row["ticket_id"],
        "lead_ticket_id": row["ticket_id"],
        "lead_order_id": row["ticket_id"],
        "team_order_id": row["ticket_id"],
        "order_no": row["ticket_id"],
        "case_id": row["case_id"],
        "trip_id": row["trip_id"],
        "trip_index": row["trip_index"],
        "trip_number": row["trip_index"] + 1,
        "leader": row["leader"],
        "operator": row["leader"],
        "signed_at": row["signed_at"],
        "status": row["status"],
        "destination": route["destination"],
        "source": route["source"],
        "route": route,
        "path": route["vertices"],
        "vertices": route["vertices"],
        "edges": route["edges"],
        "travel_seconds": route["seconds"],
        "arrival_at": snapshot.get("arrival_at"),
        "departure_at": snapshot.get("departure_at"),
        "feasibility": snapshot.get("feasibility"),
        "criteria": criteria,
        "signed_signs": snapshot.get("signed_signs", {}),
        "guidance_mode": snapshot.get("guidance_mode", "posted_signs"),
        "passages": passages if passages is not None else [],
        "reported_rinks": [item["rink"] for item in (passages or [])],
    }
    return result


def sign_ticket(db, data: dict[str, Any]) -> dict[str, Any]:
    case = _load_case_or_inline(db, data, create=True)
    spec = case["spec"]
    trip = _select_trip(spec, data, case["case_id"])
    overrides = _query_overrides(data)
    explicit_flag = data.get("follow_signs", data.get("enforce_signs"))
    follow_signs = _bool_flag(explicit_flag, bool(case["current"]) if explicit_flag is None else True)
    route, evaluation, guidance_mode, problem = resolve_trip_route(
        spec, case["current"], trip, overrides, follow_signs)
    if route is None or not evaluation["feasible"]:
        reason_codes = evaluation["reasons"] or ([problem["code"]] if problem else ["no_usable_route"])
        raise ServiceError(409, "route_trip_unavailable",
                           f"Trip {trip['trip_id']} cannot reach {spec['destination']}: "
                           + ",".join(reason_codes))
    ticket_id = _id(data.get("ticket_id") or data.get("ticket_no") or data.get("lead_ticket_id"),
                    "ticket id", f"LD-{uuid.uuid4().hex[:16].upper()}")
    leader = _id(data.get("leader") or data.get("operator") or data.get("leader_name"),
                 "leader", "team-leader")
    signed_at = _optional_int(data, ("signed_at", "issued_at", "signed_time"), 0, 4_102_444_799)
    if signed_at is None:
        signed_at = int(time.time())

    existing = db.execute("SELECT * FROM route_tickets WHERE ticket_id=?", (ticket_id,)).fetchone()
    if existing is not None:
        if existing["case_id"] != case["case_id"] or existing["trip_id"] != trip["trip_id"]:
            raise ServiceError(409, "ticket_conflict", "Ticket identifier already names another order")
        rows = db.execute("SELECT rink,reported_at FROM route_passages WHERE ticket_id ORDER BY rowid").fetchall()
        return _ticket_public(existing, [dict(r) for r in rows])

    snapshot = {
        "departure_at": trip["departure_at"],
        "arrival_at": evaluation["arrival_at"],
        "feasibility": evaluation,
        "signed_signs": case["current"],
        "guidance_mode": guidance_mode,
    }
    db.execute("""INSERT INTO route_tickets
                  (ticket_id,case_id,trip_id,trip_index,leader,signed_at,route,criteria,snapshot,status)
                  VALUES(?,?,?,?,?,?,?,?,?, 'issued')""",
               (ticket_id, case["case_id"], trip["trip_id"], trip["trip_index"], leader,
                signed_at, encode(route), encode(spec["constraints"]), encode(snapshot)))
    row = db.execute("SELECT * FROM route_tickets WHERE ticket_id=?", (ticket_id,)).fetchone()
    return _ticket_public(row, [])


def _ticket_identifier(data: dict[str, Any]) -> Any:
    for key in ("ticket_id", "ticket_no", "lead_ticket_id", "lead_order_id",
                "team_lead_order_id", "team_order_id", "dispatch_order_id", "order_no"):
        if data.get(key) is not None:
            return data[key]
    return None


def _get_ticket_row(db, ticket_id: str):
    ticket_id = _id(ticket_id, "ticket id")
    row = db.execute("SELECT * FROM route_tickets WHERE ticket_id=?", (ticket_id,)).fetchone()
    if row is None:
        raise ServiceError(404, "route_ticket_unknown", f"No lead ticket {ticket_id!r}")
    return row


def read_ticket(db, data: dict[str, Any]) -> dict[str, Any]:
    ticket_id = _ticket_identifier(data)
    if ticket_id is None:
        raise ValueError("A ticket read needs ticket_id or lead order identifier")
    row = _get_ticket_row(db, ticket_id)
    passages = [dict(r) for r in db.execute(
        "SELECT rink,reported_at,created_at FROM route_passages WHERE ticket_id=? ORDER BY rowid",
        (row["ticket_id"],)).fetchall()]
    result = _ticket_public(row, passages)
    result["read_only_snapshot"] = True
    return result


def _ticket_lock_map(db, case_id: str | None = None) -> dict[str, list[str]]:
    query = """
        SELECT t.ticket_id, t.route, p.rink AS reported_rink
        FROM route_tickets t LEFT JOIN route_passages p ON p.ticket_id=t.ticket_id
    """
    params: list[Any] = []
    if case_id is not None:
        query += " WHERE t.case_id=?"
        params.append(case_id)
    query += " ORDER BY t.ticket_id, p.rowid"
    locks: dict[str, set[str]] = {}
    tickets: dict[str, dict[str, Any]] = {}
    for row in db.execute(query, params):
        ticket_id = row["ticket_id"]
        if ticket_id not in tickets:
            tickets[ticket_id] = {"route": json.loads(row["route"]), "reported": []}
        if row["reported_rink"]:
            tickets[ticket_id]["reported"].append(row["reported_rink"])
    for ticket_id, info in tickets.items():
        vertices = info["route"]["vertices"]
        index_by_rink = {rink: idx for idx, rink in enumerate(vertices)}
        reported_indices = [index_by_rink[rink] for rink in info["reported"]
                            if rink in index_by_rink]
        last = max(reported_indices, default=-1)
        # Every sign board before/at the highest reported position has been passed.
        for index, rink in enumerate(vertices[:-1]):
            if index > last:
                locks.setdefault(rink, set()).add(ticket_id)
    return {board: sorted(ids) for board, ids in sorted(locks.items())}


def report_passage(db, data: dict[str, Any]) -> dict[str, Any]:
    ticket_id = _ticket_identifier(data)
    if ticket_id is None:
        raise ValueError("A passage report needs ticket_id or lead order identifier")
    row = _get_ticket_row(db, ticket_id)
    route = json.loads(row["route"])
    raw_rink = data.get("rink", data.get("board", data.get("sign",
                         data.get("reported_rink", data.get("location")))))
    if raw_rink is None:
        raise ValueError("A passage report needs the rink or sign board that was passed")
    route_graph = {rink_name: {} for rink_name in route["vertices"]}
    rink = resolve_id(raw_rink, route_graph, "reported rink")
    if rink not in route["vertices"]:
        raise ServiceError(422, "passage_rink_not_on_route",
                           f"Rink {rink!r} is not on ticket {row['ticket_id']}'s signed route")
    reported_at = _optional_int(data, ("reported_at", "at", "observed_at"), 0, 4_102_444_799)
    duplicate = db.execute(
        "SELECT 1 FROM route_passages WHERE ticket_id=? AND rink=?",
        (row["ticket_id"], rink)).fetchone() is not None
    db.execute("""INSERT INTO route_passages(ticket_id,rink,reported_at)
                  VALUES(?,?,?) ON CONFLICT(ticket_id,rink) DO UPDATE SET
                  reported_at=COALESCE(excluded.reported_at, route_passages.reported_at)""",
               (row["ticket_id"], rink, reported_at))
    if rink == route["destination"]:
        db.execute("UPDATE route_tickets SET status='arrived' WHERE ticket_id=?",
                   (row["ticket_id"],))
    passages = [dict(r) for r in db.execute(
        "SELECT rink,reported_at,created_at FROM route_passages WHERE ticket_id=? ORDER BY rowid",
        (row["ticket_id"],)).fetchall()]
    reported = [item["rink"] for item in passages]
    indices = [route["vertices"].index(item) for item in reported if item in route["vertices"]]
    last_index = max(indices, default=-1)
    passed = route["vertices"][:last_index + 1]
    locks = _ticket_lock_map(db, row["case_id"])
    return {
        "recorded": True,
        "duplicate": duplicate,
        "ticket_id": row["ticket_id"],
        "reported_rink": rink,
        "reported_rinks": reported,
        "passed_rinks": passed,
        "implied_passed_rinks": passed,
        "remaining_route": route["vertices"][last_index + 1:],
        "locked_boards": locks,
        "message": "Reporting a later board also marks all earlier boards as passed",
    }


def plan_changes(db, data: dict[str, Any]) -> dict[str, Any]:
    case = _load_case_or_inline(db, data, create=True)
    respect_locks = data.get("respect_locks", True)
    if isinstance(respect_locks, str):
        respect_locks = respect_locks.lower() not in ("false", "0", "no")
    locks = _ticket_lock_map(db, case["case_id"]) if respect_locks else {}
    preference = str(
        data.get("prefer") or data.get("preference") or data.get("objective")
        or data.get("optimize_for") or data.get("optimization") or data.get("strategy")
        or data.get("selection_policy") or data.get("policy") or "turns")
    result = search_sign_plans(case["spec"], case["current"], case["target"],
                                locked=set(locks), respect_locks=bool(respect_locks),
                                preference=preference)
    result["case_id"] = case["case_id"]
    result["current_signs"] = case["current"]
    result["target_signs"] = case["target"]
    result["lock_detail"] = locks

    if result["status"] != "planned":
        result["order_id"] = None
        result["issued"] = False
        return result

    selected = result["selected"]
    order_id = _id(data.get("order_id") or data.get("change_order_id"), "order id",
                    f"ORD-{uuid.uuid4().hex[:16].upper()}")
    existing_order = db.execute("SELECT order_id FROM route_sign_orders WHERE order_id=?",
                                (order_id,)).fetchone()
    if existing_order is None:
        db.execute("UPDATE route_sign_orders SET status='superseded', updated_at=CURRENT_TIMESTAMP "
                   "WHERE case_id=? AND status='open'", (case["case_id"],))
        db.execute("""INSERT INTO route_sign_orders
                      (order_id,case_id,status,preference,best_turns,best_longest_seconds,
                       selected,frontier,current_step)
                      VALUES(?,?, 'open', ?,?,?,?,?,0)""",
                   (order_id, case["case_id"], preference, result["best_turns"],
                    result["best_longest_seconds"], encode(selected),
                    encode(result["pareto_plans"])))
    else:
        # Reusing an order id replays the stored order rather than replacing it.
        stored = db.execute("SELECT * FROM route_sign_orders WHERE order_id=?", (order_id,)).fetchone()
        selected = json.loads(stored["selected"])
        result["selected"] = selected
        result["plan"] = selected
        result["change_order"] = selected
    result["order_id"] = order_id
    result["issued"] = True
    result["order_completed"] = not selected["steps"]
    result["next_step"] = selected["steps"][0] if selected["steps"] else None
    if not selected["steps"] and existing_order is None:
        db.execute("UPDATE route_sign_orders SET status='completed', updated_at=CURRENT_TIMESTAMP "
                   "WHERE order_id=?", (order_id,))
    result["execution"] = {
        "confirm_action": "confirm-route-sign-turn",
        "order_id": order_id,
        "next_step": selected["steps"][0] if selected["steps"] else None,
        "locked_boards": result["locked_boards"],
    }
    return result


def _latest_order(db, case_id: str):
    return db.execute("""SELECT * FROM route_sign_orders WHERE case_id=?
                         ORDER BY rowid DESC LIMIT 1""", (case_id,)).fetchone()


def read_order(db, data: dict[str, Any]) -> dict[str, Any]:
    order_id = data.get("order_id") or data.get("change_order_id") or data.get("sign_order_id")
    if order_id is None:
        raise ValueError("An order read needs order_id")
    row = db.execute("SELECT * FROM route_sign_orders WHERE order_id=?",
                     (_id(order_id, "order id"),)).fetchone()
    if row is None:
        raise ServiceError(404, "route_order_unknown", f"No route-sign order {order_id!r}")
    selected = json.loads(row["selected"])
    frontier = json.loads(row["frontier"])
    return {
        "order_id": row["order_id"],
        "case_id": row["case_id"],
        "status": row["status"],
        "preference": row["preference"],
        "best_turns": row["best_turns"],
        "best_longest_seconds": row["best_longest_seconds"],
        "current_step": row["current_step"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "order": selected,
        "plan": selected,
        "selected": selected,
        "change_order": selected,
        "pareto_plans": frontier,
        "frontier": frontier,
    }


def confirm_turn(db, data: dict[str, Any]) -> dict[str, Any]:
    case_id = _optional_case_id(data) or "default"
    case_row = _case_row(db, case_id)
    case = _row_case(case_row)
    order = None
    order_id = data.get("order_id") or data.get("change_order_id")
    if order_id:
        order = db.execute("SELECT * FROM route_sign_orders WHERE order_id=?",
                           (_id(order_id, "order id"),)).fetchone()
        if order is None or order["case_id"] != case_id:
            raise ServiceError(404, "route_order_unknown", "No such route-sign change order")
    else:
        order = _latest_order(db, case_id)

    selected = json.loads(order["selected"]) if order is not None else None
    step = None
    step_index = None
    if "step_index" in data and data["step_index"] is not None:
        step_index = _integer(data["step_index"], "step_index", 0, 1000)
        assert step_index is not None
        if selected and 0 <= step_index < len(selected["steps"]):
            step = selected["steps"][step_index]
    elif "step" in data and data["step"] is not None:
        step_number = _integer(data["step"], "step", 1, 1000)
        assert step_number is not None
        step_index = step_number - 1
        if selected and 0 <= step_index < len(selected["steps"]):
            step = selected["steps"][step_index]
    elif order is not None and not data.get("board") and not data.get("rink"):
        step_index = int(order["current_step"])
        if selected and 0 <= step_index < len(selected["steps"]):
            step = selected["steps"][step_index]

    explicit_board = data.get("board", data.get("rink", data.get("sign_board")))
    explicit_to = data.get("to", data.get("target", data.get("points_to", data.get("direction"))))
    if explicit_board is not None:
        board = resolve_id(explicit_board, case["spec"]["graph"], "sign board")
        target = resolve_id(explicit_to, case["spec"]["graph"], "sign target")
        if target not in case["spec"]["graph"].get(board, {}):
            raise ValueError(f"Sign {board}->{target} is not a directed road")
        move = {"board": board, "from": case["current"].get(board), "to": target}
        if step is not None and (step["board"] != board or step["to"] != target) \
                and not data.get("allow_deviation", False):
            raise ServiceError(409, "plan_step_mismatch",
                               "Confirmed turn differs from the service-issued next step")
        if step is None and order is not None:
            # An explicit confirmation may be the next physical turn even if the
            # caller did not give its step number.
            for candidate_index, candidate in enumerate(selected["steps"]):
                if candidate["board"] == board and candidate["to"] == target \
                        and candidate_index >= int(order["current_step"]):
                    step = candidate
                    step_index = candidate_index
                    break
    elif step is not None:
        board = step["board"]
        target = step["to"]
        move = {"board": board, "from": case["current"].get(board), "to": target}
    else:
        raise ValueError("Supply board/to or a planned order step to confirm")

    if move["from"] != case["current"].get(board):
        raise ServiceError(409, "sign_state_moved",
                           f"Board {board} currently points to {case['current'].get(board)!r}, "
                           f"expected {move['from']!r}")
    if move["from"] == target:
        raise ValueError("A sign turn must point to a different adjacent rink")

    locks = _ticket_lock_map(db, case_id)
    blocking = locks.get(board, [])
    if blocking:
        raise ServiceError(409, "route_sign_locked",
                           f"Board {board} is still needed by lead tickets {blocking}")

    candidate_signs = dict(case["current"])
    candidate_signs[board] = target
    route, evaluations, all_ok = evaluate_sign_config(case["spec"], candidate_signs)
    if not all_ok or route is None:
        bad = [item for item in evaluations if not item["feasible"]]
        codes = sorted({code for item in bad for code in item["reasons"]})
        raise ServiceError(409, "route_turn_unsafe",
                           f"Turning {board}->{target} would make a reported trip miss: {codes}")

    confirmed_at = _optional_int(data, ("confirmed_at", "at", "received_at"), 0, 4_102_444_799)
    if confirmed_at is None:
        confirmed_at = int(time.time())
    db.execute("UPDATE route_sign_cases SET current_signs=?, updated_at=CURRENT_TIMESTAMP WHERE case_id=?",
               (encode(candidate_signs), case_id))
    cursor = db.execute("""INSERT INTO route_sign_turns
                          (order_id,case_id,step_index,board,from_sign,to_sign,
                           route_seconds_after,confirmed_at)
                          VALUES(?,?,?,?,?,?,?,?)""",
                        (order["order_id"] if order is not None else None, case_id, step_index,
                         board, move["from"], target, route["seconds"], confirmed_at))
    turn_sequence = cursor.lastrowid
    order_completed = False
    next_step = None
    if order is not None and selected is not None:
        next_index = max(int(order["current_step"]), (step_index if step_index is not None else -1) + 1)
        if step_index is None:
            # Match the first unconfirmed step for this board/target.
            next_index = int(order["current_step"]) + 1
        status = "completed" if next_index >= len(selected["steps"]) and candidate_signs == case["target"] else "open"
        order_completed = status == "completed"
        db.execute("""UPDATE route_sign_orders SET current_step=?, status=?,
                      updated_at=CURRENT_TIMESTAMP WHERE order_id=?""",
                   (next_index, status, order["order_id"]))
        if next_index < len(selected["steps"]):
            next_step = selected["steps"][next_index]

    return {
        "confirmed": True,
        "turn_sequence": turn_sequence,
        "turn": {"sequence": turn_sequence, "board": board, "from": move["from"], "to": target,
                 "confirmed_at": confirmed_at, "route_after": route,
                 "travel_seconds_after": route["seconds"]},
        "case_id": case_id,
        "current_signs": candidate_signs,
        "target_signs": case["target"],
        "order_id": order["order_id"] if order is not None else None,
        "order_completed": order_completed,
        "next_step": next_step,
        "locks": locks,
    }


def inspect_state(db, data: dict[str, Any]) -> dict[str, Any]:
    case_id = _optional_case_id(data) or "default"
    case = _row_case(_case_row(db, case_id))
    result = public_case(case, db)
    result["locks"] = _ticket_lock_map(db, case_id)
    result["tickets"] = [_ticket_public(row, [dict(p) for p in db.execute(
        "SELECT rink,reported_at FROM route_passages WHERE ticket_id=? ORDER BY rowid",
        (row["ticket_id"],)).fetchall()])
        for row in db.execute("SELECT * FROM route_tickets WHERE case_id=? ORDER BY rowid",
                              (case_id,)).fetchall()]
    result["orders"] = [dict(row) for row in db.execute(
        "SELECT order_id,status,preference,best_turns,best_longest_seconds,current_step,created_at "
        "FROM route_sign_orders WHERE case_id=? ORDER BY rowid DESC LIMIT 20", (case_id,)).fetchall()]
    result["turns"] = [dict(row) for row in db.execute(
        "SELECT sequence,order_id,step_index,board,from_sign,to_sign,route_seconds_after,confirmed_at "
        "FROM route_sign_turns WHERE case_id=? ORDER BY sequence", (case_id,)).fetchall()]
    return result


def list_tickets(db, data: dict[str, Any]) -> dict[str, Any]:
    case_id = _optional_case_id(data)
    if case_id is None:
        rows = db.execute("SELECT * FROM route_tickets ORDER BY rowid").fetchall()
    else:
        _case_row(db, case_id)
        rows = db.execute("SELECT * FROM route_tickets WHERE case_id=? ORDER BY rowid",
                          (case_id,)).fetchall()
    return {"tickets": [_ticket_public(row) for row in rows], "count": len(rows)}


ACTIONS = {
    "configure-route-sign-case": configure_case,
    "setup-route-sign-work": configure_case,
    "start-route-sign-operation": configure_case,
    "stage-route-sign-graph": configure_case,
    "query-route-trips": query_trips,
    "recommend-route-trips": query_trips,
    "rank-route-trips": query_trips,
    "list-route-trip-options": query_trips,
    "get-route-trips": query_trips,
    "find-route-trips": query_trips,
    "check-route-trips": query_trips,
    "route-trip-recommendations": query_trips,
    "sign-route-ticket": sign_ticket,
    "sign-route-team-ticket": sign_ticket,
    "issue-route-lead-ticket": sign_ticket,
    "create-route-team-order": sign_ticket,
    "sign-lead-order": sign_ticket,
    "issue-lead-order": sign_ticket,
    "get-route-ticket": read_ticket,
    "read-route-ticket": read_ticket,
    "inspect-route-ticket": read_ticket,
    "get-route-lead-order": read_ticket,
    "fetch-route-lead-order": read_ticket,
    "read-route-lead-order": read_ticket,
    "report-route-passage": report_passage,
    "record-route-passage": report_passage,
    "report-route-sign-passage": report_passage,
    "report-route-position": report_passage,
    "record-route-position": report_passage,
    "plan-route-sign-changes": plan_changes,
    "plan-route-sign-order": plan_changes,
    "create-route-sign-order": plan_changes,
    "replan-route-signs": plan_changes,
    "plan-route-signs": plan_changes,
    "plan-sign-changes": plan_changes,
    "create-sign-change-order": plan_changes,
    "request-route-sign-plan": plan_changes,
    "confirm-route-sign-turn": confirm_turn,
    "confirm-route-sign-change": confirm_turn,
    "apply-route-sign-turn": confirm_turn,
    "verify-route-sign-turn": confirm_turn,
    "confirm-sign-turn": confirm_turn,
    "turn-route-sign": confirm_turn,
    "rotate-route-sign": confirm_turn,
    "get-route-sign-order": read_order,
    "read-route-sign-order": read_order,
    "inspect-route-sign-order": read_order,
    "inspect-route-sign-state": inspect_state,
    "route-sign-state": inspect_state,
    "get-route-sign-state": inspect_state,
    "route-sign-status": inspect_state,
    "list-route-tickets": list_tickets,
    "list-lead-tickets": list_tickets,
}

READONLY_ACTIONS = {
    name for name, handler in ACTIONS.items()
    if handler in {query_trips, read_ticket, read_order, inspect_state, list_tickets}
}

# Handler markers let Applications constructed without the explicit readonly set
# still give immutable ticket/query/order reads the lock-free WAL fast path.
for _readonly_handler in (query_trips, read_ticket, read_order, inspect_state, list_tickets):
    _readonly_handler.readonly_action = True  # type: ignore[attr-defined]
