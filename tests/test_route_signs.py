"""Regression tests for the stateful directional route-sign service."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from service.application import Application
from service.domain import route_signs as signs
from service.domain.workflow import ACTIONS, READONLY_ACTIONS, configure
from service.errors import ServiceError


CANONICAL = {
    "case_id": "shanwan-five-rinks",
    "graph": {
        "A": {"B": 120, "D": 180, "C": 30, "E": 60},
        "B": {"D": 60, "C": 60},
        "C": {"D": 60},
        "E": {"B": 30},
        "D": {},
    },
    "trip_count": 4,
    "interval_seconds": 30,
    "first_departure_at": 0,
    "opens_after_first_departure": 180,
    "time_limit_seconds": 240,
    "group_size": 4,
    "current_signs": {"A": "B", "B": "D", "C": "D", "E": "B"},
    "target_signs": {"A": "E", "B": "C", "C": "D", "E": "B"},
}

CANONICAL_CHINESE = {
    **CANONICAL,
    "case_id": "shanwan-chinese",
    "graph": {
        "甲": {"乙": 120, "丁": 180, "丙": 30, "戊": 60},
        "乙": {"丁": 60, "丙": 60},
        "丙": {"丁": 60},
        "戊": {"乙": 30},
        "丁": {},
    },
    "current_signs": {"甲": "乙", "乙": "丁", "丙": "丁", "戊": "乙"},
    "target_signs": {"甲": "戊", "乙": "丙", "丙": "丁", "戊": "乙"},
}


class RouteSignWorkbench(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "route-signs.sqlite3"
        self.app = Application(self.path, configure, ACTIONS, (), READONLY_ACTIONS)
        self.app.dispatch("configure-route-sign-case", CANONICAL)

    def dispatch(self, action, data):
        return self.app.dispatch(action, data)[0]

    def plan(self, **changes):
        return self.dispatch("plan-route-sign-changes",
                             {"case_id": CANONICAL["case_id"], **changes})


class CanonicalTripTests(RouteSignWorkbench):
    def test_posted_initial_route_serves_all_four_staggered_trips(self):
        result = self.dispatch("query-route-trips", {"case_id": CANONICAL["case_id"]})
        self.assertEqual(result["feasible_count"], 4)
        self.assertEqual(result["total_trips"], 4)
        self.assertTrue(result["all_feasible"])
        self.assertEqual([trip["trip_number"] for trip in result["trips"]], [1, 2, 3, 4])
        self.assertEqual([trip["travel_seconds"] for trip in result["trips"]], [180] * 4)
        self.assertEqual([trip["arrival_at"] for trip in result["trips"]], [180, 210, 240, 270])
        self.assertEqual(result["trips"][0]["route"]["vertices"], ["A", "B", "D"])

    def test_repeated_queries_and_proportional_capacity_scaling_keep_four(self):
        for _ in range(30):
            first = self.dispatch("query-route-trips", {"case_id": CANONICAL["case_id"]})
            self.assertEqual(first["feasible_count"], 4)
        scaled = self.dispatch("query-route-trips", {
            "case_id": CANONICAL["case_id"],
            "capacity": 16,
            "reserved_people": 8,
            "group_size": 8,
        })
        self.assertEqual(scaled["feasible_count"], 4)
        self.assertEqual([trip["capacity_peak"] for trip in scaled["trips"]], [16] * 4)

    def test_without_signs_each_trip_can_choose_a_wait_free_simple_road(self):
        result = self.dispatch("query-route-trips", {
            "case_id": CANONICAL["case_id"], "follow_signs": False})
        self.assertEqual(result["feasible_count"], 4)
        by_number = {trip["trip_number"]: trip for trip in result["trips"]}
        # The first trip cannot use the 90-second shortcut because it would
        # reach the closed gate at t=90 and waiting is forbidden.
        self.assertEqual(by_number[1]["route"]["seconds"], 180)
        # The last trip leaves at t=90 and reaches the shortcut gate at t=180.
        self.assertEqual(by_number[4]["route"]["vertices"], ["A", "C", "D"])
        self.assertEqual(by_number[4]["travel_seconds"], 90)

    def test_chinese_rink_identifiers_are_accepted(self):
        self.app.dispatch("configure-route-sign-case", CANONICAL_CHINESE)
        result = self.dispatch("query-route-trips", {"case_id": "shanwan-chinese"})
        self.assertEqual(result["feasible_count"], 4)
        self.assertEqual(result["trips"][0]["route"]["vertices"], ["甲", "乙", "丁"])
        plan = self.dispatch("plan-route-sign-changes", {"case_id": "shanwan-chinese"})
        self.assertEqual([(step["board"], step["to"]) for step in plan["selected"]["steps"]],
                         [("乙", "丙"), ("甲", "戊")])


class PlanOptimizationTests(RouteSignWorkbench):
    def test_canonical_pareto_tradeoff_is_reported_explicitly(self):
        plan = self.plan()
        stored_order = self.dispatch("read-route-sign-order", {"order_id": plan["order_id"]})
        self.assertEqual(stored_order["best_turns"], 2)
        self.assertEqual(stored_order["best_longest_seconds"], 210)
        self.assertEqual(stored_order["plan"]["steps"][0]["board"], "B")
        self.assertEqual(plan["status"], "planned")
        self.assertEqual(plan["best_turns"], 2)
        self.assertEqual(plan["best_longest_seconds"], 210)
        selected = plan["selected"]
        self.assertEqual(selected["turns"], 2)
        self.assertEqual(selected["longest_seconds"], 240)
        self.assertEqual(selected["extra_turns"], 0)
        self.assertEqual(selected["extra_seconds"], 30)
        self.assertEqual([(s["board"], s["from"], s["to"]) for s in selected["steps"]],
                         [("B", "D", "C"), ("A", "B", "E")])
        self.assertEqual(selected["config_route_seconds"], [180, 240, 210])

        duration_best = plan["minimum_duration_plan"]
        self.assertEqual(duration_best["turns"], 3)
        self.assertEqual(duration_best["longest_seconds"], 210)
        self.assertEqual([(s["board"], s["to"]) for s in duration_best["steps"]],
                         [("A", "D"), ("B", "C"), ("A", "E")])
        # Every emitted order is Pareto-optimal for (turns, worst seconds).
        for index, candidate in enumerate(plan["pareto_plans"]):
            for other_index, other in enumerate(plan["pareto_plans"]):
                if index == other_index:
                    continue
                dominates = (
                    other["turns"] <= candidate["turns"]
                    and other["longest_seconds"] <= candidate["longest_seconds"]
                    and (other["turns"] < candidate["turns"]
                         or other["longest_seconds"] < candidate["longest_seconds"])
                )
                self.assertFalse(dominates, f"{other} dominates {candidate}")

    def test_prefer_duration_selects_the_three_turn_minimax_plan(self):
        plan = self.plan(prefer="seconds")
        self.assertEqual(plan["selected"]["turns"], 3)
        self.assertEqual(plan["selected"]["longest_seconds"], 210)
        self.assertEqual(plan["selected"]["extra_turns"], 1)
        self.assertEqual(plan["selected"]["extra_seconds"], 0)

    def test_unreachable_closing_set_stops_the_order(self):
        bad = {
            **CANONICAL,
            "case_id": "bad-target",
            "target_signs": {"A": "C", "B": "D", "C": "D", "E": "B"},
        }
        self.app.dispatch("configure-route-sign-case", bad)
        result = self.dispatch("plan-route-sign-changes", {"case_id": "bad-target"})
        self.assertEqual(result["status"], "unreachable")
        self.assertFalse(result["issued"])
        self.assertIsNone(result["order_id"])

    def test_unsafe_one_board_turn_is_rejected_at_confirmation(self):
        with self.assertRaises(ServiceError) as caught:
            self.dispatch("confirm-route-sign-turn", {
                "case_id": CANONICAL["case_id"], "board": "A", "to": "C",
                "allow_deviation": True})
        self.assertEqual(caught.exception.status, 409)
        self.assertEqual(caught.exception.code, "route_turn_unsafe")
        state = self.dispatch("inspect-route-sign-state", {"case_id": CANONICAL["case_id"]})
        self.assertEqual(state["current_signs"]["A"], "B")


class DynamicTicketAndSignTests(RouteSignWorkbench):
    def test_report_prefix_releases_boards_and_original_ticket_is_immutable(self):
        plan = self.plan()
        first = self.dispatch("sign-route-ticket", {
            "case_id": CANONICAL["case_id"], "ticket_id": "LEAD-1",
            "trip_number": 4, "leader": "leader-a"})
        self.assertEqual(first["route"]["vertices"], ["A", "B", "D"])
        self.assertEqual(first["travel_seconds"], 180)

        with self.assertRaises(ServiceError) as locked:
            self.dispatch("confirm-route-sign-turn", {
                "case_id": CANONICAL["case_id"], "order_id": plan["order_id"], "step": 1})
        self.assertEqual(locked.exception.code, "route_sign_locked")

        reported = self.dispatch("report-route-passage", {
            "ticket_id": "LEAD-1", "rink": "B"})
        self.assertEqual(reported["passed_rinks"], ["A", "B"])
        self.assertEqual(reported["locked_boards"], {})

        # A late/out-of-order A report does not undo the earlier B report.
        late_a = self.dispatch("report-route-passage", {
            "ticket_id": "LEAD-1", "rink": "A"})
        self.assertEqual(late_a["reported_rinks"], ["B", "A"])
        self.assertEqual(late_a["passed_rinks"], ["A", "B"])

        confirmed_one = self.dispatch("confirm-route-sign-turn", {
            "case_id": CANONICAL["case_id"], "order_id": plan["order_id"], "step": 1})
        self.assertTrue(confirmed_one["confirmed"])
        self.assertEqual((confirmed_one["turn"]["board"], confirmed_one["turn"]["to"]), ("B", "C"))
        confirmed_two = self.dispatch("confirm-route-sign-turn", {
            "case_id": CANONICAL["case_id"], "order_id": plan["order_id"], "step": 2})
        self.assertTrue(confirmed_two["order_completed"])
        self.assertEqual(confirmed_two["current_signs"], CANONICAL["target_signs"])

        original = self.dispatch("read-route-ticket", {"ticket_id": "LEAD-1"})
        self.assertEqual(original["route"]["vertices"], ["A", "B", "D"])
        self.assertEqual(original["travel_seconds"], 180)
        self.assertEqual(original["reported_rinks"], ["B", "A"])

        # A later signing uses the physically posted route, not the old recommendation.
        later = self.dispatch("sign-route-ticket", {
            "case_id": CANONICAL["case_id"], "ticket_id": "LEAD-AFTER", "trip_index": 0})
        self.assertEqual(later["route"]["vertices"], ["A", "E", "B", "C", "D"])
        self.assertEqual(later["travel_seconds"], 210)

    def test_last_team_report_releases_shared_board(self):
        plan = self.plan()
        self.dispatch("sign-route-ticket", {
            "case_id": CANONICAL["case_id"], "ticket_id": "LEAD-A", "trip_id": "trip-4"})
        self.dispatch("sign-route-ticket", {
            "case_id": CANONICAL["case_id"], "ticket_id": "LEAD-B", "trip_id": "trip-4"})
        self.dispatch("report-route-passage", {"ticket_id": "LEAD-A", "rink": "B"})
        with self.assertRaises(ServiceError) as caught:
            self.dispatch("confirm-route-sign-turn", {
                "case_id": CANONICAL["case_id"], "order_id": plan["order_id"], "step": 1})
        self.assertEqual(caught.exception.code, "route_sign_locked")
        self.assertIn("LEAD-B", str(caught.exception))

        self.dispatch("report-route-passage", {"ticket_id": "LEAD-B", "rink": "B"})
        confirmed = self.dispatch("confirm-route-sign-turn", {
            "case_id": CANONICAL["case_id"], "order_id": plan["order_id"], "step": 1})
        self.assertEqual(confirmed["turn"]["board"], "B")

    def test_two_leaders_can_concurrently_read_same_original_order(self):
        self.dispatch("sign-route-ticket", {
            "case_id": CANONICAL["case_id"], "ticket_id": "SHARED-LEAD", "trip_number": 1})

        def read(_):
            ticket = self.dispatch("read-route-ticket", {"ticket_id": "SHARED-LEAD"})
            self.assertEqual(ticket["route"]["vertices"], ["A", "B", "D"])
            self.assertEqual(ticket["travel_seconds"], 180)
            return ticket["ticket_id"]

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(read, range(60)))
        self.assertEqual(results, ["SHARED-LEAD"] * 60)

    def test_pure_planning_entry_point_works_without_database(self):
        spec, current, target = signs.normalize_case(CANONICAL)
        result = signs.search_sign_plans(spec, current, target)
        self.assertEqual(result["best_turns"], 2)
        self.assertEqual(result["selected"]["steps"][0]["board"], "B")


if __name__ == "__main__":
    unittest.main()
