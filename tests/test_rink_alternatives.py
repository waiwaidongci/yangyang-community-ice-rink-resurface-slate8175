"""Verify reservation reconciliation, transfer graph and ice availability windows."""
from service.domain import rink_alternatives
from tests.test_domain_workflow import Workbench


class RinkTests(Workbench):
    def setUp(self):
        super().setUp()
        self.catalog = {row["id"]: rink_alternatives.asset(row) for row in self.inventory["rows"][:-1]}
        self.rows = [rink_alternatives.measurement(row) for row in self.initial["measurements"]]
        self.query = rink_alternatives.query({key: self.steps[3]["data"][key] for key in rink_alternatives.REQUIRED})

    def test_handoff_boundary_is_half_open_and_buffer_is_included(self):
        self.assertEqual(rink_alternatives.analyze(self.catalog, self.rows), [])
        result = rink_alternatives.rank(self.catalog, self.rows, self.query, self.at)[0]
        self.assertEqual(result["alternative"], "birch")
        self.assertEqual(result["resurface_at"], self.at + 1800)
        self.assertEqual(result["reopen_at"] - result["resurface_at"], 660)

    def test_dijkstra_supports_directed_shorter_via_path(self):
        self.catalog["birch"]["edges"] = {"pine": 180}
        self.assertEqual(rink_alternatives.distances(self.catalog, "cedar", 400)["pine"], 300)
        self.assertNotIn("cedar", rink_alternatives.distances(self.catalog, "pine", 400))

    def test_resurface_deadline_filters_earliest_actual_gap(self):
        inquiry = self.query | {"latest_start": self.at + 1799}
        self.assertFalse(rink_alternatives.rank(self.catalog, self.rows, inquiry, self.at))

    def test_alternative_must_have_capacity_in_every_segment(self):
        current = self.rows[0] | {"rink": "birch", "start_at": self.at + 2050, "end_at": self.at + 2750, "people": 14}
        busy = rink_alternatives.rank(self.catalog, [*self.rows, current], self.query, self.at)
        self.assertGreater(busy[0]["resurface_at"], self.at + 1800)
        self.assertEqual(busy[0]["resurface_at"], current["end_at"] - 120)

    def test_overlap_with_maintenance_reports_seconds(self):
        busy = self.rows[2] | {"start_at": self.rows[0]["end_at"] - 14}
        faults = rink_alternatives.analyze(self.catalog, [self.rows[0], busy])
        self.assertEqual([(issue["rule"], issue["residual"]) for issue in faults], [("surface_reservation_overlap", 14)])

    def test_overcapacity_reports_person_seconds(self):
        occupied = self.rows[0] | {"people": 26, "end_at": self.rows[0]["start_at"] + 15}
        issue = rink_alternatives.analyze(self.catalog, [occupied])[0]
        self.assertEqual((issue["rule"], issue["residual"]), ("surface_capacity_person_seconds", 30))
