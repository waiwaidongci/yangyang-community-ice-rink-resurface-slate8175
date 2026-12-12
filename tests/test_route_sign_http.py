"""HTTP concurrency and 100 ms read target for one immutable lead ticket."""
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import json
import time
import unittest

from service.application import Application
from service.domain.workflow import ACTIONS, READONLY_ACTIONS, configure
from service.http_api import ApiServer

CANONICAL = {
    "case_id": "http-shanwan",
    "graph": {
        "A": {"B": 120, "D": 180, "C": 30, "E": 60},
        "B": {"D": 60, "C": 60},
        "C": {"D": 60},
        "E": {"B": 30},
        "D": {},
    },
    "trip_count": 4,
    "interval_seconds": 30,
    "opens_after_first_departure": 180,
    "time_limit_seconds": 240,
    "current_signs": {"A": "B", "B": "D", "C": "D", "E": "B"},
    "target_signs": {"A": "E", "B": "C", "C": "D", "E": "B"},
}


class RouteTicketHttpConcurrencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.app = Application(Path(cls.directory.name) / "route-http.sqlite3",
                              configure, ACTIONS, (), READONLY_ACTIONS)
        cls.app.dispatch("configure-route-sign-case", CANONICAL)
        plan = cls.app.dispatch("plan-route-sign-changes", {"case_id": "http-shanwan"})[0]
        cls.order_id = plan["order_id"]
        cls.app.dispatch("sign-route-ticket", {
            "case_id": "http-shanwan", "ticket_id": "HTTP-SHARED", "trip_number": 4})
        cls.api = ApiServer(("127.0.0.1", 0), cls.app)
        cls.addClassCleanup(cls.api.server_close)
        worker = Thread(target=cls.api.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        worker.start()
        cls.addClassCleanup(worker.join, 2)
        cls.addClassCleanup(cls.api.shutdown)

    def read_once(self, latencies, errors):
        conn = HTTPConnection(*self.api.server_address, timeout=5)
        start = time.perf_counter()
        try:
            conn.request("POST", "/v1/actions/read-route-ticket",
                         json.dumps({"ticket_id": "HTTP-SHARED"}),
                         {"Content-Type": "application/json"})
            response = conn.getresponse()
            body = json.loads(response.read())
            latencies.append((time.perf_counter() - start) * 1000)
            if response.status != 200:
                errors.append((response.status, body))
                return
            ticket = body["result"]
            if ticket["route"]["vertices"] != ["A", "B", "D"] or ticket["travel_seconds"] != 180:
                errors.append(("snapshot", ticket["route"], ticket["travel_seconds"]))
        except Exception as exc:  # pragma: no cover - reported by assertion
            errors.append(repr(exc))
        finally:
            conn.close()

    def test_two_leaders_sixty_reads_are_coherent_and_fast(self):
        latencies, errors = [], []

        def leader():
            for _ in range(30):
                self.read_once(latencies, errors)

        threads = [Thread(target=leader) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(errors, [])
        self.assertEqual(len(latencies), 60)
        fast = sum(latency < 100 for latency in latencies)
        self.assertGreaterEqual(fast, 57, sorted(latencies, reverse=True)[:5])

    def test_action_discovery_includes_route_actions(self):
        conn = HTTPConnection(*self.api.server_address, timeout=5)
        self.addCleanup(conn.close)
        conn.request("GET", "/v1/actions")
        response = conn.getresponse()
        actions = json.loads(response.read())["actions"]
        self.assertIn("query-route-trips", actions)
        self.assertIn("sign-route-ticket", actions)
        self.assertIn("plan-route-sign-changes", actions)
        self.assertIn("confirm-route-sign-turn", actions)
        self.assertIn("report-route-passage", actions)


if __name__ == "__main__":
    unittest.main()
