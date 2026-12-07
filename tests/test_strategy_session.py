"""Regression coverage for strategy state surviving separate form submissions."""

from pathlib import Path
from tempfile import TemporaryDirectory
import random
import string
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import patch
import time

from flask.sessions import SecureCookieSessionInterface

from app import app
from app import _build_priced_leg_from_form


class StrategySessionTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        previous = dict(app.config)
        self.addCleanup(lambda: app.config.update(previous))
        app.config.update(TESTING=True, SESSION_STORAGE_ROOT=self.directory.name)
        self.client = app.test_client()
        self.form = {
            "action": "add_leg", "manual_spot": "100", "historical_data": "",
            "ticker": "TEST", "sector": "Technology", "strategy_name": "Spread",
            "asset_class": "equity", "option_type": "call", "position": "long",
            "contracts": "1", "multiplier": "100", "current_date": "2026-12-07",
            "expiration_date": "2027-06-07", "K": "100", "r": "4",
            "q": "0", "actual_price": "5", "volatility_method": "manual",
            "volatility": "20",
        }

    def state(self, client=None):
        with (client or self.client).session_transaction() as stored:
            return dict(stored)

    def test_add_calculate_edit_delete_and_reload_keep_other_legs(self):
        self.client.post("/", data=self.form)
        self.client.post("/", data={**self.form, "K": "110", "position": "short"})
        self.assertEqual([leg["K"] for leg in self.state()["legs"]], [100, 110])
        response = self.client.post("/", data={"action": "done"})
        self.assertNotIn(b"Processing Error", response.data)
        self.assertIsNotNone(self.state()["totals"])
        response = self.client.post("/", data={"action": "generate"})
        self.assertNotIn(b"Processing Error", response.data)
        self.assertTrue(self.state()["report_ready"])
        self.assertEqual(self.client.get("/download-report").status_code, 200)
        self.client.get("/")
        self.assertEqual(len(self.client.get("/api/session-strategy").json["legs"]), 2)
        self.client.post("/", data={"action": "edit_leg", "leg_index": "0"})
        self.client.post("/", data={**self.form, "action": "update_leg",
                                    "edit_index": "0", "K": "95"})
        self.assertEqual([leg["K"] for leg in self.state()["legs"]], [95, 110])
        self.client.post("/", data={"action": "delete_leg", "leg_index": "0"})
        self.assertEqual([leg["K"] for leg in self.state()["legs"]], [110])

    def test_large_inputs_and_results_keep_cookie_below_browser_limit(self):
        rng = random.Random(42)
        metadata = "".join(rng.choices(string.ascii_letters + string.digits, k=8000))
        for strike in (100, 110):
            response = self.client.post("/", data={**self.form, "K": str(strike),
                                                   "strategy_name": metadata})
            self.assertLess(len(response.headers["Set-Cookie"]), 4093)
        response = self.client.post("/", data={"action": "done"})
        self.assertNotIn(b"Processing Error", response.data)
        self.assertEqual(len(self.state()["legs"]), 2)
        self.assertEqual(self.state()["strategy_name"], metadata)
        cookie = self.client.get_cookie(app.config["SESSION_COOKIE_NAME"])
        payload = app.session_interface.get_signing_serializer(app).loads(cookie.value)
        self.assertEqual(set(payload), {"sid"})
        self.assertTrue((Path(self.directory.name) / payload["sid"] / "session.json").exists())

    def test_validation_error_preserves_legs_and_submitted_values(self):
        self.client.post("/", data=self.form)
        response = self.client.post("/", data={**self.form, "K": "-1"})
        self.assertIn(b"Strike price must be greater than 0", response.data)
        self.assertEqual(len(self.state()["legs"]), 1)
        self.assertEqual(self.state()["last_form_values"]["K"], "-1")
        self.client.post("/", data={"action": "done", "manual_spot": "invalid"})
        self.assertEqual(len(self.state()["legs"]), 1)

    def test_sessions_are_isolated_and_reloaded_from_disk(self):
        self.client.post("/", data=self.form)
        other = app.test_client()
        self.assertEqual(other.get("/api/session-strategy").json["legs"], [])
        returning = app.test_client()
        cookie = self.client.get_cookie(app.config["SESSION_COOKIE_NAME"])
        returning.set_cookie(cookie.key, cookie.value)
        self.assertEqual(len(returning.get("/api/session-strategy").json["legs"]), 1)
        returning.post("/", data={"action": "clear"})
        self.assertEqual(self.client.get("/api/session-strategy").json["legs"], [])

    def test_existing_cookie_session_migrates_without_losing_inputs(self):
        self.client.post("/", data=self.form)
        legacy = self.state()
        # A legacy browser has all state in its cookie, with no server JSON yet.
        (Path(self.directory.name) / legacy["sid"] / "session.json").unlink()
        serializer = SecureCookieSessionInterface().get_signing_serializer(app)
        self.client.set_cookie(app.config["SESSION_COOKIE_NAME"], serializer.dumps(legacy))
        self.client.get("/")
        self.assertEqual(len(self.state()["legs"]), 1)
        self.assertEqual(self.state()["last_form_values"]["K"], "100")
        cookie = self.client.get_cookie(app.config["SESSION_COOKIE_NAME"])
        self.assertEqual(serializer.loads(cookie.value), {"sid": legacy["sid"]})

    def test_concurrent_submissions_do_not_overwrite_legs(self):
        self.client.post("/", data=self.form)
        cookie = self.client.get_cookie(app.config["SESSION_COOKIE_NAME"])
        ready = Barrier(2)

        def add_leg(strike):
            client = app.test_client()
            client.set_cookie(cookie.key, cookie.value)
            ready.wait(timeout=5)
            return client.post("/", data={**self.form, "K": str(strike)}).status_code

        def slow_build():
            time.sleep(.05)
            return _build_priced_leg_from_form()

        with patch("app._build_priced_leg_from_form", side_effect=slow_build):
            with ThreadPoolExecutor(max_workers=2) as pool:
                self.assertEqual(list(pool.map(add_leg, [110, 120])), [200, 200])
        self.assertEqual(sorted(leg["K"] for leg in self.state()["legs"]), [100, 110, 120])

    def test_https_and_proxied_cookies_support_embedded_sessions(self):
        for options in ({"base_url": "https://localhost"},
                        {"headers": {"X-Forwarded-Proto": "https"}}):
            with self.subTest(options=options):
                response = app.test_client().post("/", data=self.form, **options)
                cookie = response.headers["Set-Cookie"]
                self.assertIn("SameSite=None", cookie)
                self.assertIn("Secure", cookie)
                self.assertIn("HttpOnly", cookie)
                self.assertIn("Partitioned", cookie)

    def test_reset_clears_history_inputs_and_old_report(self):
        history = "Date\tLast Price\n2026-12-04\t99\n2026-12-07\t100"
        self.client.post("/", data={**self.form, "historical_data": history})
        self.client.post("/", data={"action": "clear"})
        self.assertEqual(self.state()["legs"], [])
        self.assertEqual(self.state()["last_form_values"]["K"], "")
        sid = self.state()["sid"]
        self.assertEqual((Path(self.directory.name) / sid / "historical_data.txt").read_text(), "")
        self.assertEqual(self.client.get("/download-report").status_code, 404)
        response = self.client.post("/", data=self.form)
        self.assertNotIn(b"Processing Error", response.data)

    def test_generation_recalculates_changed_market_and_invalidates_old_download(self):
        self.client.post("/", data=self.form)
        self.client.post("/", data={"action": "done"})
        old_price = self.state()["totals"]["price"]
        response = self.client.post("/", data={"action": "generate", "manual_spot": "120"})
        self.assertNotIn(b"Processing Error", response.data)
        self.assertEqual(self.state()["legs"][0]["S"], 120)
        self.assertGreater(self.state()["totals"]["price"], old_price)
        self.assertEqual(self.client.get("/download-report").status_code, 200)
        self.client.post("/", data={**self.form, "K": "110"})
        self.assertEqual(self.client.get("/download-report").status_code, 404)

    def test_failed_historical_calculation_does_not_mutate_saved_legs(self):
        self.client.post("/", data=self.form)
        original = self.state()["legs"]
        response = self.client.post("/", data={"action": "done", "historical_data":
            "Date\tLast Price\n2026-12-04\t119\n2026-12-07\t120"})
        self.assertIn(b"Processing Error", response.data)
        self.assertEqual(self.state()["legs"], original)
        self.assertIsNone(self.state()["totals"])

    def test_invalid_numeric_inputs_do_not_create_legs(self):
        for fields in ({"manual_spot": "nan"}, {"K": "nan"}, {"r": "inf"},
                       {"actual_price": "nan"}, {"contracts": "-1", "multiplier": "-100"}):
            with self.subTest(fields=fields):
                response = self.client.post("/", data={**self.form, **fields})
                self.assertIn(b"Processing Error", response.data)
                self.assertEqual(self.state().get("legs", []), [])


if __name__ == "__main__":
    unittest.main()
