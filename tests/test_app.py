"""Route, sandbox, and pricing integration checks."""

from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from app import app
from pricing.bsm import calculate_bsm, calculate_garman_kohlhagen


class AppTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        previous = dict(app.config)
        self.addCleanup(lambda: app.config.update(previous))
        app.config.update(TESTING=True, SESSION_STORAGE_ROOT=directory.name)
        self.client = app.test_client()
        self.leg = {"K": 100, "r": .04, "q": .01, "volatility": .2,
                    "volatility_method": "manual", "option_type": "call",
                    "position": "long", "contracts": 1, "multiplier": 100,
                    "actual_price": 5}

    def test_pages_and_assets_render(self):
        for path in ("/", "/pnl", "/greeks", "/methodology", "/static/style.css"):
            with self.subTest(path=path):
                with self.client.get(path) as response:
                    self.assertEqual(response.status_code, 200)

    def test_sandbox_invalid_inputs_return_json_errors(self):
        invalid = [None, [], {}, {"legs": [None]}, {"legs": {}},
                   {"legs": [self.leg], "spot_price": -1},
                   {"legs": [self.leg], "spot_price": "nan"},
                   {"legs": [{**self.leg, "K": 0}]},
                   {"legs": [{**self.leg, "K": 0, "volatility_method": "implied"}]},
                   {"legs": [{**self.leg, "contracts": -1, "multiplier": -100}]},
                   {"legs": [{**self.leg, "volatility_method": "implied", "actual_price": 200}]}]
        for route in ("/api/pnl", "/api/greeks"):
            for payload in invalid:
                with self.subTest(route=route, payload=payload):
                    response = self.client.post(route, json=payload)
                    self.assertEqual(response.status_code, 400)
                    self.assertIn("error", response.json)

    def test_sandbox_asset_models_match_prices_and_greeks(self):
        for asset in ("equity", "futures", "fx"):
            with self.subTest(asset=asset):
                leg = {**self.leg, "asset_class": asset, "foreign_risk_free_rate": .02}
                response = self.client.post("/api/greeks", json={
                    "spot_price": 100, "tte_days": 30, "legs": [leg]})
                self.assertEqual(response.status_code, 200)
                if asset == "fx":
                    expected = calculate_garman_kohlhagen(100, 100, 30 / 365, .04, .02, .2, "call")
                else:
                    expected = calculate_bsm(100, 100, 30 / 365, .04,
                                             .04 if asset == "futures" else .01, .2, "call")
                self.assertAlmostEqual(response.json["legs"][0]["theor"], expected["price"])
                self.assertAlmostEqual(response.json["aggregates"]["delta"], 100 * expected["delta"])
                self.assertEqual(response.json["aggregates"]["cost"], 500)
                for values in response.json["chart"].values():
                    self.assertTrue(np.all(np.isfinite(values)))

    def test_pnl_spread_has_expected_limits_and_breakeven(self):
        legs = [self.leg, {**self.leg, "K": 110, "position": "short", "actual_price": 2}]
        response = self.client.post("/api/pnl", json={"spot_price": 100, "legs": legs})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["details"]["max_profit"], 700)
        self.assertEqual(response.json["details"]["max_loss"], -300)
        self.assertEqual(response.json["chart"]["breakevens"], [103])

    def test_historical_strategy_calculates_monte_carlo_and_exports(self):
        rng = np.random.default_rng(7)
        prices = 100 * np.exp(np.cumsum(rng.normal(0, .01, 80)))
        history = pd.DataFrame({"Date": pd.date_range("2026-08-01", periods=80),
                                "Last Price": prices}).to_csv(index=False)
        form = {"action": "add_leg", "historical_data": history,
                "asset_class": "equity", "option_type": "call", "position": "long",
                "current_date": "2026-12-07", "expiration_date": "2027-01-07",
                "K": "100", "r": "4", "q": "0", "volatility_method": "manual",
                "volatility": "20", "actual_price": "5", "contracts": "1", "multiplier": "100"}
        self.client.post("/", data=form)
        response = self.client.post("/", data={"action": "done"})
        self.assertNotIn(b"Processing Error", response.data)
        with self.client.session_transaction() as session:
            self.assertTrue(np.isfinite(session["totals"]["mc_price"]))
            self.assertGreater(session["totals"]["garch_volatility"], 0)
        response = self.client.post("/", data={"action": "generate"})
        self.assertNotIn(b"Processing Error", response.data)
        self.assertEqual(self.client.get("/download-report").status_code, 200)
