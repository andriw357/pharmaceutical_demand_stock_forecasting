"""Tests del pipeline. Ejecutar desde la raíz del proyecto:

    python -m unittest discover -s tests -t .

No dependen de results/: el benchmark se ejecuta en reducido sobre un directorio temporal.
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import ALL_ATC_CODES, ALL_MODELS, ATC_METADATA, MODEL_CONFIG, SPLIT_CONFIG, forecast_file, forecasts_dir
from src.dataset_preprocessor import PharmaDataPreprocessor, make_features, sliding_windows
from src.inventory_stock_twin import (
    draw_lead_times,
    lead_time_errors,
    reorder_recommendation,
    run_inventory_experiment,
    safety_stock,
    simulate_policy,
)
from src.train_evaluate_models import (
    BiLSTMDemandForecaster,
    baseline_forecasts,
    blending_weights,
    compute_metrics,
    run_benchmark,
)


def synthetic_raw(n_days: int = 120, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {"datum": pd.date_range("2020-01-01", periods=n_days, freq="D")}
    for code in ALL_ATC_CODES:
        data[code] = rng.poisson(5, n_days).astype(float)
    return pd.DataFrame(data)


class TestPreprocessing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pre = PharmaDataPreprocessor()

    def test_daily_csv_is_continuous_and_parsed_as_month_day(self):
        df = self.pre.load_daily()
        self.assertEqual(len(df), 2106)
        self.assertEqual(df["datum"].iloc[0], pd.Timestamp("2014-01-02"))
        self.assertEqual(df["datum"].iloc[1], pd.Timestamp("2014-01-03"))
        self.assertTrue((df["datum"].diff().dropna() == pd.Timedelta(days=1)).all())

    def test_features_of_day_t_do_not_depend_on_y_t(self):
        raw = synthetic_raw()
        base = make_features(raw, "N02BE")
        k = 60
        changed = raw.copy()
        changed.loc[k, "N02BE"] += 1000.0
        alt = make_features(changed, "N02BE")
        row = int(np.where(base["datum"] == raw["datum"][k])[0][0])
        feats = [c for c in base.columns if c not in ("datum", "target")]
        pd.testing.assert_series_equal(base.loc[row, feats], alt.loc[row, feats])
        self.assertEqual(alt.loc[row + 1, "lag_1"], raw.loc[k, "N02BE"] + 1000.0)

    def test_cross_atc_features_are_lagged(self):
        raw = synthetic_raw()
        base = make_features(raw, "N02BE")
        changed = raw.copy()
        changed.loc[60, "M01AE"] += 1000.0
        alt = make_features(changed, "N02BE")
        row = int(np.where(base["datum"] == raw["datum"][60])[0][0])
        self.assertEqual(base.loc[row, "cross_lag1_M01AE"], alt.loc[row, "cross_lag1_M01AE"])

    def test_no_nans_except_next_day_target(self):
        feats = make_features(synthetic_raw(), "N02BE")
        self.assertEqual(feats.iloc[:-1].isna().sum().sum(), 0)
        self.assertTrue(np.isnan(feats["target"].iloc[-1]))
        self.assertEqual(feats["datum"].iloc[-1], pd.Timestamp("2020-01-01") + pd.Timedelta(days=120))

    def test_temporal_split_sizes_and_order(self):
        split = self.pre.temporal_split("N02BE")
        self.assertEqual(split.test_end - split.val_end, 416)
        self.assertEqual(split.val_end - split.train_end, SPLIT_CONFIG["validation_days"])
        self.assertLess(split.dates("train").max(), split.dates("val").min())
        self.assertLess(split.dates("val").max(), split.dates("test").min())
        self.assertEqual(len(split.X("next")), 1)

    def test_horizon_target_does_not_cross_partition(self):
        split = self.pre.temporal_split("N02BE")
        y_val = split.y("val", horizon=3)
        self.assertEqual(len(y_val), SPLIT_CONFIG["validation_days"] - 2)
        daily = split.frame["target"].to_numpy()
        r = split.rows("val")
        self.assertAlmostEqual(y_val[-1], daily[r.stop - 3 : r.stop].sum())

    def test_sliding_windows_end_on_target_row(self):
        matrix = np.arange(30, dtype=float).reshape(15, 2)
        win = sliding_windows(matrix, np.array([4, 10]), seq_len=5)
        self.assertEqual(win.shape, (2, 5, 2))
        np.testing.assert_array_equal(win[1, -1], matrix[10])
        with self.assertRaises(ValueError):
            sliding_windows(matrix, np.array([2]), seq_len=5)


class TestModels(unittest.TestCase):
    def test_metrics_on_known_values(self):
        m = compute_metrics(np.array([100.0, 200.0]), np.array([110.0, 190.0]), naive_mae_train=20.0)
        self.assertAlmostEqual(m["MAE"], 10.0)
        self.assertAlmostEqual(m["WAPE"], 6.67, places=2)
        self.assertAlmostEqual(m["MASE"], 0.5)

    def test_baselines_use_only_past_values(self):
        split = PharmaDataPreprocessor().temporal_split("M01AE")
        y = split.frame["target"].to_numpy()
        r = split.rows("test")
        base = baseline_forecasts(split, "test", "train_val", horizon=2)
        np.testing.assert_allclose(base["Naive"], 2 * y[r.start - 1 : r.stop - 1])
        np.testing.assert_allclose(base["NaiveEstacional7"], y[r.start - 7 : r.stop - 7] + y[r.start - 6 : r.stop - 6])
        np.testing.assert_allclose(base["MediaMovil7"][0], 2 * y[r.start - 7 : r.start].mean())

    def test_blending_picks_best_component(self):
        y = np.linspace(1, 10, 50)
        w = blending_weights({"a": y + 3, "b": y.copy(), "c": y - 3}, y, step=0.1)
        self.assertAlmostEqual(sum(w.values()), 1.0)
        self.assertGreater(w["b"], 0.9 - 1e-9)

    def test_bilstm_output_shape(self):
        out = BiLSTMDemandForecaster(input_dim=44, hidden_dim=16)(torch.randn(8, 14, 44))
        self.assertEqual(tuple(out.shape), (8, 1))


class TestInventory(unittest.TestCase):
    def test_lead_time_errors(self):
        e = lead_time_errors(np.array([1.0, 2.0, 3.0, 4.0]), np.array([3.0, 3.0, 3.0]), 2)
        np.testing.assert_allclose(e, [0.0, 2.0, 4.0])
        with self.assertRaises(ValueError):
            lead_time_errors(np.ones(5), np.ones(5), 0)

    def test_simulation_invariants(self):
        rng = np.random.default_rng(1)
        demand = rng.poisson(10, 200).astype(float)
        lt = draw_lead_times(rng, 3, 0.8, 200)
        sim = simulate_policy(demand, np.full(200, 9.0), 2.0, 3, 5, lt, initial_stock=50.0)
        np.testing.assert_allclose(sim["served"] + sim["lost"], demand)
        self.assertTrue((sim["stock_end"] >= -1e-9).all())
        self.assertTrue((sim["lost"] >= 0).all())
        self.assertTrue((lt >= 1).all())

    def test_perfect_forecast_has_no_stockouts(self):
        demand = np.tile([5.0, 8.0, 12.0, 6.0], 50)
        L = 2
        ext = np.r_[demand, demand[:L]]
        perfect = np.array([ext[t + 1 : t + 1 + L].sum() for t in range(len(demand))])
        sim = simulate_policy(demand, perfect / L, 0.0, L, 3, np.full(len(demand), L), initial_stock=40.0)
        self.assertEqual(sim["lost"].sum(), 0.0)

    def test_reorder_recommendation(self):
        rec = reorder_recommendation(current_stock=5, on_order=0, rate=10, ss=4, lead_time=2, cycle_days=5)
        self.assertAlmostEqual(rec["reorder_point"], 24.0)
        self.assertAlmostEqual(rec["order_quantity"], 74.0 - 5.0)
        self.assertEqual(reorder_recommendation(100, 0, 10, 4, 2, 5)["order_quantity"], 0.0)

    def test_safety_stock_is_quantile(self):
        demand = np.arange(1.0, 101.0)
        ss = safety_stock(demand, np.zeros(100), 1, 0.9)
        self.assertAlmostEqual(ss, np.quantile(demand, 0.9))


class TestEndToEnd(unittest.TestCase):
    """Benchmark reducido (LSTM pequeña, 1 semilla) sobre un directorio temporal."""

    ATC = "M01AE"

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.results = Path(cls.tmp.name)
        small_lstm = {
            **MODEL_CONFIG["bilstm"],
            "hidden_dim": 8,
            "num_layers": 1,
            "max_epochs": 2,
            "early_stopping_patience": 1,
            "seeds": [0],
        }
        cls.report = run_benchmark([cls.ATC], cls.results, lstm_cfg=small_lstm, make_figure=False, log=lambda *_: None)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_all_models_scored_on_same_days(self):
        cat = self.report["categories"][self.ATC]
        fc = pd.read_csv(forecasts_dir(self.results) / forecast_file(self.ATC), parse_dates=["date"])
        self.assertEqual(int((fc["split"] == "test").sum()), cat["split"]["n_test"])
        self.assertFalse(fc[fc["split"] != "next"][ALL_MODELS].isna().any().any())
        self.assertEqual(set(cat["test"]), set(ALL_MODELS))

    def test_selection_uses_validation(self):
        cat = self.report["categories"][self.ATC]
        best_val = min(ALL_MODELS, key=lambda m: cat["validation"][m]["MAE"])
        self.assertEqual(cat["selected_model"], best_val)

    def test_lead_time_forecast_file(self):
        L = ATC_METADATA[self.ATC]["lead_time_days"]
        lead = self.report["categories"][self.ATC]["lead_time_horizon"]
        self.assertEqual(lead["horizon_days"], L)
        self.assertTrue((forecasts_dir(self.results) / forecast_file(self.ATC, L)).exists())

    def test_inventory_experiment_common_random_numbers(self):
        lead = self.report["categories"][self.ATC]["lead_time_horizon"]
        fc = pd.read_csv(forecasts_dir(self.results) / forecast_file(self.ATC, lead["horizon_days"]))
        # Con la misma previsión en las tres políticas, los mismos sorteos dan el mismo resultado.
        res = run_inventory_experiment(self.ATC, fc, "MediaHistorica", 0.95, n_replicas=3, seed=7)
        static, ml = res["policies"]["estatica"], res["policies"]["dinamica_ml"]
        self.assertEqual(static["total_cost_eur"], ml["total_cost_eur"])
        self.assertEqual(ml["cost_saving_vs_static_eur"]["mean"], 0.0)
        for p in res["policies"].values():
            self.assertTrue(0.0 <= p["fill_rate_pct"]["mean"] <= 100.0)


if __name__ == "__main__":
    unittest.main()
