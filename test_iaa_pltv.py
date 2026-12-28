import contextlib
import csv
import io
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import iaa_pltv as m

START = date(2026, 1, 1)
META = ("Meta", "US", "Android")


def make(days=60, installs=1000, keep=0.5, arpdau=0.1, cpi=0.3, segment=META, scale=lambda offset: 1.0):
    """Constant retention and ARPDAU after D0, so LTV through day n is 0.1 + 0.05 n."""
    result = []
    for offset in range(days):
        cohort = m.Cohort(START + timedelta(days=offset), segment, installs, installs * cpi)
        for age in range(days - offset):
            active = installs if age == 0 else int(installs * keep)
            cohort.days[age] = (active, active * arpdau * scale(offset))
        result.append(cohort.finish())
    return result


def run_predict(cohorts, as_of=None, observe=7, horizons=(30,), goal=30, **options):
    return m.predict(cohorts, as_of or m.last_date(cohorts), observe, horizons, goal, **options)


class HistoryTest(unittest.TestCase):
    def test_observed_and_extrapolated_ltv(self):
        cohorts = make()
        ltv, _, last = m.History(cohorts).curve(m.last_date(cohorts), 8)
        self.assertEqual(last, 52)  # 8 cohorts reach D52 after 60 install days
        for age in (0, 7, 52, 53, 180):  # flat retention stays flat when extended
            self.assertAlmostEqual(ltv[age], 0.1 + 0.05 * age)

    def test_power_law_tail(self):
        cohorts = make(installs=10 ** 9)
        for cohort in cohorts:
            for age in cohort.days:
                active = 10 ** 9 if age == 0 else round(0.4 * age ** -0.5 * 10 ** 9)
                cohort.days[age] = (active, active * 0.1)
        ltv = m.History(cohorts).curve(m.last_date(cohorts), 8).ltv
        self.assertAlmostEqual(ltv[180], 0.1 + sum(0.04 * age ** -0.5 for age in range(1, 181)), places=6)

    def test_needs_enough_history(self):
        cohorts = make(days=10)
        self.assertIsNone(m.History(cohorts).curve(m.last_date(cohorts), 8))


class MethodTest(unittest.TestCase):
    def test_hand_calculated_methods(self):
        # History LTV: D7 0.45, D30 1.60. This cohort earns double: D7 900.
        cohort = make(days=40, scale=lambda offset: 2.0)[0]
        # Its retention is 0.5 against 0.4 in history, so the remaining 1150 grows by 1.25.
        curve = m.Curve([0.1 + 0.05 * age for age in range(366)], [1.0] + [0.4] * 60, 60)
        expected = {"retention_arpdau": 900 + 1150, "retention_multiplier": 900 + 1150 * 1.25,
                    "revenue_multiplier": 900 * 1.6 / 0.45,
                    "history_average": 1600}
        for method, value in expected.items():
            self.assertAlmostEqual(m.predict_revenue(cohort, 7, curve, method, 30), value)
            self.assertAlmostEqual(m.predict_revenue(cohort, 7, curve, method, 5), 700)


    def test_retention_level_uses_last_seven_seen_days(self):
        cohort = make(days=40)[0]
        curve = m.Curve([0.0] * 366, [1.0] + [0.9] * 3 + [0.4] * 57, 60)
        self.assertAlmostEqual(m.retention_level(cohort, 10, curve), 1.25)  # D4-D10 only
        self.assertAlmostEqual(m.retention_level(cohort, 3, curve), 0.5 / 0.9)
        self.assertEqual(m.retention_level(cohort, 7, m.Curve([0.0] * 366, [1.0] + [0.0] * 60, 60)), 1.0)


class BacktestTest(unittest.TestCase):
    def rows(self, cohorts, horizons=(14, 30), **options):
        return list(m.backtest(cohorts, options.get("as_of", m.last_date(cohorts)), 7, horizons))

    def test_constant_data_is_exact(self):
        rows = self.rows(make())
        self.assertEqual({row["horizon"] for row in rows}, {14, 30})
        self.assertEqual({row["extrapolated"] for row in rows}, {True, False})
        for row in rows:
            for method in m.METHODS:
                self.assertAlmostEqual(row[method], row["actual_revenue"])

    def test_future_data_never_leaks(self):
        clean, changed = make(), make()
        origin = START + timedelta(days=29)  # cohort 22 finishes D7
        for cohort in changed:
            for age in cohort.days:
                if cohort.installed + timedelta(days=age) > origin:
                    cohort.days[age] = (1, 999.0)
            cohort.finish()
        first, second = ([row for row in self.rows(data) if row["as_of"] <= origin] for data in (clean, changed))
        self.assertTrue(first)
        for one, two in zip(first, second):
            self.assertEqual([one[key] for key in m.METHODS], [two[key] for key in m.METHODS])
        self.assertNotEqual(first[-1]["actual_revenue"], second[-1]["actual_revenue"])

    def test_only_scores_outcomes_finished_by_as_of(self):
        cutoff = START + timedelta(days=45)
        rows = self.rows(make(), as_of=cutoff)
        self.assertTrue(rows)
        self.assertLessEqual(max(row["install_date"] + timedelta(days=row["horizon"]) for row in rows), cutoff)

    def test_error_bias_and_best(self):
        base = {"segment": "x", "horizon": 30, "extrapolated": False,
                "retention_multiplier": 0}
        rows = [{**base, "actual_revenue": 100, "retention_arpdau": 110, "revenue_multiplier": 101,
                 "history_average": 150},
                {**base, "actual_revenue": 300, "retention_arpdau": 290, "revenue_multiplier": 303,
                 "history_average": 350}]
        score = m.summarize(rows)["x", 30, False]
        self.assertAlmostEqual(score["wape"]["retention_arpdau"], 0.05)
        self.assertAlmostEqual(score["bias"]["retention_arpdau"], 0)
        self.assertAlmostEqual(score["bias"]["history_average"], 0.25)
        self.assertEqual(score["best"], "revenue_multiplier")

    def test_multiplier_wins_when_cohort_quality_varies(self):
        cohorts = make(days=80, scale=lambda offset: 0.7 if offset % 2 else 1.3)
        score = m.summarize(self.rows(cohorts))[("Meta/US/Android", 30, False)]
        self.assertEqual(score["best"], "revenue_multiplier")
        self.assertLess(score["wape"]["revenue_multiplier"], score["wape"]["history_average"])


class PredictTest(unittest.TestCase):
    def test_ltv_roas_payback_and_highest_cpi(self):
        results, rows, _ = run_predict(make(days=90, cpi=0.42), horizons=(14, 180), goal=30, target_roas=1.25)
        result = results[0]
        points = {point["horizon"]: point for point in result["points"]}
        self.assertAlmostEqual(points[30]["ltv"], 1.6)
        self.assertAlmostEqual(points[30]["roas"], 1.6 / 0.42)
        self.assertEqual([h for h in points if points[h]["extrapolated"]], [180])
        self.assertIsNone(points[180]["error"])
        self.assertAlmostEqual(points[30]["error"], 0)
        self.assertAlmostEqual(points[30]["bias"], 0)
        self.assertEqual(result["payback_day"], 7)  # 0.1 + 0.05 x 7 = 0.45 is the first above 0.42
        self.assertAlmostEqual(result["max_cpi"], 1.28)
        self.assertEqual(result["cohorts"], 7)
        self.assertEqual(len(rows), 7 * 3)
        self.assertEqual({row["observed_through"] for row in rows}, set(range(7, 14)))

    def test_retention_multiplier_wins_when_only_retention_varies(self):
        cohorts = make(days=90)
        for offset, cohort in enumerate(cohorts):
            for age in cohort.days:
                if age:
                    active = 300 if offset % 2 else 700
                    cohort.days[age] = (active, active * 0.1)
            cohort.finish()
        result = run_predict(cohorts)[0][0]
        self.assertEqual(result["method"], "retention_multiplier")
        # Alternating D1+ revenue of $0.07 and $0.03; the week holds four $0.07 cohorts and three $0.03.
        self.assertAlmostEqual(result["points"][0]["ltv"], 0.1 + 30 * (4 * 0.07 + 3 * 0.03) / 7, delta=0.001)

    def test_highest_cpi_drops_past_overestimation_only(self):
        # Revenue per user falls by install date, so history overestimates; reversed, it underestimates.
        falling = run_predict(make(days=90, cpi=1, scale=lambda offset: 2 - offset / 60))[0][0]
        rising = run_predict(make(days=90, cpi=1, scale=lambda offset: 0.5 + offset / 60))[0][0]
        high, low = falling["points"][0], rising["points"][0]
        self.assertGreater(high["bias"], 0)
        self.assertAlmostEqual(falling["max_cpi"], high["ltv"] / (1 + high["bias"]))
        self.assertLess(low["bias"], 0)
        self.assertAlmostEqual(rising["max_cpi"], low["ltv"])
        self.assertEqual(rising["overestimate"], 0)

    def test_verdict_uses_the_reduced_cpi(self):
        cohorts = make(days=90, scale=lambda offset: 2 - offset / 60)
        result = run_predict(cohorts)[0][0]
        for cohort in cohorts:  # a CPI between the reduced and the raw limit
            cohort.spend = cohort.installs * (result["max_cpi"] + result["points"][0]["ltv"]) / 2
        again = run_predict(cohorts)[0][0]
        self.assertGreater(again["points"][0]["roas"], 1)
        self.assertLess(again["max_cpi"], again["cpi"])
        self.assertNotIn("继续买", again["verdict"])

    def test_own_data_after_as_of_is_ignored(self):
        cohorts = make()
        as_of = START + timedelta(days=50)
        before = run_predict(cohorts, as_of)[1]
        for cohort in cohorts:
            for age in cohort.days:
                if cohort.installed + timedelta(days=age) > as_of:
                    cohort.days[age] = (1, 999.0)
            cohort.finish()
        self.assertEqual(before, run_predict(cohorts, as_of)[1])

    def test_shorter_observation(self):
        _, rows, _ = run_predict(make(), observe=3)
        self.assertEqual({row["observed_through"] for row in rows}, set(range(3, 10)))
        self.assertAlmostEqual(rows[0]["predicted_ltv"], 1.6)

    def test_organic_and_short_history(self):
        cohorts = make(cpi=0) + make(segment=("TikTok", "US", "Android"))[-12:]
        results, _, skipped = run_predict(cohorts)
        self.assertEqual([row["segment"] for row in results], ["Meta/US/Android"])
        self.assertIsNone(results[0]["payback_day"])
        self.assertIsNone(results[0]["verdict"])
        self.assertIsNone(results[0]["points"][0]["roas"])
        self.assertEqual(skipped, [("TikTok/US/Android", "历史数据不足")])

    def test_verdict(self):
        self.assertIn("继续买", m.verdict(1.0, 1.2, 0.1))
        self.assertIn("买贵了", m.verdict(1.0, 0.8, 0.1))
        self.assertIn("接近盈亏线", m.verdict(1.0, 1.05, 0.1))
        self.assertIn("没有同类回测", m.verdict(1.0, 2.0, None))

    def test_method_falls_back_to_a_tested_shorter_day(self):
        def score(best, tests=20):
            return {"tests": tests, "best": best}
        scores = {("x", 30, False): score("revenue_multiplier"), ("x", 90, True): score("history_average"),
                  ("x", 60, False): score("history_average", tests=3)}
        self.assertEqual(m.choose_method(scores, "x", [30, 60, 90], 90, 80), ("history_average", 90))
        # D90 was only tested as an extrapolation and D60 has too few tests.
        self.assertEqual(m.choose_method(scores, "x", [30, 60, 90], 90, 200), ("revenue_multiplier", 30))
        self.assertEqual(m.choose_method({}, "x", [30], 30, 40), ("retention_arpdau", None))


class CommandTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def write(self, *rows):
        path = self.folder / "input.csv"
        with path.open("w", newline="", encoding="utf-8") as file:
            csv.writer(file).writerows([m.FIELDS, *rows])
        return path

    def run_command(self, *arguments):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            m.run(m.build_parser().parse_args([*map(str, arguments), "--output", str(self.folder / "out.csv")]))
        return output.getvalue()

    def test_simulate_predict_and_backtest(self):
        data = self.folder / "demo.csv"
        m.simulate(data, 42, days=100)
        text = self.run_command("predict", "--input", data, "--horizons", "30,180")
        for part in ("Meta/US/Android", "D180*", "CPI 最高", "回测误差最小"):
            self.assertIn(part, text)
        self.assertIn("收入倍率", self.run_command("backtest", "--input", data, "--horizons", "30"))
        with self.assertRaisesRegex(ValueError, "later than"):
            self.run_command("predict", "--input", data, "--horizons", "7")

    def test_revenue_without_active_users_is_kept_and_reported(self):
        good = ("2026-01-01", *META, 100, 30, 0, 100, 5)
        cohorts = m.load_cohorts(self.write(good, good[:6] + (1, 0, 0.03)))
        self.assertAlmostEqual(cohorts[0].revenue[1], 5.03)
        self.assertEqual(m.late_revenue(cohorts), (1, 0.03))
        data = self.folder / "demo.csv"
        m.simulate(data, 42, days=60)
        arguments = ("predict", "--input", data, "--horizons", "30")
        self.assertNotIn("0 活跃", self.run_command(*arguments))
        lines = data.read_text(encoding="utf-8").splitlines()
        cells = lines[40].split(",")
        cells[7], cells[8] = "0", "0.03"
        lines[40] = ",".join(cells)
        data.write_text("\n".join(lines), encoding="utf-8")
        self.assertIn("有 1 行当天 0 活跃", self.run_command(*arguments))

    def test_rejects_bad_rows(self):
        good = ("2026-01-01", *META, 100, 30, 0, 100, 5)
        for bad in (good, good[:6] + (1, 101, 5), good[:6] + (1, 40, "nan"),
                    good[:5] + (31, 1, 40, 2), good[:6] + (2, 40, 2)):
            with self.assertRaises(ValueError):
                m.load_cohorts(self.write(good, bad))


if __name__ == "__main__":
    unittest.main()
