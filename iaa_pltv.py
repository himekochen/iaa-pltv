"""Predict cohort LTV and ROAS for IAA apps, and score the predictions on past cohorts."""

import argparse
import csv
import math
import random
import sys
from bisect import bisect_right
from collections import defaultdict, namedtuple
from dataclasses import dataclass, field
from datetime import date, timedelta
from itertools import accumulate
from pathlib import Path

FIELDS = (
    "install_date", "channel", "country", "platform", "installs", "spend",
    "age", "active_users", "ad_revenue",
)
METHODS = {
    "retention_arpdau": "留存 × ARPDAU",
    "retention_multiplier": "留存倍率",
    "revenue_multiplier": "收入倍率",
    "history_average": "历史平均",
}
MIN_AGE = 7        # a curve needs at least D7 observed
RECENT_DAYS = 7    # install dates summarized by predict
MIN_TESTS = 8      # past cohorts needed before a backtest result is used
LIMIT = 365        # last age that can be predicted

# ltv: cumulative revenue per install for D0..D365; retention: observed days only;
# last: last observed age.
Curve = namedtuple("Curve", "ltv retention last")


@dataclass
class Cohort:
    installed: date
    segment: tuple
    installs: int
    spend: float
    days: dict = field(default_factory=dict)  # age -> (active, revenue)

    def finish(self):
        """Check that ages have no holes and store cumulative revenue by age."""
        missing = [age for age in range(max(self.days) + 1) if age not in self.days]
        if missing:
            raise ValueError(f"cohort {self.installed} {'/'.join(self.segment)} has no row for age "
                             f"{missing[0]} (write zeros explicitly)")
        self.last = max(self.days)
        self.revenue = list(accumulate(self.days[age][1] for age in range(self.last + 1)))
        return self


def load_cohorts(path):
    cohorts = {}
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not set(FIELDS).issubset(reader.fieldnames or []):
            raise ValueError(f"CSV requires columns: {', '.join(FIELDS)}")
        for line, row in enumerate(reader, start=2):
            try:
                installed = date.fromisoformat(row["install_date"])
                segment = tuple(row[key].strip() for key in ("channel", "country", "platform"))
                installs, active, age = (int(row[key]) for key in ("installs", "active_users", "age"))
                spend, revenue = (float(row[key]) for key in ("spend", "ad_revenue"))
                if not (
                    all(segment) and age >= 0 and 0 <= active <= installs and installs > 0
                    and math.isfinite(spend) and spend >= 0
                    and math.isfinite(revenue) and revenue >= 0
                ):
                    raise ValueError("invalid cohort counts, spend, or revenue")
                key = (installed, segment)
                cohort = cohorts.setdefault(key, Cohort(installed, segment, installs, spend))
                if (cohort.installs, cohort.spend) != (installs, spend) or age in cohort.days:
                    raise ValueError("duplicate age or inconsistent installs/spend in cohort")
                cohort.days[age] = (active, revenue)
            except (AttributeError, TypeError, ValueError) as error:
                raise ValueError(f"CSV line {line}: {error}") from error
    if not cohorts:
        raise ValueError("CSV has no data rows")
    return [cohort.finish() for cohort in cohorts.values()]


def late_revenue(cohorts):
    """(rows, revenue) with ad revenue but no active users, usually late or time-zone-shifted reporting."""
    values = [revenue for cohort in cohorts for active, revenue in cohort.days.values() if revenue and not active]
    return len(values), sum(values)


def last_date(cohorts):
    return max(cohort.installed + timedelta(days=cohort.last) for cohort in cohorts)


def log_slope(points):
    """Least-squares slope of log(value) on log(age)."""
    logs = [(math.log(age), math.log(value)) for age, value in points]
    mean_x = sum(x for x, _ in logs) / len(logs)
    mean_y = sum(y for _, y in logs) / len(logs)
    return sum((x - mean_x) * (y - mean_y) for x, y in logs) / sum((x - mean_x) ** 2 for x, _ in logs)


class History:
    """Totals by age for one segment, readable as they stood on any past date."""

    def __init__(self, cohorts):
        rows = defaultdict(list)
        for cohort in sorted(cohorts, key=lambda cohort: cohort.installed):
            for age, (active, revenue) in cohort.days.items():
                rows[age].append((cohort.installed, cohort.installs, active, revenue))
        self.dates = {age: [row[0] for row in group] for age, group in rows.items()}
        self.totals = {age: [list(accumulate(row[column] for row in group)) for column in (1, 2, 3)]
                       for age, group in rows.items()}

    def curve(self, as_of, min_history):
        """Curve from what was visible at as_of, or None without enough history.

        Each age uses every cohort that had reached it by as_of. Later ages extend
        retention with a power law and hold ad ARPDAU at its last-week level.
        """
        observed = []  # (retention, revenue per install, active, revenue) by age
        while len(observed) in self.dates and len(observed) <= LIMIT:
            age = len(observed)
            count = bisect_right(self.dates[age], as_of - timedelta(days=age))
            if count < min_history:
                break
            installs, active, revenue = (column[count - 1] for column in self.totals[age])
            if not active:
                break
            observed.append((active / installs, revenue / installs, active, revenue))
        last = len(observed) - 1
        if last < MIN_AGE:
            return None
        daily = [row[1] for row in observed]
        # Fit the tail on later ages: early churn is steeper and would distort it.
        slope = min(0.0, log_slope([(age, observed[age][0]) for age in range(max(1, last // 3), last + 1)]))
        week = observed[-7:]
        arpdau = sum(row[3] for row in week) / sum(row[2] for row in week)
        daily += [observed[last][0] * (age / last) ** slope * arpdau for age in range(last + 1, LIMIT + 1)]
        return Curve(list(accumulate(daily)), [row[0] for row in observed], last)


def retention_level(cohort, seen, curve):
    """This cohort's retention over its last 7 seen days, relative to history on the same days."""
    ages = range(max(1, seen - 6), min(seen, curve.last) + 1)
    expected = cohort.installs * sum(curve.retention[age] for age in ages)
    return sum(cohort.days[age][0] for age in ages) / expected if expected else 1.0


def predict_revenue(cohort, seen, curve, method, age):
    """Cumulative cohort revenue through age, given its own data through D{seen}."""
    ltv = curve.ltv
    if age <= seen:
        return cohort.revenue[age]
    remaining = cohort.installs * (ltv[age] - ltv[seen])
    if method == "retention_arpdau":
        return cohort.revenue[seen] + remaining
    if method == "retention_multiplier":
        return cohort.revenue[seen] + remaining * retention_level(cohort, seen, curve)
    if method == "revenue_multiplier":
        return cohort.revenue[seen] * ltv[age] / ltv[seen] if ltv[seen] else 0.0
    return cohort.installs * ltv[age]


def by_segment(cohorts):
    groups = defaultdict(list)
    for cohort in cohorts:
        groups[cohort.segment].append(cohort)
    return dict(sorted(groups.items()))


def backtest(cohorts, as_of, observe, horizons, min_history=8):
    """Predict each past cohort on the day it finished D{observe}, using only data visible then."""
    for segment, group in by_segment(cohorts).items():
        history = History(group)
        for cohort in sorted(group, key=lambda cohort: cohort.installed):
            scored = [horizon for horizon in horizons if horizon <= cohort.last
                      and cohort.installed + timedelta(days=horizon) <= as_of]
            origin = cohort.installed + timedelta(days=observe)
            curve = history.curve(origin, min_history) if scored else None
            if curve is None:
                continue
            for horizon in scored:
                yield {
                    "install_date": cohort.installed, "as_of": origin, "segment": "/".join(segment),
                    "observed_through": observe, "horizon": horizon, "history_through": curve.last,
                    "extrapolated": horizon > curve.last, "installs": cohort.installs,
                    "actual_revenue": cohort.revenue[horizon],
                    **{method: predict_revenue(cohort, observe, curve, method, horizon) for method in METHODS},
                }


def summarize(rows):
    """Error of every method by (segment, horizon, extrapolated)."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["segment"], row["horizon"], row["extrapolated"]].append(row)
    result = {}
    for key, group in sorted(groups.items()):
        actual = sum(row["actual_revenue"] for row in group)
        if not actual:
            continue
        errors = {method: [row[method] - row["actual_revenue"] for row in group] for method in METHODS}
        wape = {method: sum(map(abs, values)) / actual for method, values in errors.items()}
        result[key] = {"tests": len(group), "wape": wape, "best": min(wape, key=wape.get),
                       "bias": {method: sum(values) / actual for method, values in errors.items()}}
    return result


def score_for(scores, segment, horizon, extrapolated):
    """Backtest result for the same kind of prediction, or None if there are too few tests."""
    score = scores.get((segment, horizon, extrapolated))
    return score if score and score["tests"] >= MIN_TESTS else None


def choose_method(scores, segment, horizons, goal, trained):
    """One method per segment, so its LTV curve is consistent: best at the goal day,
    else at the nearest shorter horizon that has been tested."""
    for horizon in sorted((h for h in horizons if h <= goal), reverse=True):
        score = score_for(scores, segment, horizon, horizon > trained)
        if score:
            return score["best"], horizon
    return "retention_arpdau", None


def verdict(cpi, max_cpi, error):
    if error is None:
        return "没有同类回测，先别据此加量"
    gap = max_cpi / cpi - 1
    if abs(gap) <= error:
        return "接近盈亏线，差距在回测误差内"
    return "可以继续买" if gap > 0 else "买贵了"


def predict(cohorts, as_of, observe, horizons, goal, target_roas=1.0, min_history=8):
    """Summarize the last RECENT_DAYS install dates that have finished D{observe}, by segment."""
    horizons = sorted({*horizons, goal})
    scores = summarize(backtest(cohorts, as_of, observe, horizons, min_history))
    newest = as_of - timedelta(days=observe)
    results, rows, skipped = [], [], []
    for segment, group in by_segment(cohorts).items():
        name = "/".join(segment)
        targets = [cohort for cohort in group if cohort.last >= observe
                   and newest - timedelta(days=RECENT_DAYS) < cohort.installed <= newest]
        curve = History(group).curve(as_of, min_history)
        if not targets or curve is None:
            skipped.append((name, "截止日前 7 天没有刚跑完观察期的用户，可用 --as-of 换个截止日" if curve else "历史数据不足"))
            continue
        trained = curve.last
        method, basis = choose_method(scores, name, horizons, goal, trained)
        seen = {id(cohort): min(cohort.last, (as_of - cohort.installed).days) for cohort in targets}
        installs, spend = sum(c.installs for c in targets), sum(c.spend for c in targets)
        cpi = spend / installs

        def total(age, using=method):
            return sum(predict_revenue(c, seen[id(c)], curve, using, age) for c in targets) / installs

        points = []
        for horizon in horizons:
            score = score_for(scores, name, horizon, horizon > trained)
            points.append({"horizon": horizon, "ltv": total(horizon), "extrapolated": horizon > trained,
                           "roas": total(horizon) / cpi if cpi else None,
                           "error": score["wape"][method] if score else None,
                           "bias": score["bias"][method] if score else None})
        at_goal = next(point for point in points if point["horizon"] == goal)
        # Remove past overestimation, but never raise the limit for past underestimation.
        overestimate = max(0.0, at_goal["bias"] or 0.0)
        max_cpi = at_goal["ltv"] / target_roas / (1 + overestimate)
        results.append({
            "segment": name, "cohorts": len(targets), "installs": installs, "cpi": cpi,
            "history_through": trained, "method": method, "method_basis": basis, "points": points,
            "payback_day": next((age for age in range(LIMIT + 1) if total(age) >= cpi), None) if cpi else None,
            "max_cpi": max_cpi, "overestimate": overestimate,
            "verdict": verdict(cpi, max_cpi, at_goal["error"]) if cpi else None,
        })
        for cohort in sorted(targets, key=lambda cohort: cohort.installed):
            for horizon in horizons:
                values = {key: predict_revenue(cohort, seen[id(cohort)], curve, key, horizon) for key in METHODS}
                rows.append({
                    "install_date": cohort.installed, "as_of": as_of, "segment": name,
                    "installs": cohort.installs, "spend": cohort.spend,
                    "observed_through": seen[id(cohort)], "horizon": horizon,
                    "extrapolated": horizon > trained, "method": method,
                    "predicted_revenue": values[method], "predicted_ltv": values[method] / cohort.installs,
                    "predicted_roas": values[method] / cohort.spend if cohort.spend else "",
                    **{f"ltv_{key}": value / cohort.installs for key, value in values.items()},
                })
    return results, rows, skipped


def simulate(path, seed, days=270):
    """Generate cohorts through the last day.

    Retention is a stretched exponential plus a floor, not the power law used for
    extrapolation, and early monetization gradually improves partway through.
    """
    rng = random.Random(seed)
    start = date(2026, 1, 1)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(FIELDS)
        for offset in range(days):
            installed = start + timedelta(days=offset)
            early_revenue_lift = 1 + 0.35 * min(1, max(0, offset - 80) / 120)
            for channel, cpi, scale in (("Meta", 0.60, 1.0), ("Google", 0.33, 0.85)):
                installs = rng.randint(600, 1500)
                spend = round(installs * cpi * rng.uniform(0.9, 1.1), 2)
                quality = rng.uniform(0.85, 1.15)
                for age in range(days - offset):
                    rate = min(1.0, scale * quality * (0.02 + 0.62 * math.exp(-0.62 * age ** 0.42)))
                    noise = rng.gauss(0, math.sqrt(installs * rate * (1 - rate)))
                    active = installs if age == 0 else min(installs, max(0, round(installs * rate + noise)))
                    arpdau = (0.052 + 0.025 * math.exp(-age / 10)) * quality
                    if age <= 7:
                        arpdau *= early_revenue_lift
                    revenue = round(active * arpdau * rng.uniform(0.92, 1.08), 4)
                    writer.writerow((installed, channel, "US", "Android", installs, spend, age, active, revenue))


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: round(value, 4) if isinstance(value, float) else value
                             for key, value in row.items()})


def print_prediction(results, skipped, as_of, observe, goal, target_roas):
    newest = as_of - timedelta(days=observe)
    print(f"数据截止 {as_of}，汇总 {newest - timedelta(days=RECENT_DAYS - 1)} 至 {newest} 安装的用户"
          f"（都已跑完 D{observe}）")
    for row in results:
        paid = row["cpi"] > 0
        print(f"\n{row['segment']}：安装 {row['installs']:,}，"
              + (f"CPI ${row['cpi']:.3f}" if paid else "无花费，只看 LTV"))
        print(f"  预测 LTV{' / ROAS' if paid else ''}（括号内为回测误差）")
        for point in row["points"]:
            label = f"D{point['horizon']}{'*' if point['extrapolated'] else ''}"
            error = "未回测"
            if point["error"] is not None:
                error = f"误差 {point['error']:.1%}，偏{'高' if point['bias'] >= 0 else '低'} {abs(point['bias']):.1%}"
            roas = f" / {point['roas']:.0%}" if paid else ""
            print(f"    {label:<6}${point['ltv']:.3f}{roas}（{error}）")
        if paid:
            day = row["payback_day"]
            star = "*" if day is not None and day > row["history_through"] else ""
            print(f"  回本：{f'D{day}{star}' if day is not None else f'{LIMIT} 天内未回本'}")
            aim = f"D{goal} 回本" if target_roas == 1 else f"D{goal} ROAS 达到 {target_roas:.0%}"
            cut = ""
            if row["overestimate"] >= 0.0005:
                raw = row["max_cpi"] * (1 + row["overestimate"])
                cut = f"（预测 ${raw:.3f}，已扣掉历史高估 {row['overestimate']:.1%}）"
            print(f"  要 {aim}，CPI 最高 ${row['max_cpi']:.3f}{cut} → {row['verdict']}")
        basis = f"D{row['method_basis']} 回测误差最小" if row["method_basis"] else "回测不足，用默认方法"
        print(f"  方法：{METHODS[row['method']]}（{basis}）")
    for name, reason in skipped:
        print(f"\n{name}：未预测，{reason}")
    if any(point["extrapolated"] for row in results for point in row["points"]):
        print("\n* 超出历史实测天龄，靠外推")


def print_backtest(scores):
    print("渠道 | 预测到 | 批数 | " + " | ".join(METHODS.values()) + " | 最准")
    for (segment, horizon, extrapolated), score in scores.items():
        cells = " | ".join(f"{score['wape'][method]:.1%}（{score['bias'][method]:+.1%}）" for method in METHODS)
        few = "（批数太少）" if score["tests"] < MIN_TESTS else ""
        print(f"{segment} | D{horizon}{'*' if extrapolated else ''} | {score['tests']} | {cells} | "
              f"{METHODS[score['best']]}{few}")
    print("\n数字为收入误差 WAPE，括号内为偏差，正值代表高估")
    if any(key[2] for key in scores):
        print("* 预测当时历史还没跑到这个天龄，靠外推")


def number(low, high=math.inf, kind=float):
    def parse(text):
        value = kind(text)
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"{text} is out of range")
        return value
    return parse


def day_list(text):
    try:
        return sorted({number(1, LIMIT, int)(item) for item in text.split(",")})
    except ValueError:
        raise argparse.ArgumentTypeError("use days such as 30,60,90,180") from None


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--input", type=Path, required=True)
    shared.add_argument("--as-of", type=date.fromisoformat, help="last complete day (default: last in CSV)")
    shared.add_argument("--observe", type=number(1, 60, int), default=7,
                        help="days of cohort data used to predict, e.g. 3 (default 7)")
    shared.add_argument("--horizons", type=day_list, default=[30, 60, 90, 180], help="default 30,60,90,180")
    shared.add_argument("--min-history", type=number(1, kind=int), default=8,
                        help="cohorts needed before an age counts as observed (default 8)")

    command = commands.add_parser("predict", parents=[shared], help="LTV, ROAS, payback and highest CPI")
    command.add_argument("--payback-days", type=number(1, LIMIT, int), default=90,
                         help="day by which spend should be recovered (default 90)")
    command.add_argument("--target-roas", type=number(0.01), default=1.0,
                         help="ROAS wanted on that day, e.g. 1.2 (default 1)")
    command.add_argument("--output", type=Path, default=Path("output/predictions.csv"))

    command = commands.add_parser("backtest", parents=[shared], help="score every method on past cohorts")
    command.add_argument("--output", type=Path, default=Path("output/backtest.csv"))

    command = commands.add_parser("simulate", help="write demo cohort data")
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--output", type=Path, default=Path("output/simulated_cohorts.csv"))
    return parser


def run(args):
    if args.command == "simulate":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        simulate(args.output, args.seed)
    else:
        needed = [*args.horizons, *([args.payback_days] if args.command == "predict" else [])]
        if min(needed) <= args.observe:
            raise ValueError(f"every predicted day must be later than --observe {args.observe}")
        cohorts = load_cohorts(args.input)
        count, late = late_revenue(cohorts)
        if count:
            print(f"注意：有 {count:,} 行当天 0 活跃却有广告收入，共 ${late:,.2f}，已照常计入。"
                  "若金额不小，请检查活跃数据是否漏了\n")
        as_of = args.as_of or last_date(cohorts)
        if args.command == "backtest":
            rows = list(backtest(cohorts, as_of, args.observe, args.horizons, args.min_history))
            if not rows:
                raise ValueError("not enough history to backtest these days")
            print_backtest(summarize(rows))
        else:
            results, rows, skipped = predict(cohorts, as_of, args.observe, args.horizons,
                                             args.payback_days, args.target_roas, args.min_history)
            if not rows:
                raise ValueError("nothing to predict: " + "; ".join(f"{name} {why}" for name, why in skipped))
            print_prediction(results, skipped, as_of, args.observe, args.payback_days, args.target_roas)
        write_rows(args.output, rows)
    print(f"\n已写入 {args.output}")


def main():
    args = build_parser().parse_args()
    try:
        run(args)
    except (OSError, ValueError) as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
