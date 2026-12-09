"""
The Value Ledger: ACCT 3343 Long Analysis App
=============================================

The question: among ~700 US small- and mid-cap companies (none of them in my short app),
which are cheap, durable businesses that smart money is buying (BUY), and which show
accounting red flags that short sellers are also betting against (SELL)?

SELL (short candidates): earnings-quality and crowding red flags
  1. Chapter 3: scaled total accruals (STA), scaled net operating assets (SNOA) and the
     Beneish manipulation score (PROBM / PMAN)
  2. Chapter 4: Altman Z distress
  3. Chapter 9: short interest as a share of shares outstanding
  A company with at least N of these five flags is a SELL candidate.

BUY (long candidates), a different analysis (assignment rule 2), following Gray and
Carlisle's Quantitative Value process:
  0. Not a SELL candidate (a consistency guard)
  1. Cheap (Chapters 7 and 8): composite rank of the valuation yields you choose
  2. Durable (Chapters 2, 5 and 6): a complete F-score and a quality score, each above its floor
  3. Smart money (Chapter 9): buybacks, open-market insider buying, activist filings
  Ranked by quality inside the cheapest group, or by Greenblatt's Magic Formula (Ch 11).

Chapter 10: every rule is also backtested point in time (six-month reporting lag, July
formation, equal weights), the same way as the instructor's backtesting notebook.

Every formula follows the instructor's chapter notebooks
(github.com/x2003xuy/acct3343-public). Missing inputs stay missing: a missing input never
raises a SELL flag, and a company can't pass a BUY step without the data that step needs.

Data: universe.csv (one row per company), built with yfinance in build_universe.py. The
latest fiscal year has no suffix; earlier years end in _prev, _prev2 and _prev3.
"""
from pathlib import Path
from statistics import NormalDist
from string import Template
import hashlib
import html
import json
import math
import textwrap

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ============================================================================
# 1. SETTINGS
# ============================================================================
DATA_FILE = Path(__file__).with_name("universe.csv")

# Assignment rule 1: my 60 Second Pitch company may not appear anywhere in the app.
PITCH_TICKER = "UBER"          # Uber Technologies (not in this universe either; dropped anyway)

YEARS = ["", "_prev", "_prev2", "_prev3"]   # column suffixes, latest fiscal year first
BACKTEST_YEARS = [2023, 2024, 2025]          # complete July-to-June holding years
LIVE_YEAR = 2026                             # formed July 1, 2026, still running
LAG_MONTHS = 6                 # Chapter 10: a statement is usable 6 months after year-end
STALE_DAYS = 548               # Chapter 10 review flag: statement older than ~18 months
COVERAGE_MIN = 0.25            # backtest: a step is skipped in a year when < 25% of firms have its data

ALTMAN_DISTRESS = 1.81         # Chapter 4 distress boundary
ALTMAN_ORIGINAL = 2.675        # Altman's original cutoff (Chapter 4)
BENEISH_CUTOFF = -1.78         # Beneish (1999) PROBM cutoff
MIN_SECTOR_FIRMS = 3           # course rule: a sector mean needs at least 3 valid firms
NORMAL = NormalDist()          # standard normal CDF for PMAN (Chapter 3 notebook)
F_SIGNALS = ["F_ROA", "F_CFO", "F_DROA", "F_ACCRUAL", "F_DLEV",
             "F_DLIQ", "F_EQ", "F_DGM", "F_DAT"]

# Chapter 7 (and Ch 2, Ch 8) price ratios, written as yields: higher = cheaper.
YIELDS = {
    "Earnings_Yield": "Earnings yield (E/P)",
    "Enterprise_Yield": "EBIT / TEV",
    "FCF_Yield": "Free cash flow / TEV",
    "Gross_Profits_Yield": "Gross profit / TEV",
    "Book_Yield": "Book / market (B/M)",
    "Normalized_Yield": "Normalized EBIT / TEV",
}
# Market data Yahoo only has for today: unknown on past formation dates (Chapter 10).
NO_HISTORY = ["current_shares_short", "current_shares_short_prior_month", "current_short_ratio",
              "current_short_percent_of_float", "current_short_percent_of_shares_out",
              "insider_buys_6m", "insider_buy_value_6m", "insider_buy_shares_6m",
              "insider_sells_6m", "insider_sell_value_6m", "insider_sell_shares_6m",
              "insider_yahoo_net_shares_6m", "activist_13d_12m",
              "current_insider_ownership_percent", "current_institutional_ownership_percent"]

# BENCHMARKS (written by data_pipeline/embed_benchmarks.py from benchmarks.json; month-end
# adjusted closes from Yahoo Finance, plus each July entry and June exit close)
BENCH = {'pulled_on': '2026-12-09',
 'dates': {'2022': {'entry': '2022-07-01', 'exit': '2023-06-30'},
           '2023': {'entry': '2023-07-03', 'exit': '2024-06-28'},
           '2024': {'entry': '2024-07-01', 'exit': '2025-06-30'},
           '2025': {'entry': '2025-07-01', 'exit': '2026-06-30'},
           '2026': {'entry': '2026-07-01', 'exit': None}},
 'sources': {'^SP500TR': 'S&P 500 total-return index (the Class 9 benchmark)',
             'IJR': 'iShares Core S&P Small-Cap ETF, adjusted close (small-cap total-return proxy)',
             '^IRX': '13-week US Treasury bill yield, % per year (risk-free rate)'},
 'series': {'^SP500TR': {'monthly': {'2021-06': 8942.7803,
                                     '2021-07': 9155.21,
                                     '2021-08': 9433.5801,
                                     '2021-09': 8994.8301,
                                     '2021-10': 9625.0195,
                                     '2021-11': 9558.3301,
                                     '2021-12': 9986.7002,
                                     '2022-01': 9469.9199,
                                     '2022-02': 9186.3701,
                                     '2022-03': 9527.46,
                                     '2022-04': 8696.6504,
                                     '2022-05': 8712.5996,
                                     '2022-06': 7993.4302,
                                     '2022-07': 8730.46,
                                     '2022-08': 8374.4199,
                                     '2022-09': 7603.1401,
                                     '2022-10': 8218.7002,
                                     '2022-11': 8678.0,
                                     '2022-12': 8178.02,
                                     '2023-01': 8691.8799,
                                     '2023-02': 8479.7998,
                                     '2023-03': 8791.1299,
                                     '2023-04': 8928.3496,
                                     '2023-05': 8967.1602,
                                     '2023-06': 9559.6699,
                                     '2023-07': 9866.7695,
                                     '2023-08': 9709.6797,
                                     '2023-09': 9246.7402,
                                     '2023-10': 9052.3096,
                                     '2023-11': 9879.0195,
                                     '2023-12': 10327.8301,
                                     '2024-01': 10501.3799,
                                     '2024-02': 11062.1104,
                                     '2024-03': 11418.0303,
                                     '2024-04': 10951.6602,
                                     '2024-05': 11494.7002,
                                     '2024-06': 11907.1504,
                                     '2024-07': 12052.0898,
                                     '2024-08': 12344.4297,
                                     '2024-09': 12608.0703,
                                     '2024-10': 12493.7402,
                                     '2024-11': 13227.1299,
                                     '2024-12': 12911.8203,
                                     '2025-01': 13271.3799,
                                     '2025-02': 13098.2197,
                                     '2025-03': 12360.21,
                                     '2025-04': 12276.3896,
                                     '2025-05': 13049.1299,
                                     '2025-06': 13712.71,
                                     '2025-07': 14020.46,
                                     '2025-08': 14304.6797,
                                     '2025-09': 14826.7998,
                                     '2025-10': 15173.9502,
                                     '2025-11': 15211.1396,
                                     '2025-12': 15220.4502,
                                     '2026-01': 15441.1504,
                                     '2026-02': 15323.7998,
                                     '2026-03': 14560.75,
                                     '2026-04': 16088.5596,
                                     '2026-05': 16935.3496,
                                     '2026-06': 16774.0703,
                                     '2026-07': 16763.4199,
                                     '2026-08': 17219.9395,
                                     '2026-09': 17160.4102,
                                     '2026-10': 17011.1406,
                                     '2026-11': 16500.5293},
                         'entry': {'2022': 8077.8901,
                                   '2023': 9571.3496,
                                   '2024': 11939.3799,
                                   '2025': 13697.6797,
                                   '2026': 16738.5605},
                         'exit': {'2022': 9559.6699,
                                  '2023': 11907.1504,
                                  '2024': 13712.71,
                                  '2025': 16774.0703,
                                  '2026': None},
                         'latest': 16190.54,
                         'latest_date': '2026-12-09'},
            'IJR': {'monthly': {'2021-06': 103.9671,
                                '2021-07': 101.4641,
                                '2021-08': 103.4058,
                                '2021-09': 100.9352,
                                '2021-10': 104.5126,
                                '2021-11': 101.9705,
                                '2021-12': 106.5438,
                                '2022-01': 98.8584,
                                '2022-02': 100.2168,
                                '2022-03': 100.5331,
                                '2022-04': 92.6492,
                                '2022-05': 94.3826,
                                '2022-06': 86.3723,
                                '2022-07': 94.9525,
                                '2022-08': 90.8493,
                                '2022-09': 81.9128,
                                '2022-10': 91.9933,
                                '2022-11': 95.6761,
                                '2022-12': 89.2858,
                                '2023-01': 97.7766,
                                '2023-02': 96.5973,
                                '2023-03': 91.5518,
                                '2023-04': 88.9956,
                                '2023-05': 87.5091,
                                '2023-06': 94.6847,
                                '2023-07': 99.9202,
                                '2023-08': 95.7584,
                                '2023-09': 90.0662,
                                '2023-10': 84.8721,
                                '2023-11': 91.8898,
                                '2023-12': 103.6281,
                                '2024-01': 99.5595,
                                '2024-02': 102.7665,
                                '2024-03': 106.1208,
                                '2024-04': 100.2348,
                                '2024-05': 105.2855,
                                '2024-06': 102.7872,
                                '2024-07': 114.0431,
                                '2024-08': 112.2699,
                                '2024-09': 113.2117,
                                '2024-10': 110.2691,
                                '2024-11': 122.475,
                                '2024-12': 112.5666,
                                '2025-01': 115.7125,
                                '2025-02': 109.2156,
                                '2025-03': 102.4738,
                                '2025-04': 98.1228,
                                '2025-05': 103.2578,
                                '2025-06': 107.4915,
                                '2025-07': 108.4652,
                                '2025-08': 116.0975,
                                '2025-09': 117.3138,
                                '2025-10': 116.297,
                                '2025-11': 119.3278,
                                '2025-12': 119.1977,
                                '2026-01': 125.9917,
                                '2026-02': 128.6399,
                                '2026-03': 123.4888,
                                '2026-04': 136.1943,
                                '2026-05': 137.744,
                                '2026-06': 147.7756,
                                '2026-07': 144.9359,
                                '2026-08': 143.9993,
                                '2026-09': 136.04,
                                '2026-10': 140.29,
                                '2026-11': 137.84},
                    'entry': {'2022': 87.1854,
                              '2023': 95.2833,
                              '2024': 101.9874,
                              '2025': 109.134,
                              '2026': 147.0084},
                    'exit': {'2022': 94.6847,
                             '2023': 102.7872,
                             '2024': 107.4915,
                             '2025': 147.7756,
                             '2026': None},
                    'latest': 136.272,
                    'latest_date': '2026-12-09'},
            '^IRX': {'monthly': {'2021-06': 0.04,
                                 '2021-07': 0.04,
                                 '2021-08': 0.04,
                                 '2021-09': 0.028,
                                 '2021-10': 0.048,
                                 '2021-11': 0.048,
                                 '2021-12': 0.033,
                                 '2022-01': 0.173,
                                 '2022-02': 0.288,
                                 '2022-03': 0.493,
                                 '2022-04': 0.808,
                                 '2022-05': 1.03,
                                 '2022-06': 1.6,
                                 '2022-07': 2.298,
                                 '2022-08': 2.86,
                                 '2022-09': 3.18,
                                 '2022-10': 3.975,
                                 '2022-11': 4.253,
                                 '2022-12': 4.26,
                                 '2023-01': 4.57,
                                 '2023-02': 4.71,
                                 '2023-03': 4.585,
                                 '2023-04': 4.923,
                                 '2023-05': 5.248,
                                 '2023-06': 5.153,
                                 '2023-07': 5.248,
                                 '2023-08': 5.298,
                                 '2023-09': 5.3,
                                 '2023-10': 5.32,
                                 '2023-11': 5.238,
                                 '2023-12': 5.18,
                                 '2024-01': 5.188,
                                 '2024-02': 5.223,
                                 '2024-03': 5.203,
                                 '2024-04': 5.245,
                                 '2024-05': 5.245,
                                 '2024-06': 5.213,
                                 '2024-07': 5.135,
                                 '2024-08': 4.968,
                                 '2024-09': 4.498,
                                 '2024-10': 4.432,
                                 '2024-11': 4.373,
                                 '2024-12': 4.208,
                                 '2025-01': 4.188,
                                 '2025-02': 4.193,
                                 '2025-03': 4.193,
                                 '2025-04': 4.19,
                                 '2025-05': 4.232,
                                 '2025-06': 4.19,
                                 '2025-07': 4.235,
                                 '2025-08': 4.043,
                                 '2025-09': 3.845,
                                 '2025-10': 3.718,
                                 '2025-11': 3.697,
                                 '2025-12': 3.547,
                                 '2026-01': 3.572,
                                 '2026-02': 3.578,
                                 '2026-03': 3.6,
                                 '2026-04': 3.585,
                                 '2026-05': 3.588,
                                 '2026-06': 3.732,
                                 '2026-07': 3.682,
                                 '2026-08': 3.732,
                                 '2026-09': 4.03,
                                 '2026-10': 3.973,
                                 '2026-11': 4.147},
                     'entry': {'2022': 1.603, '2023': 5.145, '2024': 5.218, '2025': 4.225, '2026': 3.7},
                     'exit': {'2022': 5.153, '2023': 5.213, '2024': 4.19, '2025': 3.732, '2026': None},
                     'latest': 4.243,
                     'latest_date': '2026-12-09'}}}
# END BENCHMARKS


# ============================================================================
# 2. HELPERS
# ============================================================================
def safe_divide(numerator, denominator, positive_denominator=False):
    """Divide two columns, leaving impossible cases missing instead of 0 or infinity.

    Same rule as the Chapter 3 notebook: the denominator must be non-zero (or
    positive when `positive_denominator=True`) and both inputs must be known.
    """
    valid = numerator.notna() & denominator.notna()
    valid &= denominator.gt(0) if positive_denominator else denominator.ne(0)
    result = numerator.where(valid) / denominator.where(valid)
    return result.replace([np.inf, -np.inf], np.nan)


def is_prior_year(df, newer, older, min_days, max_days):
    """True when the `older` fiscal period is the year right before the `newer` one.

    Chapter 3 accepts 330-400 days between fiscal year-ends; Chapters 5 and 6 accept
    350-380 days. Both also require the fiscal-year label to increase by exactly 1.
    """
    days = (df["fiscal_period_end" + newer] - df["fiscal_period_end" + older]).dt.days
    one_year = (df["fiscal_year" + newer] - df["fiscal_year" + older]).eq(1)
    return days.between(min_days, max_days) & one_year


def indicator(test, valid):
    """1 if a test passes, 0 if it fails, missing if its inputs are unknown (Chapter 6)."""
    return pd.Series(np.where(valid, test.astype(float), np.nan), index=test.index)


def column_or_missing(d, name):
    """A column from the file, or an all-missing column when the file doesn't have it."""
    return d[name] if name in d.columns else pd.Series(np.nan, index=d.index)


def short_term_debt(d):
    """Short-term debt including leases, rebuilt from total debt only when it is missing
    (the Chapter 3 notebook's rule for SNOA; reused for TEV checks and Greenblatt's ROC)."""
    current_debt = d["current_debt_and_capital_lease_obligation"]
    residual = d["total_debt"] - d["long_term_debt_and_capital_lease_obligation"]
    rebuild = current_debt.isna() & residual.ge(-d["total_assets"].abs() * 1e-9)
    return current_debt.mask(rebuild, residual.clip(lower=0))


# ============================================================================
# 3. COURSE MEASURES: one function per chapter, ported from the class notebooks
# ============================================================================
def share_units_check(d):
    """Firm-level check, done once on today's data: statement shares x today's price must be
    within 0.5-2x of today's market cap. A mismatch means the share count is in different
    units (e.g. an ADR), so every market value built from it is left missing."""
    shares = column_or_missing(d, "shares_todays_basis").fillna(d["ordinary_shares_number"]) \
        if "shares_todays_basis" in d.columns else d["ordinary_shares_number"]
    ratio = safe_divide(shares * d["current_share_price"], d["current_market_cap"], True)
    d["share_units_ok"] = ~(ratio.notna() & ~ratio.between(0.5, 2.0))
    return d


def add_market_equity(d):
    """Market value of equity at the fiscal year-end (Chapters 2 and 4).

    Year-end shares x year-end closing price, so the price matches the balance sheet's
    date. Shares are on today's split basis, the same basis as Yahoo's closing prices.
    """
    shares = d["shares_todays_basis"] if "shares_todays_basis" in d.columns \
        else d["ordinary_shares_number"]
    units_ok = d["share_units_ok"] if "share_units_ok" in d.columns else pd.Series(True, index=d.index)
    d["market_equity"] = (shares * d["fiscal_period_end_close"]).where(units_ok)
    return d


def add_chapter2(d):
    """Chapter 2: gross profitability (GPA) and book-to-market (B/M)."""
    d["GPA"] = safe_divide(d["gross_profit"], d["total_assets"], True)
    d["BM"] = safe_divide(d["stockholders_equity"], d["market_equity"], True)
    return d


def add_chapter3_accruals(d):
    """Chapter 3: scaled total accruals (STA) and scaled net operating assets (SNOA).

    STA  = (net income - cash flow from operations) / total assets
    SNOA = (operating assets - operating liabilities) / total assets, where
      operating assets      = total assets - cash
      operating liabilities = total assets - short-term debt - long-term debt
                              - minority interest - preferred stock - common equity
    Input preparation follows the Chapter 3 notebook exactly.
    """
    assets_ok = d["total_assets"].gt(0)
    d["STA"] = safe_divide(d["net_income"] - d["operating_cash_flow"], d["total_assets"], True)
    d["STA_reason"] = np.select(
        [~assets_ok, d["STA"].isna()],
        ["Total assets missing or not positive", "Missing net income or operating cash flow"],
        default="")

    current_debt = short_term_debt(d)

    # Minority interest: reported value, else the balance-sheet identity (within 0.01%).
    minority = d["minority_interest"]
    identity_gap = (d["total_assets"] - d["total_liabilities_net_minority_interest"]
                    - d["stockholders_equity"])
    tolerance = d["total_assets"].abs() * 1e-4
    rebuild_minority = minority.isna() & identity_gap.ge(-tolerance)
    minority = minority.mask(rebuild_minority, identity_gap.where(identity_gap.abs().gt(tolerance), 0.0))

    # Preferred stock: zero only when it is structurally absent (core equity lines known).
    preferred = d["preferred_stock"]
    absent = preferred.isna() & d[["total_assets", "common_stock_equity",
                                   "stockholders_equity"]].notna().all(axis=1)
    preferred = preferred.mask(absent, 0.0)

    d["operating_assets"] = d["total_assets"] - d["cash_and_cash_equivalents"]
    d["operating_liabilities"] = (d["total_assets"] - current_debt
                                  - d["long_term_debt_and_capital_lease_obligation"]
                                  - minority - preferred - d["common_stock_equity"])
    snoa_inputs_ok = pd.concat([d["cash_and_cash_equivalents"], current_debt,
                                d["long_term_debt_and_capital_lease_obligation"],
                                minority, preferred, d["common_stock_equity"]],
                               axis=1).notna().all(axis=1)
    d["SNOA"] = safe_divide(d["operating_assets"] - d["operating_liabilities"],
                            d["total_assets"].where(snoa_inputs_ok), True)
    d["SNOA_reason"] = np.select(
        [~assets_ok, ~snoa_inputs_ok],
        ["Total assets missing or not positive", "Missing debt, minority interest or equity input"],
        default="")
    return d


def add_chapter3_beneish(d):
    """Chapter 3 extension: Beneish (1999) eight-variable PROBM and PMAN = N(PROBM).

    Requires the immediately preceding fiscal year (330-400 days earlier) and all eight
    indices. TATA uses the course's balance-sheet accrual formula. A labelled cash-flow
    version (Beneish, Lee and Nichols 2013) is also computed because Yahoo often leaves
    taxes payable blank.
    """
    p = "_prev"
    rev, rev_p = d["total_revenue"], d["total_revenue" + p]
    margin = safe_divide(rev - d["cost_of_revenue"], rev, True)
    margin_p = safe_divide(rev_p - d["cost_of_revenue" + p], rev_p, True)
    quality = 1 - safe_divide(d["current_assets"] + d["net_property_plant_equipment"],
                              d["total_assets"], True)
    quality_p = 1 - safe_divide(d["current_assets" + p] + d["net_property_plant_equipment" + p],
                                d["total_assets" + p], True)
    dep_rate = safe_divide(d["depreciation_and_amortization"],
                           d["depreciation_and_amortization"] + d["net_property_plant_equipment"], True)
    dep_rate_p = safe_divide(d["depreciation_and_amortization" + p],
                             d["depreciation_and_amortization" + p]
                             + d["net_property_plant_equipment" + p], True)
    leverage = safe_divide(d["long_term_debt"] + d["current_liabilities"], d["total_assets"], True)
    leverage_p = safe_divide(d["long_term_debt" + p] + d["current_liabilities" + p],
                             d["total_assets" + p], True)

    d["DSRI"] = safe_divide(safe_divide(d["accounts_receivable"], rev, True),
                            safe_divide(d["accounts_receivable" + p], rev_p, True))
    d["GMI"] = safe_divide(margin_p, margin)
    d["AQI"] = safe_divide(quality, quality_p)
    d["SGI"] = safe_divide(rev, rev_p, True)
    d["DEPI"] = safe_divide(dep_rate_p, dep_rate)
    d["SGAI"] = safe_divide(safe_divide(d["selling_general_and_administration"], rev, True),
                            safe_divide(d["selling_general_and_administration" + p], rev_p, True))
    d["LVGI"] = safe_divide(leverage, leverage_p)
    accruals = ((d["current_assets"] - d["current_assets" + p])
                - (d["cash_and_cash_equivalents"] - d["cash_and_cash_equivalents" + p])
                - ((d["current_liabilities"] - d["current_liabilities" + p])
                   - (d["current_debt"] - d["current_debt" + p])
                   - (d["taxes_payable"] - d["taxes_payable" + p]))
                - d["depreciation_and_amortization"])
    d["TATA"] = safe_divide(accruals, d["total_assets"], True)
    d["TATA_CF"] = safe_divide(d["net_income_continuing_operations"] - d["operating_cash_flow"],
                               d["total_assets"], True)

    applicable = is_prior_year(d, "", p, 330, 400) & d["sector"].ne("Financial Services")
    others = ["DSRI", "GMI", "AQI", "SGI", "DEPI", "SGAI", "LVGI"]
    for suffix, tata in [("", "TATA"), ("_CF", "TATA_CF")]:
        eligible = applicable & d[others + [tata]].notna().all(axis=1)
        probm = (-4.84 + 0.920 * d["DSRI"] + 0.528 * d["GMI"] + 0.404 * d["AQI"]
                 + 0.892 * d["SGI"] + 0.115 * d["DEPI"] - 0.172 * d["SGAI"]
                 + 4.679 * d[tata] - 0.327 * d["LVGI"])
        d["PROBM" + suffix] = probm.where(eligible)
        d["PMAN" + suffix] = d["PROBM" + suffix].map(
            lambda v: NORMAL.cdf(v) if pd.notna(v) else np.nan)
    d["PMAN_reason"] = np.select(
        [d["sector"].eq("Financial Services"), ~is_prior_year(d, "", p, 330, 400),
         d["PROBM"].isna()],
        ["Not applicable to financial companies", "No valid preceding fiscal year",
         "Missing Beneish input (often taxes payable)"], default="")
    return d


def add_chapter4_altman(d):
    """Chapter 4: Altman Z-score, course formula.

    Z = 0.012 X1 + 0.014 X2 + 0.033 X3 + 0.006 X4 + 0.999 X5, with X1-X4 in percentage
    points (as the Chapter 4 notebook specifies) and X5 as a ratio:
      X1 = working capital / TA       X2 = retained earnings / TA
      X3 = EBIT / TA                  X4 = market equity / book total liabilities
      X5 = sales / TA
    Working capital falls back to current assets - current liabilities. Yahoo's total
    liabilities field is blank, so the notebook's net-of-minority total is used.
    """
    working_capital = d["working_capital"].fillna(d["current_assets"] - d["current_liabilities"])
    liabilities = d["total_liabilities"].fillna(d["total_liabilities_net_minority_interest"])
    inputs = pd.concat([working_capital, d["retained_earnings"], d["ebit"], d["market_equity"],
                        liabilities, d["total_revenue"], d["total_assets"]], axis=1)
    eligible = inputs.notna().all(axis=1) & d["total_assets"].gt(0) & liabilities.gt(0)
    assets = d["total_assets"].where(eligible)
    d["X1"] = working_capital / assets
    d["X2"] = d["retained_earnings"] / assets
    d["X3"] = d["ebit"] / assets
    d["X4"] = d["market_equity"] / liabilities.where(eligible)
    d["X5"] = d["total_revenue"] / assets
    d["Altman_Z"] = (0.012 * (100 * d["X1"]) + 0.014 * (100 * d["X2"]) + 0.033 * (100 * d["X3"])
                     + 0.006 * (100 * d["X4"]) + 0.999 * d["X5"])
    d["Altman_zone"] = np.select(
        [d["Altman_Z"].lt(ALTMAN_DISTRESS), d["Altman_Z"].lt(ALTMAN_ORIGINAL),
         d["Altman_Z"].ge(ALTMAN_ORIGINAL)],
        ["Below 1.81 (distress)", "Between 1.81 and 2.675", "At or above 2.675"], default="")
    return d


def add_chapter5_franchise(d):
    """Chapter 5: CFOA, margin growth, margin stability, gross profitability and ROC.

    Uses the latest four fiscal years, which must be consecutive (350-380 days apart).
      CFOA              = sum of 4 years of free cash flow / latest total assets
      Gross margin      = (revenue - cost of revenue) / revenue
      Margin growth     = (latest GM / first GM) ** (1/3) - 1  (needs positive GM all 4 years)
      Margin stability  = mean GM / sample standard deviation of GM
    """
    history_ok = pd.Series(True, index=d.index)
    for newer, older in zip(YEARS[:-1], YEARS[1:]):
        history_ok &= is_prior_year(d, newer, older, 350, 380)

    fcf = d[["free_cash_flow" + y for y in YEARS]]
    cfoa_ok = history_ok & fcf.notna().all(axis=1) & d["total_assets"].gt(0)
    d["CFOA"] = (fcf.sum(axis=1) / d["total_assets"]).where(cfoa_ok)

    margins = pd.concat([safe_divide(d["total_revenue" + y] - d["cost_of_revenue" + y],
                                     d["total_revenue" + y], True) for y in YEARS], axis=1)
    margin_ok = history_ok & margins.notna().all(axis=1)
    growth_ok = margin_ok & margins.gt(0).all(axis=1)
    first, last = margins.iloc[:, -1], margins.iloc[:, 0]        # oldest, latest
    d["Margin_Growth"] = ((last / first.where(growth_ok)) ** (1 / 3) - 1).where(growth_ok)
    spread = margins.std(axis=1, ddof=1)
    stable_ok = margin_ok & spread.gt(0) & margins.nunique(axis=1).gt(1)
    d["Margin_Stability"] = (margins.mean(axis=1) / spread.where(stable_ok)).where(stable_ok)
    d["Gross_Margin"] = margins.iloc[:, 0]

    d["Gross_Profitability"] = safe_divide(d["total_revenue"] - d["cost_of_revenue"],
                                           d["total_assets"], True)
    capital = d["total_debt"] + d["stockholders_equity"] - d["cash_and_cash_equivalents"]
    d["ROC_PreTax"] = safe_divide(d["ebit"], capital, True)
    tax_ok = d["tax_rate_for_calcs"].between(0, 1)
    d["ROC_AfterTax"] = safe_divide(d["ebit"] * (1 - d["tax_rate_for_calcs"]),
                                    capital, True).where(tax_ok)
    return d


def add_chapter6_fscore(d):
    """Chapter 6: classroom Piotroski F-score (nine 0/1 signals; complete scores only).

    ROA and CFO use beginning-of-year assets; leverage = long-term debt / ending
    assets; liquidity = current assets / current liabilities; margin = gross margin;
    turnover = sales / beginning assets. Changes compare the latest year with the year
    before (350-380 days apart). Equity uses net common-stock issuance.
    """
    def ratio(numerator, denominator):
        return numerator.where(np.isfinite(numerator)) / \
            denominator.where(np.isfinite(denominator) & denominator.gt(0))

    pair0 = is_prior_year(d, "", "_prev", 350, 380)          # latest vs prior year
    pair1 = is_prior_year(d, "_prev", "_prev2", 350, 380)    # prior year vs the one before
    begin0 = d["total_assets_prev"].where(pair0)             # beginning assets, latest year
    begin1 = d["total_assets_prev2"].where(pair1)            # beginning assets, prior year

    roa0 = ratio(d["net_income"], begin0)
    roa1 = ratio(d["net_income_prev"], begin1)
    cfo0 = ratio(d["operating_cash_flow"], begin0)
    lev0 = ratio(d["long_term_debt"].where(d["long_term_debt"].ge(0)), d["total_assets"])
    lev1 = ratio(d["long_term_debt_prev"].where(d["long_term_debt_prev"].ge(0)), d["total_assets_prev"])
    liq0 = ratio(d["current_assets"].where(d["current_assets"].ge(0)), d["current_liabilities"])
    liq1 = ratio(d["current_assets_prev"].where(d["current_assets_prev"].ge(0)),
                 d["current_liabilities_prev"])
    gm0 = ratio(d["total_revenue"] - d["cost_of_revenue"], d["total_revenue"])
    gm1 = ratio(d["total_revenue_prev"] - d["cost_of_revenue_prev"], d["total_revenue_prev"])
    turn0 = ratio(d["total_revenue"].where(d["total_revenue"].ge(0)), begin0)
    turn1 = ratio(d["total_revenue_prev"].where(d["total_revenue_prev"].ge(0)), begin1)

    d["ROA"], d["CFO_to_assets"] = roa0, cfo0
    d["dROA"] = roa0 - roa1.where(pair0)
    d["dLeverage"] = lev0 - lev1.where(pair0)
    d["dLiquidity"] = liq0 - liq1.where(pair0)
    d["dGrossMargin"] = gm0 - gm1.where(pair0)
    d["dTurnover"] = turn0 - turn1.where(pair0)

    # Net common-stock issuance; fallback = gross issuance + signed repurchases (labelled).
    issuance = d["net_common_stock_issuance"]
    fallback = issuance.isna() & d["issuance_of_capital_stock"].ge(0) & \
        d["repurchase_of_capital_stock"].le(0)
    d["net_issuance"] = issuance.mask(
        fallback, d["issuance_of_capital_stock"] + d["repurchase_of_capital_stock"])

    known = np.isfinite
    d["F_ROA"] = indicator(roa0.gt(0), known(roa0))
    d["F_CFO"] = indicator(cfo0.gt(0), known(cfo0))
    d["F_DROA"] = indicator(d["dROA"].gt(0), known(d["dROA"]))
    d["F_ACCRUAL"] = indicator(cfo0.gt(roa0), known(cfo0) & known(roa0))
    d["F_DLEV"] = indicator(d["dLeverage"].lt(0), known(d["dLeverage"]))
    d["F_DLIQ"] = indicator(d["dLiquidity"].gt(0), known(d["dLiquidity"]))
    d["F_EQ"] = indicator(d["net_issuance"].le(0), d["net_issuance"].notna())
    d["F_DGM"] = indicator(d["dGrossMargin"].gt(0), known(d["dGrossMargin"]))
    d["F_DAT"] = indicator(d["dTurnover"].gt(0), known(d["dTurnover"]))

    signals = d[F_SIGNALS]
    d["F_Score"] = signals.sum(axis=1, min_count=9)       # complete scores only
    d["F_Score_low"] = signals.sum(axis=1, min_count=0)   # if every unknown signal failed
    d["F_Score_high"] = d["F_Score_low"] + 9 - signals.count(axis=1)
    return d


def add_chapter7_yields(d):
    """Chapter 7: the four valuation yields, exactly as the Chapter 7 notebook computes them.

    Earnings yield    = net income / market cap
    TEV               = market cap + current debt & leases + long-term debt & leases - cash
                        (a missing debt component leaves TEV missing: missing is not zero)
    Enterprise yield  = EBIT / TEV
    FCF yield         = (cash from operations - |capital expenditure|) / TEV
    Gross profit yield = (revenue - cost of revenue) / TEV
    Only positive market caps and TEVs are used as denominators. Book yield (B/M, Ch 2)
    is added as a fifth price ratio for the horse race.
    """
    cap = d["current_market_cap"].where(d["current_market_cap"] > 0)
    d["Earnings_Yield"] = d["net_income"] / cap
    d["Total_Debt"] = (d["current_debt_and_capital_lease_obligation"]
                       + d["long_term_debt_and_capital_lease_obligation"])
    d["TEV"] = cap + d["Total_Debt"] - d["cash_and_cash_equivalents"]
    tev = d["TEV"].where(d["TEV"] > 0)
    d["Enterprise_Yield"] = d["ebit"] / tev
    d["CapEx_Spending"] = d["capital_expenditure"].abs()
    d["FCF"] = d["operating_cash_flow"] - d["CapEx_Spending"]
    d["FCF_Yield"] = d["FCF"] / tev
    d["Gross_Profit_Amount"] = d["total_revenue"] - d["cost_of_revenue"]
    d["Gross_Profits_Yield"] = d["Gross_Profit_Amount"] / tev
    d["Book_Yield"] = safe_divide(d["stockholders_equity"], cap, True)
    return d


def add_chapter8_normalized(d):
    """Chapter 8: normalized earning power = the through-time average of EBIT over the last
    n consecutive fiscal years (n = 1 to 4), divided by TEV. n = 1 is the plain enterprise
    yield; larger n smooths out one unusually good or bad year."""
    tev = d["TEV"].where(d["TEV"] > 0)
    consecutive = pd.Series(True, index=d.index)
    for n in range(1, 5):
        if n > 1:
            consecutive &= is_prior_year(d, YEARS[n - 2], YEARS[n - 1], 350, 380)
        ebits = d[["ebit" + y for y in YEARS[:n]]]
        average = ebits.mean(axis=1).where(consecutive & ebits.notna().all(axis=1))
        d[f"Normalized_EBIT_{n}y"] = average
        d[f"Normalized_Yield_{n}y"] = average / tev
    return d


def add_chapter9_signals(d):
    """Chapter 9 (Class 8): four smart-money signals.

    Share actions: change in shares outstanding over the latest fiscal year (class example:
      (230,350 - 238,615) / 238,615 = -3.5%); a fall suggests net buybacks.
    Insider trades: non-routine (open-market) purchases minus sales over the last 6 months.
    Activism: Schedule 13D filings (5%+ holders who may seek change) in the last 12 months.
      Not collected in this data (SEC EDGAR requires a personal email), so it stays missing.
    Short selling: shares short / shares outstanding, and days to cover (Yahoo's short ratio).
    """
    basis = "shares_todays_basis" if "shares_todays_basis" in d.columns else "ordinary_shares_number"
    shares, shares_prev = d[basis], d[basis + "_prev"]          # both on today's split basis
    consecutive = is_prior_year(d, "", "_prev", 350, 380)
    change = safe_divide(shares - shares_prev, shares_prev, True).where(consecutive)
    # A fall of more than half in one year is a share consolidation or reorganization that
    # Yahoo's split history missed, not a buyback: left missing rather than misread.
    d["Share_Change"] = change.mask(change.lt(-0.5))
    buys, sells = column_or_missing(d, "insider_buy_value_6m"), column_or_missing(d, "insider_sell_value_6m")
    d["Insider_Net_Value"] = buys - sells
    d["Insider_Net_Buyer"] = indicator(d["Insider_Net_Value"].gt(0), d["Insider_Net_Value"].notna())
    d["Activist_13D"] = column_or_missing(d, "activist_13d_12m")
    d["Short_Percent"] = safe_divide(column_or_missing(d, "current_shares_short"),
                                     column_or_missing(d, "current_shares_outstanding"), True)
    d["Days_To_Cover"] = column_or_missing(d, "current_short_ratio")
    return d


def add_chapter11_magic_formula(d):
    """Chapter 11: Greenblatt's Magic Formula inputs.

    Return on capital = EBIT / (net working capital + net fixed assets), where net working
    capital = current assets - cash - (current liabilities - short-term debt), as Greenblatt
    defines it. Earnings yield = EBIT / TEV, the Chapter 7 enterprise yield.
    """
    working_capital = (d["current_assets"] - d["cash_and_cash_equivalents"]
                       - (d["current_liabilities"] - short_term_debt(d)))
    d["MF_Capital"] = working_capital + d["net_property_plant_equipment"]
    d["MF_ROC"] = safe_divide(d["ebit"], d["MF_Capital"], True)
    return d


def compute_measures(raw):
    """Run every chapter's calculations on the company file (one row per company)."""
    d = raw.copy()
    for y in YEARS:
        d["fiscal_period_end" + y] = pd.to_datetime(d["fiscal_period_end" + y], errors="coerce")
    for step in (add_market_equity, add_chapter2, add_chapter3_accruals, add_chapter3_beneish,
                 add_chapter4_altman, add_chapter5_franchise, add_chapter6_fscore,
                 add_chapter7_yields, add_chapter8_normalized, add_chapter9_signals,
                 add_chapter11_magic_formula):
        d = step(d).copy()   # copy() packs the new columns together (keeps pandas fast)
    return d


# ============================================================================
# 4. POINT IN TIME (Chapter 10): the file as an investor could have seen it each July
# ============================================================================
def year_fields(columns):
    """Columns that hold one fiscal year's value (they have _prev, _prev2... versions)."""
    columns = set(columns)
    return sorted(c for c in columns if f"{c}_prev" in columns)


def statement_index_at(raw, year):
    """For each company, which stored statement (0 = latest) was the newest one usable on
    July 1 of `year`: fiscal period end + 6 calendar months strictly before July 1
    (CHAPTER10_DATA.md). Never falls back to an older statement with better data."""
    cutoff = pd.Timestamp(year, 7, 1)
    k = pd.Series(np.nan, index=raw.index)
    for i in reversed(range(len(YEARS))):
        ends = pd.to_datetime(raw["fiscal_period_end" + YEARS[i]], errors="coerce")
        k = k.mask((ends + pd.DateOffset(months=LAG_MONTHS)).lt(cutoff), i)
    return k


def as_of(raw, year):
    """The company file on July 1 of `year`: each firm's statements shifted so the newest
    usable one counts as 'latest', with prices and market cap from the formation date."""
    fields = year_fields(raw.columns)
    shifted = [f + y for y in YEARS for f in fields]
    k = statement_index_at(raw, year)
    parts = []
    for shift in sorted(k.dropna().unique().astype(int)):
        rows = raw[k.eq(shift)]
        moved = {f + YEARS[i]: (rows[f + YEARS[i + shift]].to_numpy() if i + shift < len(YEARS)
                                else np.nan) for i in range(len(YEARS)) for f in fields}
        parts.append(pd.concat([rows.drop(columns=shifted),
                                pd.DataFrame(moved, index=rows.index)], axis=1))
    if not parts:
        return raw.iloc[0:0].copy()
    out = pd.concat(parts).sort_index()

    # Market data on the formation date: price and market cap at the entry close.
    shares = out["shares_todays_basis"] if "shares_todays_basis" in out.columns \
        else out["ordinary_shares_number"]
    entry_close = out[f"entry_close_{year}"]
    entry = out[f"entry_adj_close_{year}"]
    # The live year has no June exit yet: it is valued at the latest close in the file.
    exit_ = out["latest_adj_close"] if year == LIVE_YEAR else out[f"exit_adj_close_{year}"]
    ends = pd.to_datetime(out["fiscal_period_end"], errors="coerce")
    age = (pd.Timestamp(year, 7, 1) - ends).dt.days
    extra = {
        "statement_shift": k.reindex(out.index), "statement_age_days": age,
        "stale_statement": age.gt(STALE_DAYS), "current_share_price": entry_close,
        "current_market_cap": (shares * entry_close).where(out["share_units_ok"]),
        "stock_return": (exit_ / entry - 1).where(entry.gt(0) & exit_.gt(0)),
        "formation_year": year,
        # A company that wasn't trading on the formation date couldn't have been bought.
        "exclusion_reason": out["exclusion_reason"].mask(
            out["exclusion_reason"].isna() & entry.isna(), "Not yet trading on the formation date"),
    }
    extra.update({c: np.nan for c in NO_HISTORY if c in out.columns})   # no history: unknown
    return pd.concat([out.drop(columns=[c for c in extra if c in out.columns]),
                      pd.DataFrame(extra, index=out.index)], axis=1)


# ============================================================================
# 5. THE SCREENS: one function turns the sidebar settings into SELL / BUY lists
# ============================================================================
TATA_OPTIONS = ["Course formula; cash-flow TATA only where inputs are missing",
                "Course formula only (balance-sheet TATA)"]
BUY_RANKINGS = ["Quantitative Value: cheapest first, then best quality",
                "Magic Formula: return on capital + EBIT/TEV",
                "Cheapest first (value composite only)"]
SELL_FLAGS = {"flag_STA": "Accruals (STA)", "flag_SNOA": "Bloated NOA (SNOA)",
              "flag_PMAN": "Beneish manipulation", "flag_Z": "Altman distress",
              "flag_SHORT": "Crowded short"}
FLAG_INPUTS = {"flag_STA": "STA_basis", "flag_SNOA": "SNOA_basis", "flag_PMAN": "PROBM_used",
               "flag_Z": "Altman_Z", "flag_SHORT": "Short_Percent"}
QUALITY_PARTS = {"GPA": "Gross profitability (Ch 2)", "CFOA": "Cash flow on assets (Ch 5)",
                 "Max_Margin": "Max-Margin (Ch 5)", "F_Score": "Piotroski F-score (Ch 6)"}
SIGNALS = {"signal_buyback": "Buying back shares", "signal_insider": "Insiders buying",
           "signal_activist": "Activist on the register"}


def sector_demean(frame, column):
    """Value minus its sector's mean (Chapters 3 and 4: 'compare with broad peers').
    A sector mean is used only when the sector has at least 3 valid values."""
    groups = frame.groupby("sector")[column]
    enough = groups.transform("count").ge(MIN_SECTOR_FIRMS)
    return (frame[column] - groups.transform("mean")).where(frame[column].notna() & enough)


def course_rank_sum(frame, columns):
    """Course ranking (Chapters 2, 3 and 8): rank each measure (1 = highest, ties share the
    lowest rank) among firms that have all of them, add the ranks, then rank the sum."""
    complete = frame[columns].notna().all(axis=1)
    ranks = frame.loc[complete, columns].rank(ascending=False, method="min")
    return ranks.sum(axis=1).rank(method="min").reindex(frame.index)


def percentile(series):
    """Percentile rank from 0 to 100 within the companies currently screened."""
    return series.rank(pct=True) * 100


def chosen_yields(s):
    """The yield columns behind the value composite, with the normalization length."""
    return [f"Normalized_Yield_{s['norm_years']}y" if y == "Normalized_Yield" else y
            for y in s["yields"]]


def coverage(frame, column):
    return frame[column].notna().mean() if len(frame) and column in frame else 0.0


def run_screen(m, s, backtest=False):
    """Apply one set of settings `s` (a dict of sidebar values) to every company in `m`.

    The same function runs on today's data and on each July's point-in-time data. In a
    backtest, a step whose data did not exist yet (fewer than 25% of companies have it) is
    skipped for that year and listed in `skipped`, instead of silently emptying the list.
    """
    skipped = []
    in_scope = (m["exclusion_reason"].isna() & m["sector"].isin(s["sectors"])
                & m["current_market_cap"].between(s["cap_range"][0] * 1e9, s["cap_range"][1] * 1e9))
    u = m[in_scope].copy()

    # ---- SELL: five red flags --------------------------------------------------------
    sector_relative = s["benchmark"] == "Sector-relative"
    for col in ("STA", "SNOA"):
        u[col + "_basis"] = sector_demean(u, col) if sector_relative else u[col]
        u[col + "_pct"] = percentile(u[col + "_basis"])
        u["flag_" + col] = u[col + "_pct"].ge(s[col.lower() + "_pct"])
    u["PROBM_used"] = u["PROBM"]
    if s["tata_version"] == TATA_OPTIONS[0]:
        u["PROBM_used"] = u["PROBM"].fillna(u["PROBM_CF"])   # labelled fallback, not a zero
    u["flag_PMAN"] = u["PROBM_used"].gt(s["beneish_cut"])
    u["flag_Z"] = u["Altman_Z"].lt(s["altman_cut"])
    u["flag_SHORT"] = u["Short_Percent"].ge(s["short_pct"] / 100)
    u["red_flags"] = u[list(SELL_FLAGS)].sum(axis=1)
    u["flags_assessable"] = u[list(FLAG_INPUTS.values())].notna().sum(axis=1)
    needed = s["flags_needed"]
    if backtest:   # scale "N of 5" to the flags that had data on that date
        usable = [f for f, column in FLAG_INPUTS.items() if coverage(u, column) >= COVERAGE_MIN]
        if len(usable) < len(SELL_FLAGS):
            needed = max(1, round(s["flags_needed"] * len(usable) / len(SELL_FLAGS)))
            missing = [SELL_FLAGS[f] for f in SELL_FLAGS if f not in usable]
            skipped.append(f"SELL flags without data yet: {', '.join(missing)}; SELL needed {needed} of the "
                           f"{len(usable)} flags available (instead of {s['flags_needed']} of 5)")
    u["SELL"] = u["red_flags"].ge(needed)
    u["accrual_rank"] = course_rank_sum(u, ["STA_basis", "SNOA_basis"])
    sell = u[u["SELL"]].sort_values(["red_flags", "accrual_rank"], ascending=[False, True],
                                    na_position="last")

    # ---- BUY step 0: consistency guard ------------------------------------------------
    pool_mask = ~u["SELL"] if s["buy_guard"] else pd.Series(True, index=u.index)
    pool = u[pool_mask].copy()

    # ---- BUY step 1: cheap (Chapters 7-8 composite) -----------------------------------
    yields = chosen_yields(s)
    if backtest:
        missing = [y for y in yields if coverage(pool, y) < COVERAGE_MIN]
        skipped += [f"{YIELDS[y.rsplit('_', 1)[0]] if y.startswith('Normalized') else YIELDS[y]} "
                    "(not enough history yet)" for y in missing]
        yields = [y for y in yields if y not in missing]
    pool["value_rank"] = course_rank_sum(pool, yields) if yields else np.nan
    ranked = pool["value_rank"].notna().sum()
    pool["value_pct"] = 100 * (1 - (pool["value_rank"] - 1) / max(ranked, 1))   # 100 = cheapest
    cheap = pool["value_rank"].le(math.ceil(ranked * s["cheap_pct"] / 100))

    # ---- BUY step 2: durable (Chapters 2, 5 and 6) ------------------------------------
    pool["CFOA_pct"] = percentile(pool["CFOA"])
    growth_pct, stability_pct = percentile(pool["Margin_Growth"]), percentile(pool["Margin_Stability"])
    pool["Max_Margin"] = pd.concat([growth_pct, stability_pct], axis=1).max(axis=1, skipna=False)
    parts = list(QUALITY_PARTS)
    if backtest:
        lacking = [p for p in parts if coverage(pool, p) < COVERAGE_MIN]
        skipped += [f"{QUALITY_PARTS[p]} in the quality score (not enough history yet)" for p in lacking]
        parts = [p for p in parts if p not in lacking]
    part_pcts = pd.concat([percentile(pool[p]) for p in parts], axis=1) if parts else pd.DataFrame(index=pool.index)
    need = max(1, math.ceil(len(parts) * 0.75))                  # at least 3 of 4 components
    pool["quality_score"] = part_pcts.mean(axis=1).where(part_pcts.notna().sum(axis=1).ge(need)) \
        if parts else np.nan
    fscore_known = not backtest or coverage(pool, "F_Score") >= COVERAGE_MIN
    if not fscore_known:
        skipped.append(f"F-score at least {s['fscore_min']} (not enough history yet)")
    strong = pool["F_Score"].ge(s["fscore_min"]) if fscore_known else pd.Series(True, index=pool.index)
    durable = strong & pool["quality_score"].ge(s["quality_floor"])

    # ---- BUY step 3: smart money (Chapter 9) ------------------------------------------
    pool["signal_buyback"] = indicator(pool["Share_Change"].le(-s["buyback_cut"] / 100),
                                       pool["Share_Change"].notna())
    pool["signal_insider"] = pool["Insider_Net_Buyer"]
    pool["signal_activist"] = indicator(pool["Activist_13D"].ge(1), pool["Activist_13D"].notna())
    pool["smart_signals"] = pool[list(SIGNALS)].sum(axis=1, min_count=1)
    # A signal with no data is not a confirmed signal, so "at least N signals" counts only the
    # signals we can see; smart_signals itself stays missing when nothing is known.
    pool["confirmed_signals"] = pool[list(SIGNALS)].eq(1).sum(axis=1)
    if backtest and s["min_signals"] > 0:
        skipped.append("Smart-money minimum (insider and activist data exist only for today)")
        smart = pd.Series(True, index=pool.index)
    else:
        smart = pool["confirmed_signals"].ge(s["min_signals"])

    # ---- BUY ranking -------------------------------------------------------------------
    if s["buy_rank"] == BUY_RANKINGS[1]:       # Greenblatt: pure Magic Formula, no other gates
        pool["mf_rank"] = course_rank_sum(pool, ["MF_ROC", "Enterprise_Yield"])
        passers = pool[pool["mf_rank"].notna()]
        buy = passers.sort_values(["mf_rank", "ticker"])
    elif s["buy_rank"] == BUY_RANKINGS[2]:
        passers = pool[cheap & durable & smart]
        buy = passers.sort_values(["value_rank", "ticker"])
    else:
        passers = pool[cheap & durable & smart & pool["quality_score"].notna()]
        buy = passers.sort_values(["quality_score", "value_rank", "ticker"],
                                  ascending=[False, True, True])
    buy = buy.head(s["buy_n"])
    for column in ["value_rank", "value_pct", "quality_score", "Max_Margin", "CFOA_pct",
                   "smart_signals", "confirmed_signals", *SIGNALS]:
        u[column] = pool[column].reindex(u.index)
    u["BUY"] = u.index.isin(buy.index)
    buy = u.loc[buy.index]

    funnel = {
        "sell": [("In scope", len(u)), ("At least 1 red flag", int(u["red_flags"].ge(1).sum())),
                 (f"At least {s['flags_needed']} red flags (SELL)", int(u["SELL"].sum()))],
        "buy": [("Not a SELL candidate" if s["buy_guard"] else "In scope", len(pool)),
                (f"Cheapest {s['cheap_pct']}%", int(cheap.sum())),
                ("Durable (complete F-score, quality score)", int((cheap & durable).sum())),
                ("Smart-money minimum", int((cheap & durable & smart).sum())),
                ("BUY list", len(buy))],
    }
    return {"u": u, "sell": sell, "buy": buy, "funnel": funnel, "skipped": skipped}


# ============================================================================
# 6. BACKTEST ENGINE (Chapter 10) AND PERFORMANCE STATISTICS (Chapter 7)
# ============================================================================
def decile_picks(frame, column, highest=True, share=0.10):
    """Chapter 10 notebook: rank firms with the ratio and a return, tie-break by ticker,
    and take the top ceil(10% x eligible firms)."""
    firms = frame.dropna(subset=[column, "stock_return"])
    firms = firms.sort_values([column, "ticker"], ascending=[not highest, True])
    return firms.head(math.ceil(len(firms) * share))


def instructor_strategies(panel):
    """The Chapter 10 notebook's four teaching strategies, per July formation year:
    1 buy the top 10% by GPA; 2 buy the top 10% by the average of GPA and STA ranks;
    3 short the top 10% by STA; 4 buy the top and short the bottom 10% by GPA (50/50)."""
    rows = {}
    for year, group in panel.groupby("formation_year"):
        s1 = decile_picks(group, "GPA")["stock_return"].mean()
        both = group.dropna(subset=["GPA", "STA", "stock_return"]).copy()
        both["combined_rank"] = (both["GPA"].rank(ascending=False, method="min")
                                 + both["STA"].rank(ascending=True, method="min")) / 2
        both = both.sort_values(["combined_rank", "ticker"])
        s2 = both.head(math.ceil(len(both) * 0.10))["stock_return"].mean()
        s3 = -decile_picks(group, "STA", highest=True)["stock_return"].mean()
        high = decile_picks(group, "GPA", highest=True)["stock_return"].mean()
        low = decile_picks(group, "GPA", highest=False)["stock_return"].mean()
        rows[year] = {"GPA long": s1, "GPA + STA long": s2, "STA short": s3,
                      "GPA long-short": 0.5 * high - 0.5 * low}
    return pd.DataFrame(rows).T


def month_columns(year, last_month=None):
    """Month-end price columns for the holding year that starts in July of `year`."""
    months = [f"m{year}_{m:02d}" for m in range(7, 13)] + [f"m{year + 1}_{m:02d}" for m in range(1, 7)]
    return [c for c in months if last_month is None or c <= last_month]


def holding_path(frame, tickers, year, columns):
    """Equal dollars in each pick at the entry close, then held (Chapter 10 buy-and-hold).
    Returns the value of $1 at each month-end of the holding year."""
    picks = frame.loc[frame["ticker"].isin(tickers)]
    if picks.empty:
        return pd.Series(1.0, index=columns)
    entry = picks[f"entry_adj_close_{year}"]
    relative = picks[columns].div(entry, axis=0)
    return relative.mean(axis=0, skipna=True)


def summarize_returns(monthly, market=None, risk_free=None):
    """Chapter 7 performance measures from monthly returns (decimals).

    CAGR = (ending / beginning) ** (1 / years) - 1; Sharpe and Sortino use excess returns
    over T-bills, annualized with sqrt(12); CAPM alpha and beta come from regressing the
    excess return on the market's excess return (alpha annualized x 12).
    """
    r = monthly.dropna()
    if r.empty:
        return {}
    rf = (risk_free.reindex(r.index).ffill().bfill() if risk_free is not None
          else pd.Series(0.0, index=r.index))     # no risk-free series given: plain returns
    wealth = (1 + r).cumprod()
    years = len(r) / 12
    excess = r - rf
    downside = np.sqrt((np.minimum(excess, 0) ** 2).mean())
    out = {
        "Growth of $1": wealth.iloc[-1],
        "CAGR": wealth.iloc[-1] ** (1 / years) - 1 if years > 0 else np.nan,
        "Volatility": r.std(ddof=1) * np.sqrt(12),
        "Sharpe": excess.mean() / excess.std(ddof=1) * np.sqrt(12) if excess.std(ddof=1) > 0 else np.nan,
        "Sortino": excess.mean() * 12 / (downside * np.sqrt(12)) if downside > 0 else np.nan,
        "Max drawdown": (wealth / wealth.cummax() - 1).min(),
        "Best month": r.max(), "Worst month": r.min(),
        "Profitable months": (r > 0).mean(), "Months": len(r),
    }
    if market is not None:
        mx = (market.reindex(r.index) - rf).dropna()
        ex = excess.reindex(mx.index)
        if len(mx) >= 12 and mx.var() > 0:
            beta = np.cov(ex, mx, ddof=1)[0, 1] / mx.var(ddof=1)
            out["CAPM beta"] = beta
            out["CAPM alpha"] = (ex.mean() - beta * mx.mean()) * 12
    return out


# ============================================================================
# 7. FUND BUILDER (Class 10 pitch): a five-stock portfolio against equal weights
# ============================================================================
def monthly_returns(frame, tickers):
    """Month-to-month returns from month-end adjusted closes, one column per ticker."""
    month_cols = sorted(c for c in frame.columns if c.startswith("m20"))
    prices = frame.set_index("ticker").loc[tickers, month_cols].T
    prices.index = pd.to_datetime([c[1:].replace("_", "-") for c in prices.index])
    return prices.pct_change(fill_method=None).iloc[1:]


def portfolio_stats(returns, weights):
    """Annualized return and volatility, maximum drawdown and largest monthly loss for fixed
    weights rebalanced monthly, over the months where every stock has a return."""
    common = returns.dropna()
    if common.empty:
        return {}, pd.Series(dtype=float)
    series = common[list(weights)] @ pd.Series(weights)
    wealth = (1 + series).cumprod()
    stats = {"Annualized return": wealth.iloc[-1] ** (12 / len(series)) - 1,
             "Annualized volatility": series.std(ddof=1) * np.sqrt(12),
             "Max drawdown": (wealth / wealth.cummax() - 1).min(),
             "Months of history": len(series)}
    return stats, wealth


# ============================================================================
# 7b. BACKTEST RUNNER (Chapter 10): benchmarks, chaining the years, the horse race
# ============================================================================
def rule_id(settings):
    """A short fingerprint of the settings, so a rule can be quoted and reproduced (Class 9)."""
    text = json.dumps(settings, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:8].upper()


def benchmark_path(symbol, year, columns):
    """$1 in a benchmark at the formation-date close, valued at each month-end (Chapter 10)."""
    series = BENCH["series"][symbol]
    entry = series["entry"].get(str(year))
    values = [series["monthly"].get(c[1:].replace("_", "-")) for c in columns]
    return pd.Series([v / entry if (v is not None and entry) else np.nan for v in values], index=columns)


def risk_free_monthly(columns):
    """T-bill yield (% a year, ^IRX) turned into a monthly rate for each month-end. A month
    without a quote uses the nearest known rate (there are none missing in the current data)."""
    irx = BENCH["series"]["^IRX"]["monthly"]
    rates = pd.Series([irx.get(c[1:].replace("_", "-")) for c in columns], index=columns, dtype=float)
    return rates.ffill().bfill() / 1200


def chain(paths):
    """Join yearly $1 paths into one wealth line and its monthly returns. Cash between the
    June exit and the July entry earns nothing, as in the instructor's data notes."""
    wealth, level = [], 1.0
    for path in paths:
        wealth.append(path * level)
        level = float(path.dropna().iloc[-1]) * level if path.notna().any() else level
    wealth = pd.concat(wealth) if wealth else pd.Series(dtype=float)
    returns = wealth.pct_change(fill_method=None)
    if len(wealth):
        returns.iloc[0] = wealth.iloc[0] - 1          # the first month starts from $1
    return wealth, returns


def run_backtest(panel, s):
    """Apply the current settings on every July formation date and hold the picks for a year.

    BUY = equal-weight long; SELL = equal-weight short (return = minus the stock return, the
    instructor's teaching model); long-short = 0.5 x BUY + 0.5 x SELL short. The universe line
    is every company in scope, equal-weighted: it shares the sample's survivorship bias, so
    the gap between a rule and the universe is the fairest single number here.
    """
    years, picks, notes = [], {}, {}
    paths = {k: [] for k in ("BUY", "SELL short", "Long-short", "Universe", "S&P 500 TR", "Small-cap ETF")}
    last_month = max(c for c in panel[LIVE_YEAR].columns if c.startswith("m20"))
    for year, m in panel.items():
        result = run_screen(m, s, backtest=True)
        u = result["u"]
        u = u[u["stock_return"].notna()]
        buy, sell = result["buy"], result["sell"]
        buy, sell = buy[buy["stock_return"].notna()], sell[sell["stock_return"].notna()]
        columns = month_columns(year, last_month)
        p_buy = holding_path(m, buy["ticker"], year, columns)
        p_sell = 2 - holding_path(m, sell["ticker"], year, columns) if len(sell) else pd.Series(1.0, index=columns)
        p_univ = holding_path(m, u["ticker"], year, columns)
        paths["BUY"].append(p_buy)
        paths["SELL short"].append(p_sell)
        paths["Long-short"].append(0.5 * p_buy + 0.5 * p_sell)
        paths["Universe"].append(p_univ)
        paths["S&P 500 TR"].append(benchmark_path("^SP500TR", year, columns))
        paths["Small-cap ETF"].append(benchmark_path("IJR", year, columns))
        live = year == LIVE_YEAR
        years.append({
            "Year": f"{year}–{str(year + 1)[2:]}" + (" (live)" if live else ""),
            "formation_year": year,
            "BUY": buy["stock_return"].mean(), "SELL short": -sell["stock_return"].mean(),
            "Long-short": 0.5 * buy["stock_return"].mean() - 0.5 * sell["stock_return"].mean(),
            "Universe": u["stock_return"].mean(),
            "S&P 500 TR": benchmark_path("^SP500TR", year, columns).iloc[-1] - 1,
            "Small-cap ETF": benchmark_path("IJR", year, columns).iloc[-1] - 1,
            "BUY names": len(buy), "SELL names": len(sell), "In scope": len(u)})
        picks[year] = {"BUY": buy, "SELL": sell}
        notes[year] = result["skipped"]
    wealth = {k: chain(v)[0] for k, v in paths.items()}
    returns = {k: chain(v)[1] for k, v in paths.items()}
    return pd.DataFrame(years), wealth, returns, picks, notes


def horse_race(panel, s, columns):
    """Chapter 7's horse race on this universe: each July, sort the companies in scope into
    ten groups by one yield (1 = glamour, most expensive; 10 = value, cheapest), hold each
    group equal-weighted for a year, and average the yearly returns."""
    rows = []
    for year in BACKTEST_YEARS:
        m = panel[year]
        scope = m[m["exclusion_reason"].isna() & m["sector"].isin(s["sectors"])
                  & m["current_market_cap"].between(s["cap_range"][0] * 1e9, s["cap_range"][1] * 1e9)]
        for column in columns:
            firms = scope.dropna(subset=[column, "stock_return"])
            if len(firms) < 50:
                continue
            decile = pd.qcut(firms[column].rank(method="first"), 10, labels=range(1, 11))
            means = firms.groupby(decile, observed=True)["stock_return"].mean()
            for d, value in means.items():
                rows.append({"year": year, "measure": column, "decile": int(d), "return": value})
    return pd.DataFrame(rows)


# ============================================================================
# 8. PRESENTATION HELPERS (formatting and charts)
# ============================================================================
PALETTES = {    # validated for colour-blind separation (OKLab, Machado 2009 simulation)
    "light": dict(buy="#11707A", sell="#C4561D", other="#A8A296", ink="#2E2A24", ink2="#6B655A",
                  grid="#ECE5D6", text="#3B3A33"),
    "dark": dict(buy="#4FB3BF", sell="#F08A4B", other="#8E8A80", ink="#E9E4D8", ink2="#B5AFA2",
                 grid="#2C3631", text="#DDD7C8"),
}


def fmt_pct(x, digits=1, sign=False):
    if pd.isna(x):
        return "n/a"
    value = round(x * 100, digits) + 0.0          # + 0.0 turns -0.0 into 0.0
    text = f"{value:+.{digits}f}%" if sign else f"{value:.{digits}f}%"
    return text.replace("-", "−")


def fmt_num(x, digits=2):
    return "n/a" if pd.isna(x) else f"{x:,.{digits}f}".replace("-", "−")


def fmt_money(x):
    if pd.isna(x):
        return "n/a"
    sign, x = ("−" if x < 0 else ""), abs(x)
    if x >= 1e12:
        return f"{sign}${x / 1e12:,.2f}T"
    return f"{sign}${x / 1e9:,.2f}B" if x >= 1e9 else f"{sign}${x / 1e6:,.0f}M"


def finish(fig, title, height=380, legend=True, wrap=40):
    """Shared chart styling: a pinned title, legend under it, ledger fonts and grid. Plotly titles
    don't wrap by themselves, so a long title is broken into lines of at most `wrap` characters
    (otherwise it is cut off on laptop and phone screens) and the chart grows to make room."""
    c = COLORS
    lines = textwrap.wrap(title, wrap) or [title]
    extra = 20 * (len(lines) - 1)
    fig.update_layout(
        title=dict(text="<br>".join(lines), font=dict(size=15, family="Playfair Display, Georgia, serif",
                                                      color=c["text"]),
                   y=1, yref="container", yanchor="top", pad=dict(t=14)),
        # The quotes matter: an unquoted font name containing "3" is invalid CSS, so the browser
        # would drop it and draw every label in a wider fallback font than Plotly measured.
        height=height + extra, font=dict(family="'Source Sans 3', system-ui, sans-serif", color=c["text"]),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=18, r=18, t=(86 if legend else 56) + extra, b=10), showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, title=None),
        hoverlabel=dict(font_size=12))
    fig.update_xaxes(gridcolor=c["grid"], zerolinecolor=c["grid"])
    fig.update_yaxes(gridcolor=c["grid"], zerolinecolor=c["grid"])
    return fig


def funnel_chart(stages, title, color, wrap=40):
    labels, counts = zip(*stages)
    fig = go.Figure(go.Bar(x=counts, y=labels, orientation="h", marker_color=color,
                           marker_cornerradius=4, text=[f"{c:,}" for c in counts],
                           textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:,}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", automargin=True, ticklabelstandoff=4)
    fig.update_xaxes(showticklabels=False, showgrid=False, range=[0, max(max(counts), 1) * 1.3])
    fig = finish(fig, title, height=250, legend=False, wrap=wrap)
    fig.update_layout(margin_l=16 + 7 * max(len(label) for label in labels))    # room for the longest label
    return fig


def wealth_chart(wealth, lines, title, height=420):
    """Growth of $1 with the live year shaded; identity by colour, dash and a direct label."""
    c = COLORS
    style = {"BUY": (c["buy"], "solid", 3), "SELL short": (c["sell"], "solid", 3),
             "Long-short": (c["ink"], "dashdot", 2), "Universe": (c["other"], "dash", 2),
             "S&P 500 TR": (c["ink"], "solid", 1.6), "Small-cap ETF": (c["ink2"], "dot", 2)}
    fig = go.Figure()
    for name in lines:
        w = wealth[name].dropna()
        if w.empty:
            continue
        x = pd.to_datetime([k[1:].replace("_", "-") for k in w.index]) + pd.offsets.MonthEnd(0)
        color, dash, width = style[name]
        fig.add_trace(go.Scatter(x=x, y=w.values, name=name, mode="lines",
                                 line=dict(color=color, dash=dash, width=width),
                                 hovertemplate=f"{name}: $%{{y:.2f}}<extra>%{{x|%b %Y}}</extra>"))
        fig.add_annotation(x=x[-1], y=w.values[-1], text=f" {name} ${w.values[-1]:.2f}", showarrow=False,
                           xanchor="left", font=dict(size=11, color=color))
    fig.add_vrect(x0=pd.Timestamp(LIVE_YEAR, 7, 1), x1=pd.Timestamp(LIVE_YEAR, 12, 1), fillcolor=c["grid"],
                  opacity=0.5, line_width=0, annotation_text="live year", annotation_position="top left")
    fig.add_hline(y=1, line_width=1, line_color=c["other"])
    fig.update_yaxes(tickprefix="$", title="Value of $1 invested July 2023")
    fig.update_layout(margin=dict(r=150))
    return finish(fig, title, height=height)


def ledger_table(frame, columns, formats, height=None):
    """A dataframe styled like a ledger: monospace numbers, n/a for missing values."""
    shown = frame[list(columns)].rename(columns=columns).copy()
    writers = {"pct": fmt_pct, "num": fmt_num, "int": lambda v: f"{v:.0f}", "money": fmt_money}
    text, config = {}, {}
    for column, kind in formats.items():
        label = columns.get(column, column)
        if kind == "bar":
            config[label] = st.column_config.ProgressColumn(label, min_value=0, max_value=100, format="%.0f",
                                                            color=COLORS["buy"])
        else:
            text[label] = writers[kind]
    st.dataframe(shown.style.format(text, na_rep="n/a"), hide_index=True, column_config=config,
                 width="stretch", **({"height": height} if height else {}))
    return shown


def md(text, caption=False):
    """Markdown with literal dollar signs: two "$" in one line would otherwise start a formula."""
    (st.caption if caption else st.markdown)(text.replace("$", "\\$"))


def chips(items):
    return '<div class="vl-chips">' + "".join(f"<span>{i}</span>" for i in items) + "</div>"


# ============================================================================
# 9. MY WRITTEN ANALYSIS (I write this text myself; the app supplies live evidence)
# ============================================================================
# My conclusion describes the screen at my default settings (Gray & Carlisle QV). The Investment
# Case page prints it word for word and checks each number in it against the live screen.
CONCLUSION = (
    "Overall, this project showed me that finding cheap stocks is not enough to make a good investment decision. "
    "The Quantitative Value approach combines valuation, financial quality, and smart money signals to identify "
    "stronger investment opportunities. The BUY list covers eight different sectors, providing better "
    "diversification. However, 20 of the 32 SELL companies are in healthcare, suggesting that the screen may be "
    "picking up common characteristics of biotechnology companies rather than actual accounting manipulation. "
    "The screen also cannot assess management quality, future drug trial results, or events after the latest "
    "annual report. Therefore, I believe quantitative screening is a useful starting point, but further research "
    "and individual judgment are necessary before making investment decisions."
)


# ============================================================================
# 10. PAGE SETUP, LOOK AND FEEL, DATA AND SETTINGS
# ============================================================================
st.set_page_config(page_title="The Value Ledger · Long Analysis App", page_icon="📒", layout="wide")

# Only three files are allowed, so the "Ledger" look (cream paper, forest and brick ink, a
# serif display face and monospace figures) is set here with CSS, in light and dark versions.
THEMES = {
    "light": dict(page="#F6F1E7", card="#FFFDF8", border="#E4DCCB", ink="#1E2A24", muted="#6E6A5D",
                  forest="#1F4D3A", on_forest="#FFFDF8", brick="#A63D2F", gold="#B8892D", tint="rgba(31,77,58,.08)",
                  rule="#D8CFBC", shadow="rgba(60,50,30,.07)", side="#1F2B25", side_ink="#EFE8D8"),
    "dark": dict(page="#121815", card="#1A221E", border="#2C3631", ink="#EEE8DA", muted="#A9A493",
                 forest="#6FB592", on_forest="#0D1210", brick="#E07A66", gold="#D9B061", tint="rgba(111,181,146,.12)",
                 rule="#34403A", shadow="rgba(0,0,0,.35)", side="#0D1210", side_ink="#EFE8D8"),
}
STYLE = Template("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700;800&family=Source+Sans+3:wght@400;500;600;700&family=IBM+Plex+Mono:wght@500;600&display=swap');

.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp button, [data-testid="stMarkdownContainer"],
[data-testid="stWidgetLabel"] { font-family: 'Source Sans 3', system-ui, sans-serif; }
.stApp h1, .stApp h2, .stApp h3 { font-family: 'Playfair Display', Georgia, serif !important; color: $ink;
    letter-spacing: -0.01em; }
[data-testid="stIconMaterial"] { font-family: 'Material Symbols Rounded' !important; }
[data-testid="stMetricValue"], .vl-num { font-family: 'IBM Plex Mono', ui-monospace, monospace !important; }

.stApp { background: $page; }
[data-testid="stHeader"] { background: $page; border-bottom: 3px double $rule; }
[data-testid="stMainBlockContainer"] { padding-top: 1.6rem; max-width: 1480px; }

/* Top navigation: chapter tabs printed on the ledger's header rule */
[data-testid="stTopNavLink"] p, [data-testid="stTopNavSection"] p { font-family: 'Source Sans 3', sans-serif;
    font-weight: 600; letter-spacing: .02em; }
[data-testid="stTopNavLink"][aria-current="page"], [data-testid="stTopNavLink"]:hover { color: $forest !important; }

/* The masthead */
.vl-mast { border-top: 6px solid $forest; border-bottom: 1px solid $rule; padding: 18px 2px 16px;
    margin-bottom: 1.2rem; display: flex; justify-content: space-between; gap: 24px; flex-wrap: wrap; }
.vl-kicker { font-size: .74rem; font-weight: 700; letter-spacing: .2em; text-transform: uppercase; color: $brick; }
.vl-title { font-family: 'Playfair Display', Georgia, serif; font-size: 3.1rem; font-weight: 800; line-height: 1.02;
    color: $ink; margin: .2rem 0 .45rem; }
.vl-title em { color: $forest; font-style: italic; }
.vl-lede { font-size: 1.05rem; line-height: 1.55; color: $muted; max-width: 820px; margin: 0; }
.vl-stamp { align-self: flex-end; text-align: right; font-family: 'IBM Plex Mono', monospace; font-size: .8rem;
    color: $muted; line-height: 1.7; border-left: 1px solid $rule; padding-left: 18px; }
.vl-stamp b { color: $ink; }
.vl-chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: .7rem; }
.vl-chips span { font-size: .76rem; padding: 3px 10px; border-radius: 3px; color: $forest; background: $tint;
    border: 1px solid $rule; }
.vl-page { font-family: 'Playfair Display', Georgia, serif; font-size: 2.2rem; font-weight: 700; color: $ink;
    border-bottom: 3px double $rule; padding-bottom: .35rem; margin: .2rem 0 .3rem; }
.vl-page small { font-family: 'Source Sans 3', sans-serif; font-size: .8rem; font-weight: 700; letter-spacing: .18em;
    text-transform: uppercase; color: $brick; display: block; margin-bottom: .2rem; }
.vl-note { border-left: 3px solid $gold; background: $card; padding: 10px 14px; border-radius: 0 6px 6px 0;
    color: $ink; font-size: .95rem; margin: .4rem 0 1rem; }
.vl-essay { border-left: 4px solid $forest; background: $card; border-radius: 0 8px 8px 0; padding: 16px 22px;
    margin: .6rem 0 1.4rem; max-width: 920px; box-shadow: 0 1px 2px $shadow; }
.vl-essay p { color: $ink; font-size: 1.08rem; line-height: 1.7; margin: 0; }
.vl-steps { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin: .4rem 0 1rem; }
.vl-step { background: $card; border: 1px solid $border; border-top: 4px solid $forest; border-radius: 6px;
    padding: 12px 14px; }
.vl-step.sell { border-top-color: $brick; }
.vl-step b { font-family: 'Playfair Display', serif; font-size: 1.05rem; color: $ink; }
.vl-step .vl-num { display: block; font-size: 1.6rem; color: $ink; margin-top: .2rem; }
.vl-step p { margin: .25rem 0 0; color: $muted; font-size: .88rem; line-height: 1.4; }
.vl-footer { margin-top: 2.4rem; padding-top: .9rem; border-top: 3px double $rule; color: $muted; font-size: .8rem; }
@media (max-width: 640px) { .vl-title { font-size: 2.2rem; } .vl-stamp { border-left: 0; padding-left: 0; text-align: left; } }

/* Cards */
[data-testid="stMetric"] { background: $card; border: 1px solid $border !important; border-radius: 6px !important;
    border-top: 3px solid $forest !important; padding: 14px 16px 12px !important; box-shadow: 0 1px 2px $shadow; }
[data-testid="stMetricLabel"] p { font-size: .72rem !important; font-weight: 700; letter-spacing: .12em;
    text-transform: uppercase; color: $muted !important; }
[data-testid="stMetricValue"] { font-weight: 600; color: $ink !important; }
/* Card labels and notes wrap onto a second line instead of being cut short with "…" */
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] div, [data-testid="stMetricLabel"] p,
[data-testid="stMetricDelta"], [data-testid="stMetricDelta"] div, [data-testid="stMetricDelta"] p {
    white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
    word-break: normal !important; overflow-wrap: normal !important; }
[data-testid="stMetricDelta"] { height: auto !important; max-width: 100%; border-radius: 6px !important; }
[data-testid="stMetricValue"], [data-testid="stMetricValue"] div, [data-testid="stMetricValue"] p {
    white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
    word-break: normal !important; overflow-wrap: normal !important; line-height: 1.15 !important; }
[data-testid="stMetricDelta"] svg { display: none !important; }   /* my notes carry their own + and − signs */
.katex-display { overflow-x: auto; overflow-y: hidden; padding: 2px 0 6px; }   /* wide formulas scroll on phones */
@media (max-width: 1100px) { [data-testid="stMetric"] { padding: 12px 10px 10px !important; }
    [data-testid="stMetricLabel"] p { font-size: .66rem !important; letter-spacing: .04em !important; }
    [data-testid="stMetricDelta"] p { font-size: .74rem !important; }
    [data-testid="stMetricValue"] { font-size: 1.5rem !important; } }
[data-testid="stPlotlyChart"] { background: $card; border-radius: 6px; padding: 6px 0;
    box-shadow: 0 0 0 1px $border, 0 1px 2px $shadow; }
[data-testid="stExpander"] details { background: $card; border: 1px solid $border !important; border-radius: 6px !important; }
[data-testid="stDataFrame"] { border: 1px solid $border; border-radius: 6px; }

/* Controls in forest green instead of Streamlit red */
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primary"] p { background: $forest !important;
    border-color: $forest !important; color: $on_forest !important; }
[data-testid="stMultiSelectTagsContainer"] [data-tag] { background: $tint !important; color: $forest !important;
    border: 1px solid $rule; }
[data-testid="stSlider"] [role="group"] > div > div:first-child { filter: hue-rotate(115deg) saturate(.55) brightness(.8); }
[data-testid="stSlider"] [role="group"] > div > div[style*="absolute"] { background: $forest !important; }
[data-testid="stSliderThumbValue"], [data-testid="stSliderThumbValue"] p { color: $forest !important; font-weight: 600; }
[data-testid="stRadioOption"][data-selected="true"] > div > div:first-child { background: $forest !important;
    border-color: $forest !important; }
[data-testid="stCheckbox"][data-selected="true"] label > div:first-of-type { background: $forest !important; }
[data-testid="stDownloadButton"] button { border-color: $forest !important; color: $forest !important; }

/* Sidebar: a dark green ledger cover */
[data-testid="stSidebar"] { background: $side; border-right: 1px solid rgba(255,255,255,.06); }
[data-testid="stSidebar"] h1 { font-family: 'Source Sans 3', sans-serif !important; font-size: .78rem !important;
    font-weight: 700; letter-spacing: .2em; text-transform: uppercase; color: #D9B061 !important; }
[data-testid="stSidebar"] h3 { font-family: 'Playfair Display', serif !important; font-size: 1.05rem !important;
    color: $side_ink !important; border-top: 1px solid rgba(255,255,255,.12); padding-top: .8rem !important; margin-top: .3rem; }
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p, [data-testid="stSidebar"] [data-testid="stRadioOption"] p,
[data-testid="stSidebar"] [data-testid="stCheckbox"] p, [data-testid="stSidebar"] summary p,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: #DCD6C6 !important; }
[data-testid="stSidebar"] [data-testid="stSliderTickBar"] p { color: rgba(220,214,198,.6) !important; }
[data-testid="stSidebar"] [data-testid="stSliderThumbValue"], [data-testid="stSidebar"] [data-testid="stSliderThumbValue"] p {
    color: #D9B061 !important; }
[data-testid="stSidebar"] [data-testid="stSlider"] [role="group"] > div > div[style*="absolute"] { background: #D9B061 !important; }
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] > div > div:first-child,
[data-testid="stSidebar"] [data-testid="stCheckbox"][data-selected="true"] label > div:first-of-type {
    background: #6FB592 !important; border-color: #6FB592 !important; }
[data-testid="stSidebar"] [data-testid="stTooltipIcon"], [data-testid="stSidebar"] [data-testid="stTooltipIcon"] button {
    color: #BDB6A4 !important; opacity: 1 !important; }
[data-testid="stSidebar"] [data-testid="stTooltipIcon"] svg * { stroke: #BDB6A4 !important; }
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] { background: rgba(255,255,255,.05) !important;
    border: 1px solid rgba(255,255,255,.18) !important; color: #EFE8D8 !important; }
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover { border-color: #D9B061 !important; }
[data-testid="stSidebar"] [data-testid="stExpander"] details { background: rgba(255,255,255,.04) !important;
    border-color: rgba(255,255,255,.12) !important; }
</style>
""")
THEME = "dark" if st.context.theme.type == "dark" else "light"
COLORS = PALETTES[THEME]
st.markdown(STYLE.substitute(THEMES[THEME]), unsafe_allow_html=True)


@st.cache_data(show_spinner="Opening the ledger…")
def load_data(file_version, pitch_ticker, code_version=None):
    """Read universe.csv, drop my pitch company, and run every calculation for today."""
    raw = pd.read_csv(DATA_FILE)
    if pitch_ticker:
        raw.loc[raw["ticker"].eq(pitch_ticker), "exclusion_reason"] = \
            "My 60 Second Pitch company (assignment rule 1)"
    raw = share_units_check(raw)
    return raw, compute_measures(raw)


@st.cache_data(show_spinner="Rebuilding each July from the data available at the time…")
def load_panel(_raw, data_version):
    """Point-in-time copies of the file for every formation year (Chapter 10)."""
    return {year: compute_measures(as_of(_raw, year)) for year in BACKTEST_YEARS + [LIVE_YEAR]}


# The cache key includes a fingerprint of this file, so after I upload a new app.py the cloud app
# recalculates everything instead of reusing results computed by the old code.
CODE_VERSION = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
RAW, MEASURES = load_data(DATA_FILE.stat().st_mtime, PITCH_TICKER, CODE_VERSION)
DATA_VERSION = (DATA_FILE.stat().st_mtime, PITCH_TICKER, CODE_VERSION)
PANEL = load_panel(RAW, DATA_VERSION)
USABLE = MEASURES[MEASURES["exclusion_reason"].isna()]
ALL_SECTORS = sorted(USABLE["sector"].dropna().unique())
CAP_STEPS = [0.15, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]
YIELD_LABELS = {v: k for k, v in YIELDS.items()}

# My defaults are Gray & Carlisle's Quantitative Value model as the book specifies it: the
# cheapest 10% on EBIT/TEV (the winner of the book's 40-year horse race, Chapter 7), then the
# better-quality half. SELL needs 3 of the 5 flags: a majority.
DEFAULTS = dict(
    sectors=[x for x in ALL_SECTORS if x not in ("Real Estate", "Utilities")], cap_min=0.15, cap_max=10.0,
    benchmark="Sector-relative", sta_pct=90, snoa_pct=90, beneish_cut=BENEISH_CUTOFF,
    altman_cut=ALTMAN_DISTRESS, short_pct=10, flags_needed=3, tata_version=TATA_OPTIONS[0],
    buy_guard=True, yields=["Enterprise_Yield"], norm_years=3, cheap_pct=10, fscore_min=0,
    quality_floor=50, buyback_cut=1.0, min_signals=0, buy_rank=BUY_RANKINGS[0], buy_n=20)
PRESETS = {
    "Ch 8 composite": dict(yields=["Enterprise_Yield", "FCF_Yield", "Gross_Profits_Yield", "Earnings_Yield",
                                   "Normalized_Yield"], norm_years=3, cheap_pct=20),
    "Greenblatt MF": dict(buy_rank=BUY_RANKINGS[1], buy_guard=False),
    "Deep value": dict(yields=list(YIELDS), norm_years=4, quality_floor=0, buy_rank=BUY_RANKINGS[2]),
    "Smart money": dict(cheap_pct=30, quality_floor=40, min_signals=1),
}


def with_range(values):
    """The sidebar's two market-cap sliders as the (smallest, largest) range the screens use."""
    low, high = sorted((values["cap_min"], values["cap_max"]))
    return {**values, "cap_range": (low, high)}


def apply_settings(values):
    """Preset and reset buttons: write the values before the widgets are drawn."""
    for key, value in {**DEFAULTS, **values}.items():
        st.session_state[key] = value


for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


# ============================================================================
# 11. SIDEBAR: every control feeds the same `settings` dict used by every page
# ============================================================================
sb = st.sidebar
sb.title("Ledger settings")
sb.button("Reset: Gray & Carlisle QV", on_click=apply_settings, args=({},), type="primary", width="stretch",
          key="preset_default", help="My defaults: the book's Quantitative Value model")
c1, c2 = sb.columns(2)
for i, (name, values) in enumerate(PRESETS.items()):
    (c1 if i % 2 == 0 else c2).button(name, on_click=apply_settings, args=(values,), width="stretch",
                                      key=f"preset_{i}")

sb.subheader("1 · Universe")
sb.multiselect("Sectors", ALL_SECTORS, key="sectors",
               help="Real Estate and Utilities start outside the screen: their regulated, asset-heavy "
                    "balance sheets make accrual and distress scores hard to compare.")
sb.select_slider("Smallest market cap ($B)", CAP_STEPS, key="cap_min",
                 help="On past formation dates the range applies to the market cap on that date.")
sb.select_slider("Largest market cap ($B)", CAP_STEPS, key="cap_max")

sb.subheader("2 · SELL: five red flags")
sb.radio("Compare accruals with", ["Sector-relative", "Absolute"], key="benchmark", horizontal=True,
         help="Sector-relative subtracts each sector's average first (the course's demeaned ranking).")
sb.slider("STA percentile cutoff (Ch 3)", 50, 99, key="sta_pct")
sb.slider("SNOA percentile cutoff (Ch 3)", 50, 99, key="snoa_pct")
sb.slider("Beneish PROBM above (Ch 3)", -3.0, -1.0, step=0.01, key="beneish_cut",
          help="Beneish (1999) cutoff −1.78 ≈ a 3.8% manipulation probability.")
sb.slider("Altman Z below (Ch 4)", 0.5, 3.5, step=0.01, key="altman_cut",
          help="1.81 = distress zone (Chapter 4 notebook); 2.675 = Altman's original cutoff.")
sb.slider("Short interest at least (% of shares, Ch 9)", 2, 30, key="short_pct",
          help="Shares sold short ÷ shares outstanding (Class 8's definition).")
sb.slider("Red flags needed (of 5)", 1, 5, key="flags_needed")

sb.subheader("3 · BUY: cheap, durable, smart money")
sb.toggle("Never buy a SELL candidate", key="buy_guard")
sb.multiselect("Valuation yields in the composite (Ch 7–8)", list(YIELDS), key="yields",
               format_func=YIELDS.get,
               help="Rank each yield (cheapest = 1), add the ranks, re-rank: Chapter 8's composite.")
sb.slider("Normalize EBIT over (years, Ch 8)", 1, 4, key="norm_years",
          disabled="Normalized_Yield" not in st.session_state["yields"],
          help="Through-time average of EBIT. Used when 'Normalized EBIT / TEV' is in the composite.")
sb.slider("Keep the cheapest (%)", 5, 100, step=5, key="cheap_pct")
sb.slider("Piotroski F-score at least (Ch 6)", 0, 9, key="fscore_min",
          help="A BUY needs a complete F-score (all nine signals known), even at 0: without one, a company "
               "can't be confirmed as durable.")
sb.slider("Quality score at least (0–100)", 0, 90, step=5, key="quality_floor",
          help="Average percentile of GPA (Ch 2), CFOA and Max-Margin (Ch 5) and the F-score (Ch 6). "
               "A company needs at least 3 of the 4 for a score, and a BUY needs a score.")
sb.slider("Buyback signal: shares down at least (%)", 0.0, 10.0, step=0.5, key="buyback_cut")
SIGNALS_WITH_DATA = [name for column, name in (("Share_Change", "buybacks"), ("Insider_Net_Buyer", "insider buying"),
                                                ("Activist_13D", "13D activist filings")) if USABLE[column].notna().any()]
sb.slider(f"Smart-money signals needed (of {len(SIGNALS_WITH_DATA)})", 0, len(SIGNALS_WITH_DATA), key="min_signals",
          help="Counts confirmed Chapter 9 signals: " + ", ".join(SIGNALS_WITH_DATA) + "."
               + ("" if len(SIGNALS_WITH_DATA) == 3 else " Activist filings aren't collected (see Smart money)."))
sb.radio("Rank BUY candidates by", BUY_RANKINGS, key="buy_rank")
sb.slider("Number of BUY names", 5, 40, step=5, key="buy_n")
with sb.expander("Advanced"):
    st.radio("Beneish TATA definition", TATA_OPTIONS, key="tata_version")

settings = with_range({key: st.session_state[key] for key in DEFAULTS})
RULE_ID = rule_id(settings)


# ============================================================================
# 12. RESULTS (shared by every page)
# ============================================================================
result = run_screen(MEASURES, settings)
u, sell, buy = result["u"], result["sell"], result["buy"]


@st.cache_data(show_spinner=False)
def cached_backtest(_panel, data_version, frozen):
    return run_backtest(_panel, dict(frozen))


@st.cache_data(show_spinner=False)
def cached_defaults(_measures, _panel, data_version):
    base = run_screen(_measures, with_range(DEFAULTS))
    return {"buy": base["buy"]["ticker"].tolist(), "sell": base["sell"]["ticker"].tolist(),
            "scope": len(base["u"])}


FROZEN = tuple(sorted((k, tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in settings.items()))
BT_YEARS, BT_WEALTH, BT_RETURNS, BT_PICKS, BT_NOTES = cached_backtest(PANEL, DATA_VERSION, FROZEN)
BASELINE = cached_defaults(MEASURES, PANEL, DATA_VERSION)
RF = risk_free_monthly(BT_RETURNS["BUY"].index)
BT_STATS = {k: summarize_returns(v, BT_RETURNS["S&P 500 TR"], RF) for k, v in BT_RETURNS.items()}


def page_header(kicker, title, lede=None):
    st.markdown(f'<div class="vl-page"><small>{kicker}</small>{title}</div>', unsafe_allow_html=True)
    if lede:
        st.caption(lede)


def kpi(column, label, value, delta=None, help=None):
    column.metric(label, value, delta, delta_color="off", border=True, help=help)


def vs_defaults(now, then):
    change = now - then
    return f"{change:+,} vs my defaults" if change else "same as my defaults"


def rule_text(s):
    """The current settings as a rule another investor could follow (Class 9)."""
    names = ", ".join(YIELDS[y] + (f" over {s['norm_years']} years" if y == "Normalized_Yield" else "")
                      for y in s["yields"]) or "no yields"
    universe = (f"Universe: US small and mid caps from ${s['cap_range'][0]:g}B to ${s['cap_range'][1]:g}B "
                f"in {len(s['sectors'])} sectors.")
    relative = " (each against its sector average)" if s["benchmark"] == "Sector-relative" else ""
    sell_rule = (f"SELL when at least {s['flags_needed']} of 5 red flags are true: STA at or above the "
                 f"{s['sta_pct']}th percentile and SNOA at or above the {s['snoa_pct']}th percentile{relative}, "
                 f"Beneish PROBM above {s['beneish_cut']:.2f}, Altman Z below {s['altman_cut']:.2f}, "
                 f"short interest of at least {s['short_pct']}% of shares.")
    guard = "never buy a SELL candidate; " if s["buy_guard"] else ""
    if s["buy_rank"] == BUY_RANKINGS[1]:
        buy_rule = (f"BUY: {guard}rank on Greenblatt's Magic Formula (return on capital + EBIT/TEV) "
                    f"and hold the top {s['buy_n']}.")
    else:
        order = "cheapest first" if s["buy_rank"] == BUY_RANKINGS[2] else "best quality first"
        basis = f"on {names}" if len(s["yields"]) == 1 else f"on a composite of {names}"
        needs = [f"a complete F-score of at least {s['fscore_min']}" if s["fscore_min"] else "a complete F-score",
                 f"a quality score of at least {s['quality_floor']}" if s["quality_floor"] else "a quality score",
                 f"at least {s['min_signals']} smart-money signal(s)" if s["min_signals"] else ""]
        needs = [n for n in needs if n]
        require = f"; require {' and '.join(needs)}" if needs else ""
        buy_rule = (f"BUY: {guard}keep the cheapest {s['cheap_pct']}% {basis}{require}; rank {order} and "
                    f"hold the top {s['buy_n']}.")
    timing = ("Equal weights, formed every July 1 from statements at least six months old, "
              "held to the following June 30.")
    return [universe, sell_rule, buy_rule, timing]


def steps_html(steps, sell=False):
    cls = "vl-step sell" if sell else "vl-step"
    cards = "".join(f'<div class="{cls}"><b>{title}</b><span class="vl-num">{count:,}</span><p>{text}</p></div>'
                    for title, count, text in steps)
    return f'<div class="vl-steps">{cards}</div>'


def footer():
    st.markdown(
        f'<div class="vl-footer">The Value Ledger · ACCT 3343 Long Analysis App · data: Yahoo Finance via '
        f'yfinance, pulled {BENCH["pulled_on"]} · methods: <i>Quantitative Value</i> (Gray &amp; Carlisle), '
        f'Chapters 2–11 and the instructor\'s notebooks · rule {RULE_ID} · for coursework, not investment '
        f'advice</div>', unsafe_allow_html=True)


# ============================================================================
# 13. PAGE: THE LEDGER (home)
# ============================================================================
def page_ledger():
    st.markdown(f"""
<div class="vl-mast"><div>
  <div class="vl-kicker">ACCT 3343 · Long Analysis App · US small &amp; mid caps</div>
  <div class="vl-title">The Value <em>Ledger</em></div>
  <p class="vl-lede">{len(USABLE):,} US small- and mid-cap companies, none of them in my short app, read the
  way Gray &amp; Carlisle read a balance sheet: avoid the accounting red flags, buy what is cheap and durable,
  check what smart money is doing, and test every rule as if it had been run each July since 2023.
  My conclusion is under <b>Write-up → Investment Case</b>.</p>
  {chips(["Chapters 2–11", "Point-in-time backtest", f"Yahoo Finance · pulled {BENCH['pulled_on']}",
          "Equal weights, no costs", "Not investment advice"])}
</div><div class="vl-stamp">RULE <b>{RULE_ID}</b><br>COMPANIES <b>{len(USABLE):,}</b><br>
SCREENED <b>{len(u):,}</b><br>DATA <b>{BENCH['pulled_on']}</b></div></div>""", unsafe_allow_html=True)
    if u.empty:
        st.warning("No companies match the sidebar filters. Add sectors or widen the market-cap range.")

    k1, k2, k3, k4 = st.columns(4)
    kpi(k1, "Companies screened", f"{len(u):,}", vs_defaults(len(u), BASELINE["scope"]))
    kpi(k2, "BUY candidates", f"{len(buy):,}", vs_defaults(len(buy), len(BASELINE["buy"])),
        "Cheap, durable and (if required) backed by smart money")
    kpi(k3, "SELL candidates", f"{len(sell):,}", vs_defaults(len(sell), len(BASELINE["sell"])),
        f"At least {settings['flags_needed']} of the 5 red flags")
    b, m = BT_STATS["BUY"], BT_STATS["S&P 500 TR"]
    kpi(k4, "Backtest, per year", fmt_pct(b.get("CAGR"), sign=True), f"S&P 500 {fmt_pct(m.get('CAGR'), sign=True)}",
        "Point-in-time backtest of today's BUY settings since July 2023 (CAGR, total return)")

    left, right = st.columns(2)
    with left:
        st.markdown("### Today's BUY entries")
        if buy.empty:
            st.info("No company passes every BUY step. Try the Deep value or Smart money preset.")
        else:
            ledger_table(buy.head(8), {"ticker": "Ticker", "company_name": "Company", "Enterprise_Yield":
                                       "EBIT/TEV", "quality_score": "Quality", "F_Score": "F"},
                         {"Enterprise_Yield": "pct", "quality_score": "bar", "F_Score": "int"})
    with right:
        st.markdown("### Today's SELL entries")
        if sell.empty:
            st.info("No company has enough red flags. Lower the number of flags needed.")
        else:
            ledger_table(sell.head(8), {"ticker": "Ticker", "company_name": "Company", "red_flags": "Flags",
                                        "STA": "STA", "Short_Percent": "Short %"},
                         {"red_flags": "int", "STA": "pct", "Short_Percent": "pct"})

    st.markdown("### How a company earns its place")
    f = result["funnel"]
    st.markdown(steps_html([
        ("Avoid", f["buy"][0][1], "Not a SELL candidate: no stack of accounting red flags (Ch 3–4, 9)."),
        ("Cheap", f["buy"][1][1], f"Cheapest {settings['cheap_pct']}% on the yield composite (Ch 7–8)."),
        ("Durable", f["buy"][2][1], "A complete F-score and a quality score (GPA, CFOA, Max-Margin, F; "
                                    "Ch 2, 5, 6), each above its floor."),
        ("Smart money", f["buy"][3][1], "Buybacks, insider buying, activists (Ch 9), if required."),
        ("BUY list", f["buy"][4][1], "Ranked and capped at the number of names you choose."),
    ]), unsafe_allow_html=True)

    c1, c2 = st.columns([3, 2])
    with c1:
        st.plotly_chart(wealth_chart(BT_WEALTH, ["BUY", "Universe", "S&P 500 TR", "Small-cap ETF"],
                                     "Growth of $1 if today's BUY rule had been run every July"),
                        width="stretch")
    with c2:
        st.markdown("### What changed vs my defaults")
        for side, now in (("BUY", buy["ticker"].tolist()), ("SELL", sell["ticker"].tolist())):
            entered = [t for t in now if t not in BASELINE[side.lower()]]
            left_ = [t for t in BASELINE[side.lower()] if t not in now]
            if not entered and not left_:
                st.markdown(f"**{side}:** the same list as my defaults.")
            else:
                st.markdown(f"**{side}:** entered {', '.join(entered[:12]) or 'none'}"
                            f"{' …' if len(entered) > 12 else ''}; left {', '.join(left_[:12]) or 'none'}"
                            f"{' …' if len(left_) > 12 else ''}.")
        st.markdown("### Today's rule, in words")
        md("\n".join(f"- {line}" for line in rule_text(settings)))
    footer()


# ============================================================================
# 14. PAGE: SELL
# ============================================================================
def page_sell():
    page_header("Chapters 3, 4 and 9", "SELL: the accounting doesn't support the price",
                "Five red flags. A company is a SELL candidate when at least "
                f"{settings['flags_needed']} of them are true. Missing data can never raise a flag.")
    k1, k2, k3 = st.columns(3)
    kpi(k1, "SELL candidates", f"{len(sell):,}", vs_defaults(len(sell), len(BASELINE["sell"])))
    kpi(k2, "At least one red flag", f"{int(u['red_flags'].ge(1).sum()):,}")
    kpi(k3, "Fully assessable (5 of 5)", f"{int(u['flags_assessable'].eq(5).sum()):,}",
        help="Companies with data for all five flags")
    c1, c2 = st.columns(2)
    with c1:
        counts = [(label, int(u[flag].sum())) for flag, label in SELL_FLAGS.items()]
        st.plotly_chart(funnel_chart(counts, "How often each red flag is raised", COLORS["sell"], wrap=22),
                        width="stretch")
    with c2:
        top = sell.head(15)
        if not top.empty:
            z = top[list(SELL_FLAGS)].astype(float).values
            fig = go.Figure(go.Heatmap(z=z, x=list(SELL_FLAGS.values()), y=top["ticker"], zmin=0, zmax=1,
                                       colorscale=[[0, COLORS["grid"]], [1, COLORS["sell"]]], showscale=False,
                                       xgap=3, ygap=3, hovertemplate="%{y}: %{x}<extra></extra>"))
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(finish(fig, "Red-flag map: the top 15 SELL names", 420, legend=False),
                            width="stretch")
    if sell.empty:
        st.info("No company has enough red flags. Lower the number of flags needed in the sidebar.")
    else:
        st.markdown("### The SELL list")
        ledger_table(sell, {"ticker": "Ticker", "company_name": "Company", "sector": "Sector",
                            "current_market_cap": "Market cap", "red_flags": "Flags", "STA": "STA",
                            "SNOA": "SNOA", "PROBM_used": "PROBM", "Altman_Z": "Altman Z",
                            "Short_Percent": "Short % shares", "Days_To_Cover": "Days to cover"},
                     {"current_market_cap": "money", "red_flags": "int", "STA": "pct", "SNOA": "pct",
                      "PROBM_used": "num", "Altman_Z": "num", "Short_Percent": "pct", "Days_To_Cover": "num"})
        st.download_button("Download the SELL list (CSV)", sell.to_csv(index=False), "sell_candidates.csv",
                           "text/csv")
    fig = go.Figure()
    for name, frame, color in (("Other", u[~u["SELL"]], COLORS["other"]), ("SELL", sell, COLORS["sell"])):
        fig.add_trace(go.Scatter(x=frame["STA_pct"], y=frame["Short_Percent"] * 100, mode="markers", name=name,
                                 marker=dict(color=color, size=9 if name == "SELL" else 6,
                                             opacity=0.9 if name == "SELL" else 0.45),
                                 text=frame["ticker"], hovertemplate="%{text}: STA pct %{x:.0f}, short %{y:.1f}%<extra></extra>"))
    fig.add_vline(x=settings["sta_pct"], line_dash="dot", line_color=COLORS["ink2"])
    fig.add_hline(y=settings["short_pct"], line_dash="dot", line_color=COLORS["ink2"])
    fig.update_xaxes(title="STA percentile (higher = more accrual-based earnings)")
    fig.update_yaxes(title="Short interest, % of shares", ticksuffix="%")
    st.plotly_chart(finish(fig, "Accruals vs short sellers: where the two warnings meet", 460), width="stretch")
    footer()


# ============================================================================
# 15. PAGE: BUY
# ============================================================================
def page_buy():
    page_header("Chapters 2, 5, 6, 7, 8 and 9", "BUY: cheap, durable, and smart money agrees",
                "A different analysis from the SELL side: no measure is used on both sides (assignment "
                "rule 2). " + rule_text(settings)[2])
    f = result["funnel"]["buy"]
    k1, k2, k3, k4 = st.columns(4)
    kpi(k1, f[1][0], f"{f[1][1]:,}")
    kpi(k2, "Durable", f"{f[2][1]:,}")
    kpi(k3, "Smart-money minimum", f"{f[3][1]:,}")
    kpi(k4, "BUY list", f"{len(buy):,}", vs_defaults(len(buy), len(BASELINE["buy"])))
    if buy.empty:
        st.info("No company passes every BUY step with these settings.")
    else:
        ledger_table(buy, {"ticker": "Ticker", "company_name": "Company", "sector": "Sector",
                           "current_market_cap": "Market cap", "value_rank": "Value rank",
                           "Enterprise_Yield": "EBIT/TEV", "FCF_Yield": "FCF/TEV", "Earnings_Yield": "E/P",
                           "quality_score": "Quality", "F_Score": "F-score", "Share_Change": "Share change",
                           "smart_signals": "Signals"},
                     {"current_market_cap": "money", "value_rank": "int", "Enterprise_Yield": "pct",
                      "FCF_Yield": "pct", "Earnings_Yield": "pct", "quality_score": "bar", "F_Score": "int",
                      "Share_Change": "pct", "smart_signals": "int"})
        st.download_button("Download the BUY list (CSV)", buy.to_csv(index=False), "buy_candidates.csv", "text/csv")
    pool = u[u["value_pct"].notna() & u["quality_score"].notna()]
    fig = go.Figure()
    for name, frame, color, size in (("Other", pool[~pool["BUY"]], COLORS["other"], 6),
                                     ("BUY", pool[pool["BUY"]], COLORS["buy"], 11)):
        fig.add_trace(go.Scatter(x=frame["value_pct"], y=frame["quality_score"], mode="markers", name=name,
                                 marker=dict(color=color, size=size, opacity=0.95 if name == "BUY" else 0.4),
                                 text=frame["ticker"],
                                 hovertemplate="%{text}: cheapness %{x:.0f}, quality %{y:.0f}<extra></extra>"))
    fig.add_vline(x=100 - settings["cheap_pct"], line_dash="dot", line_color=COLORS["ink2"])
    fig.add_hline(y=settings["quality_floor"], line_dash="dot", line_color=COLORS["ink2"])
    fig.update_xaxes(title="Cheapness percentile (100 = cheapest on the composite)", range=[-2, 102])
    fig.update_yaxes(title="Quality score (0–100)", range=[-2, 102])
    st.plotly_chart(finish(fig, "Cheap × durable: BUY names sit in the top-right corner", 480), width="stretch")
    footer()


# ============================================================================
# 16. PAGE: BACKTEST LAB (Chapter 10) with Chapter 7's performance measures
# ============================================================================
def page_backtest():
    page_header("Chapters 7 and 10", "Backtest Lab: would this rule have worked?",
                "Today's sidebar settings, applied on July 1 of 2023, 2024, 2025 and 2026 with only the "
                "statements available then (fiscal year-end + 6 months), held to June 30. The 2026 year "
                "is still running.")
    lines = st.multiselect("Lines", list(BT_WEALTH), default=["BUY", "SELL short", "Universe", "S&P 500 TR"],
                           key="bt_lines")
    st.plotly_chart(wealth_chart(BT_WEALTH, lines, "Growth of $1, July 2023 to today"), width="stretch")

    years = BT_YEARS.set_index("Year")
    show = years[["BUY", "SELL short", "Long-short", "Universe", "S&P 500 TR", "Small-cap ETF"]]
    st.markdown("### Year by year")
    st.dataframe(show.apply(lambda col: col.map(lambda v: fmt_pct(v, sign=True))), width="stretch")
    st.caption("BUY and SELL short are equal-weighted. SELL short = minus the average return of the SELL "
               "names; long-short = half of each (the Chapter 10 notebook's convention). Names held: "
               + "; ".join(f"{r['Year']}: {r['BUY names']} BUY, {r['SELL names']} SELL" for _, r in BT_YEARS.iterrows()))

    st.markdown("### Chapter 7's report card")
    measures = ["CAGR", "Volatility", "Sharpe", "Sortino", "Max drawdown", "CAPM alpha", "CAPM beta",
                "Best month", "Worst month", "Profitable months"]
    card = pd.DataFrame({k: BT_STATS[k] for k in ["BUY", "SELL short", "Long-short", "Universe",
                                                   "S&P 500 TR", "Small-cap ETF"]}).reindex(measures)
    pct_rows = ["CAGR", "Volatility", "Max drawdown", "CAPM alpha", "Best month", "Worst month", "Profitable months"]
    st.dataframe(card.apply(lambda col: [fmt_pct(v) if i in pct_rows else fmt_num(v)
                                         for i, v in zip(card.index, col)]), width="stretch")
    st.caption("Monthly returns; Sharpe and Sortino use T-bill excess returns (^IRX) and √12; CAPM alpha and "
               "beta regress excess returns on the S&P 500 total return's excess return.")

    skipped = {y: n for y, n in BT_NOTES.items() if n}
    if skipped:
        with st.expander("Steps a year could not test yet (data did not exist then)"):
            for year, items in skipped.items():
                st.markdown(f"**July {year}:** " + "; ".join(items))

    st.markdown("### The instructor's four teaching strategies on my universe")
    panel_frames = []
    for year in BACKTEST_YEARS:
        m = PANEL[year]
        m = m[m["exclusion_reason"].isna()].copy()
        panel_frames.append(m)
    ref = instructor_strategies(pd.concat(panel_frames))
    st.dataframe(ref.apply(lambda col: col.map(lambda v: fmt_pct(v, sign=True))), width="stretch")
    st.caption("Same code as ACCT3343_Chapter10_Backtesting_Instructor.ipynb (tested to match it exactly on "
               "his 50-company panel), run on every usable company in this universe.")

    st.markdown("### Overfitting check: does the result survive other cutoffs?")
    st.caption("Chapter 10's warning: a rule tuned to the past can be a coincidence. Each cell re-runs the "
               "whole backtest with a different cheapness and quality cutoff and shows the BUY rule's average "
               "yearly return minus the universe's.")
    grid = robustness_grid(PANEL, DATA_VERSION, FROZEN)
    fig = go.Figure(go.Heatmap(z=grid.values * 100, x=[f"{c}" for c in grid.columns], y=[f"{r}%" for r in grid.index],
                               colorscale=[[0, COLORS["sell"]], [0.5, "#F4EFE4" if THEME == "light" else "#26302B"],
                                           [1, COLORS["buy"]]], zmid=0, texttemplate="%{z:+.1f}",
                               hovertemplate="cheapest %{y}, quality ≥ %{x}: %{z:+.1f} pts a year<extra></extra>",
                               colorbar=dict(title="pts")))
    fig.update_xaxes(title="Quality score at least")
    fig.update_yaxes(title="Keep the cheapest")
    st.plotly_chart(finish(fig, "BUY minus universe, % points a year, across cutoffs", 380, legend=False),
                    width="stretch")

    with st.expander("Why these results are not proof (the biases I can see)"):
        md(
            "- **Survivorship:** the universe is today's listed companies, so firms that failed or were "
            "bought out since 2023 are missing. Comparing against the universe's own average shares the bias.\n"
            "- **Today's size band:** the universe is companies that are small or mid-sized today. Firms that "
            "grew past $10B since 2023, often the biggest winners, are not in it, while firms that shrank into "
            "the band are. That pulls every line here down, the universe average included, so the gap between "
            "a rule and the universe is the number to read.\n"
            "- **Restatements:** Yahoo shows statements as they are now, which may differ from what was "
            "published at the time. The six-month lag cannot remove that.\n"
            "- **Signals without history:** short interest, insider trades and activist filings exist only "
            "for today, so the backtest tests the accounting part of each rule.\n"
            "- **A tiny sample:** three finished years and one live year. As the Chapter 10 slides put it, "
            "a profitable backtest is not proof of skill.\n"
            "- **No costs:** no trading costs, taxes or short-borrow fees.")
    footer()


@st.cache_data(show_spinner="Re-running the backtest across cutoffs…")
def robustness_grid(_panel, data_version, frozen):
    base = dict(frozen)
    rows = {}
    for cheap in (10, 20, 30, 50):
        row = {}
        for floor in (0, 25, 50, 75):
            s = {**base, "cheap_pct": cheap, "quality_floor": floor}
            excess = []
            for year in BACKTEST_YEARS:
                res = run_screen(_panel[year], s, backtest=True)
                universe = res["u"]["stock_return"].mean()
                excess.append(res["buy"]["stock_return"].mean() - universe)
            row[floor] = np.nanmean(excess) if not all(pd.isna(excess)) else np.nan
        rows[cheap] = row
    return pd.DataFrame(rows).T


# ============================================================================
# 17. PAGE: THE HORSE RACE (Chapter 7) AND THE COMPOSITE STUDIO (Chapter 8)
# ============================================================================
RACE_COLUMNS = {"Earnings_Yield": "Earnings yield", "Enterprise_Yield": "EBIT / TEV",
                "FCF_Yield": "FCF / TEV", "Gross_Profits_Yield": "Gross profit / TEV",
                "Book_Yield": "Book / market", "Normalized_Yield_2y": "Normalized EBIT / TEV (2 yrs)"}


@st.cache_data(show_spinner="Running the horse race…")
def cached_race(_panel, data_version, sectors, cap_range):
    s = {"sectors": list(sectors), "cap_range": cap_range}
    return horse_race(_panel, s, list(RACE_COLUMNS))


def page_horse():
    page_header("Chapters 7 and 8", "The Horse Race: which price ratio finds value?",
                "Chapter 7's test on my own universe. Each July, companies in scope are sorted into ten "
                "groups by one yield: group 1 is glamour (most expensive), group 10 is value (cheapest). Each "
                "group is held for a year in equal weights; bars show the average yearly return.")
    race = cached_race(PANEL, DATA_VERSION, tuple(settings["sectors"]), settings["cap_range"])
    if race.empty:
        st.info("Too few companies in scope for ten groups. Widen the universe in the sidebar.")
        return
    avg = race.groupby(["measure", "decile"])["return"].mean().unstack()
    summary = pd.DataFrame({
        "Value (group 10)": avg[10], "Glamour (group 1)": avg[1], "Value − glamour": avg[10] - avg[1],
        "Years tested": race.groupby("measure")["year"].nunique()}).reindex(list(RACE_COLUMNS)).dropna(how="all")
    winner = summary["Value − glamour"].idxmax()
    from plotly.subplots import make_subplots
    measures = list(summary.index)
    fig = make_subplots(rows=2, cols=3, subplot_titles=["<br>".join(textwrap.wrap(RACE_COLUMNS[m], 20))
                                                        for m in measures],
                        shared_yaxes=True, vertical_spacing=0.18, horizontal_spacing=0.04)
    shades = [COLORS["sell"]] * 2 + [COLORS["other"]] * 6 + [COLORS["buy"]] * 2
    for i, m in enumerate(measures):
        values = avg.loc[m].reindex(range(1, 11))
        fig.add_trace(go.Bar(x=list(range(1, 11)), y=values.values * 100, marker_color=shades,
                             marker_cornerradius=3, showlegend=False,
                             hovertemplate="group %{x}: %{y:.1f}% a year<extra>" + RACE_COLUMNS[m] + "</extra>"),
                      row=i // 3 + 1, col=i % 3 + 1)
    fig.update_yaxes(ticksuffix="%")
    fig.update_xaxes(dtick=1)
    st.plotly_chart(finish(fig, "Average yearly return by group: glamour (1, orange) → value (10, teal)", 560,
                           legend=False), width="stretch")
    k1, k2 = st.columns([1, 2])
    kpi(k1, "Winner on my universe", RACE_COLUMNS[winner],
        f"value beat glamour by {fmt_pct(summary.loc[winner, 'Value − glamour'], sign=True)} a year")
    with k2:
        st.dataframe(summary.rename(index=RACE_COLUMNS).apply(
            lambda col: [fmt_pct(v, sign=col.name == "Value − glamour") if col.name != "Years tested" else f"{v:.0f}"
                         for v in col]), width="stretch")
    st.caption("The book's horse race found EBIT/TEV the best single ratio over 40+ years. This sample has "
               "only three yearly observations per group, so a different winner is a reminder about sample "
               "size, not a refutation. Normalized EBIT needs two consecutive years, so it starts in 2024.")

    st.markdown("### Composite studio (Chapter 8)")
    st.caption("Chapter 8's composite: rank each chosen yield (1 = cheapest), add the ranks, then re-rank. "
               "The table shows today's 15 cheapest companies on your composite and where each one ranks "
               "on every single yield, so you can see how much the composite smooths.")
    pool = u[u["value_rank"].notna()].sort_values("value_rank").head(15)
    if pool.empty:
        st.info("Choose at least one yield in the sidebar.")
    else:
        ranks = pd.DataFrame({"Ticker": pool["ticker"], "Composite rank": pool["value_rank"]})
        everyone = u[~u["SELL"]] if settings["buy_guard"] else u
        for column, label in RACE_COLUMNS.items():
            if column == "Normalized_Yield_2y":
                column, label = f"Normalized_Yield_{settings['norm_years']}y", \
                    f"Normalized ({settings['norm_years']} yrs)"
            ranks[label] = everyone[column].rank(ascending=False, method="min").reindex(pool.index)
        light = THEME == "light"
        def shade(rank):   # plain CSS tints (no matplotlib on Streamlit Cloud): darker = cheaper
            if pd.isna(rank):
                return ""
            if rank <= 10:
                return f"background-color: {'#BFE0DC' if light else '#1F4A4F'}"
            return f"background-color: {'#E3F0EE' if light else '#22332F'}" if rank <= 50 else ""
        st.dataframe(ranks.style.format(precision=0, na_rep="n/a").map(shade, subset=list(ranks.columns[1:])),
                     hide_index=True, width="stretch")
        st.caption("Dark tint: a top-10 rank on that yield; light tint: top 50.")
    footer()


# ============================================================================
# 18. PAGE: SMART MONEY (Chapter 9)
# ============================================================================
def page_smart():
    page_header("Chapter 9 · Class 8", "Smart money: what are insiders, the company and short sellers doing?",
                "Class 8's four signals, read for today. Buybacks, insider buying and activists count toward a "
                "BUY; short interest is a SELL flag. No signal is used on both sides.")
    s = u
    if s.empty:
        st.warning("No companies match the sidebar filters.")
        return
    k1, k2, k3, k4 = st.columns(4)
    kpi(k1, "Shrinking share count", f"{int(s['Share_Change'].le(-settings['buyback_cut'] / 100).sum()):,}",
        f"down ≥ {settings['buyback_cut']:g}% in a year")
    kpi(k2, "Insiders net buying", f"{int(s['Insider_Net_Buyer'].eq(1).sum()):,}", "open market, 6 months")
    activist = s["Activist_13D"]
    kpi(k3, "Activist 13D filings", "n/a" if activist.isna().all() else f"{int(activist.ge(1).sum()):,}",
        "not collected (see note)" if activist.isna().all() else "last 12 months")
    kpi(k4, "Median short interest", fmt_pct(s["Short_Percent"].median()), "of shares outstanding")
    if activist.isna().all():
        st.caption("Activist 13D filings are not collected. Their only free source, SEC EDGAR, refuses automated requests that don't carry a personal contact email, and I chose not to share mine. The signal is left out rather than guessed, so the smart-money count uses the signals that have data.")

    fig = go.Figure()
    groups = {"Insiders buying": s["Insider_Net_Value"].gt(0), "Insiders selling": s["Insider_Net_Value"].lt(0),
              "No insider trades": s["Insider_Net_Value"].eq(0) | s["Insider_Net_Value"].isna()}
    colors = {"Insiders buying": COLORS["buy"], "Insiders selling": COLORS["sell"],
              "No insider trades": COLORS["other"]}
    for name, mask in groups.items():
        frame = s[mask & s["Share_Change"].notna() & s["Short_Percent"].notna()]
        fig.add_trace(go.Scatter(x=frame["Share_Change"].clip(-0.3, 0.3) * 100, y=frame["Short_Percent"] * 100,
                                 mode="markers", name=name, text=frame["ticker"], customdata=frame["Share_Change"] * 100,
                                 marker=dict(color=colors[name], size=10 if name != "No insider trades" else 6,
                                             opacity=0.9 if name != "No insider trades" else 0.35,
                                             symbol="circle" if name != "Insiders selling" else "diamond"),
                                 hovertemplate="%{text}: shares %{customdata:+.1f}%, short %{y:.1f}%<extra></extra>"))
    fig.add_vline(x=-settings["buyback_cut"], line_dash="dot", line_color=COLORS["ink2"])
    fig.add_hline(y=settings["short_pct"], line_dash="dot", line_color=COLORS["ink2"])
    fig.update_xaxes(title="Change in shares last year (%)", ticksuffix="%")
    fig.update_yaxes(title="Short interest (% of shares)", ticksuffix="%")
    st.plotly_chart(finish(fig, "The signal map: buybacks to the left, short sellers at the top", 480),
                    width="stretch")
    st.caption("Share changes beyond ±30% are drawn at the edge of the chart so the rest stays readable; "
               "hover for each company's exact figures.")

    st.markdown("### One company's signal radar")
    options = s.sort_values("current_market_cap", ascending=False)["ticker"].tolist()
    default = buy["ticker"].iloc[0] if len(buy) else options[0]
    pick = st.selectbox("Company", options, index=options.index(default), key="radar_pick",
                        format_func=lambda t: f"{t} · {s.loc[s['ticker'] == t, 'company_name'].iloc[0]}")
    row = s[s["ticker"] == pick].iloc[0]
    axes = {"Buybacks": 100 - percentile(s["Share_Change"]), "Insider buying": percentile(s["Insider_Net_Value"]),
            "Low short interest": 100 - percentile(s["Short_Percent"])}
    if s["Activist_13D"].notna().any():
        axes["Activist interest"] = (s["Activist_13D"].ge(1) * 100).where(s["Activist_13D"].notna())
    values = [axes[a][row.name] if pd.notna(axes[a][row.name]) else 0 for a in axes]
    medians = [axes[a].median() if axes[a].notna().any() else 0 for a in axes]
    radar = go.Figure()
    radar.add_trace(go.Scatterpolar(r=medians + medians[:1], theta=list(axes) + list(axes)[:1], name="Universe median",
                                    line=dict(color=COLORS["other"], dash="dash")))
    radar.add_trace(go.Scatterpolar(r=values + values[:1], theta=list(axes) + list(axes)[:1], name=pick,
                                    fill="toself", line=dict(color=COLORS["buy"], width=3), opacity=0.85))
    radar.update_layout(polar=dict(radialaxis=dict(range=[0, 100], gridcolor=COLORS["grid"]),
                                   angularaxis=dict(gridcolor=COLORS["grid"]), bgcolor="rgba(0,0,0,0)"))
    c1, c2 = st.columns([3, 2])
    radar = finish(radar, f"{pick}: percentile on each signal (100 = strongest)", 460)
    radar.update_layout(margin=dict(t=60, b=70, l=60, r=60),
                        legend=dict(orientation="h", y=-0.05, yanchor="top", x=0.5, xanchor="center"))
    c1.plotly_chart(radar, width="stretch")
    with c2:
        st.markdown(f"**Share change:** {fmt_pct(row['Share_Change'], sign=True)} over the latest fiscal year")
        buys, sells = row["insider_buys_6m"], row["insider_sells_6m"]
        md(f"**Insider open-market trades (6 months):** "
           + ("n/a" if pd.isna(buys) else
              f"{int(buys)} purchase{'s' if buys != 1 else ''} worth {fmt_money(row['insider_buy_value_6m'])}, "
              f"{int(sells)} sale{'s' if sells != 1 else ''} worth {fmt_money(row['insider_sell_value_6m'])}"))
        st.markdown(f"**Short interest:** {fmt_pct(row['Short_Percent'])} of shares, "
                    f"{fmt_num(row['Days_To_Cover'], 1)} days to cover")
        st.markdown(f"**Activist 13D filings (12 months):** "
                    f"{'not collected (see the note above)' if pd.isna(row['Activist_13D']) else int(row['Activist_13D'])}")
        st.caption("Only open-market purchases and sales count (Class 8: non-routine trades). Grants, option "
                   "exercises, gifts and tax withholding are routine and left out. Source: Yahoo Finance → "
                   "Holders → Insider Transactions.")

    t1, t2, t3 = st.columns(3)
    with t1:
        st.markdown("**Biggest insider buyers**")
        ledger_table(s[s["Insider_Net_Value"].gt(0)].nlargest(8, "Insider_Net_Value"),
                     {"ticker": "Ticker", "Insider_Net_Value": "Net bought"}, {"Insider_Net_Value": "money"})
    with t2:
        st.markdown("**Biggest buybacks**")
        ledger_table(s.nsmallest(8, "Share_Change"), {"ticker": "Ticker", "Share_Change": "Shares"},
                     {"Share_Change": "pct"})
    with t3:
        st.markdown("**Most shorted**")
        ledger_table(s.nlargest(8, "Short_Percent"), {"ticker": "Ticker", "Short_Percent": "Short %",
                                                      "Days_To_Cover": "Days"},
                     {"Short_Percent": "pct", "Days_To_Cover": "num"})
    footer()


# ============================================================================
# 19. PAGE: MAGIC FORMULA VS QUANTITATIVE VALUE (Chapter 11)
# ============================================================================
@st.cache_data(show_spinner="Backtesting the Magic Formula and its two halves…")
def cached_mf_study(_panel, data_version, frozen):
    base = dict(frozen)
    variants = {
        "QV (my settings)": {**base, "buy_rank": BUY_RANKINGS[0]},
        "Magic Formula": {**base, "buy_rank": BUY_RANKINGS[1], "buy_guard": False},
        "EBIT/TEV only": {**base, "yields": ["Enterprise_Yield"], "cheap_pct": 100, "fscore_min": 0,
                          "quality_floor": 0, "min_signals": 0, "buy_rank": BUY_RANKINGS[2], "buy_guard": False},
    }
    out = {name: run_backtest(_panel, s) for name, s in variants.items()}
    roc_paths = []
    last_month = max(c for c in _panel[LIVE_YEAR].columns if c.startswith("m20"))
    for year, m in _panel.items():
        scope = run_screen(m, base, backtest=True)["u"]
        picks = scope.dropna(subset=["MF_ROC", "stock_return"]).sort_values(
            ["MF_ROC", "ticker"], ascending=[False, True]).head(base["buy_n"])
        roc_paths.append(holding_path(m, picks["ticker"], year, month_columns(year, last_month)))
    return out, chain(roc_paths)[0]


def page_mf():
    page_header("Chapter 11 · Class 10", "Magic Formula vs Quantitative Value",
                "Greenblatt's Magic Formula ranks on two things: return on capital (quality) and EBIT/TEV "
                "(price). Chapter 11 asks which half does the work, and what the formula misses.")
    mf_settings = {**settings, "buy_rank": BUY_RANKINGS[1], "buy_guard": False}
    qv_settings = {**settings, "buy_rank": BUY_RANKINGS[0]}
    mf = run_screen(MEASURES, mf_settings)["buy"]
    qv = run_screen(MEASURES, qv_settings)["buy"]
    both = sorted(set(mf["ticker"]) & set(qv["ticker"]))
    k1, k2, k3 = st.columns(3)
    kpi(k1, "In both top lists", f"{len(both)} of {settings['buy_n']}", ", ".join(both[:6]) or "no overlap")
    mf_flags = int(mf["SELL"].sum()) if "SELL" in mf else 0
    kpi(k2, "MF names on my SELL list", f"{mf_flags}", "no red-flag check in MF")
    kpi(k3, "Average F-score: MF vs QV", f"{fmt_num(mf['F_Score'].mean(), 1)} vs {fmt_num(qv['F_Score'].mean(), 1)}")
    c1, c2 = st.columns(2)
    for column, frame, title in ((c1, mf, "Magic Formula top list"), (c2, qv, "Quantitative Value top list")):
        with column:
            st.markdown(f"**{title}**")
            ledger_table(frame, {"ticker": "Ticker", "MF_ROC": "ROC", "Enterprise_Yield": "EBIT/TEV",
                                 "F_Score": "F", "red_flags": "Red flags"},
                         {"MF_ROC": "pct", "Enterprise_Yield": "pct", "F_Score": "int", "red_flags": "int"},
                         height=320)
    study, roc_wealth = cached_mf_study(PANEL, DATA_VERSION, FROZEN)
    wealth = {name: res[1]["BUY"] for name, res in study.items()}
    wealth["ROC only"] = roc_wealth
    wealth["Universe"] = study["Magic Formula"][1]["Universe"]
    fig = go.Figure()
    style = {"QV (my settings)": (COLORS["buy"], "solid"), "Magic Formula": (COLORS["sell"], "solid"),
             "EBIT/TEV only": (COLORS["ink"], "dash"), "ROC only": (COLORS["ink2"], "dot"),
             "Universe": (COLORS["other"], "dash")}
    for name, w in wealth.items():
        w = w.dropna()
        x = pd.to_datetime([k[1:].replace("_", "-") for k in w.index]) + pd.offsets.MonthEnd(0)
        fig.add_trace(go.Scatter(x=x, y=w.values, name=name, line=dict(color=style[name][0], dash=style[name][1],
                                 width=3 if name in ("Magic Formula", "QV (my settings)") else 2)))
    fig.update_yaxes(tickprefix="$")
    st.plotly_chart(finish(fig, "Growth of $1 since July 2023: the formula and its two halves", 440),
                    width="stretch")
    yearly = pd.DataFrame({name: res[0].set_index("Year")["BUY"] for name, res in study.items()})
    st.dataframe(yearly.apply(lambda col: col.map(lambda v: fmt_pct(v, sign=True))), width="stretch")
    st.markdown("### What Chapter 11 warns about, checked on this universe")
    roc_end = roc_wealth.dropna().iloc[-1] if roc_wealth.notna().any() else np.nan
    ey_end = study["EBIT/TEV only"][1]["BUY"].dropna().iloc[-1]
    md(
        f"- **Which half does the work?** $1 in the top {settings['buy_n']} by return on capital alone grew to "
        f"${roc_end:,.2f}; by EBIT/TEV alone to ${ey_end:,.2f}. The book finds the price half carries the "
        "formula; the quality half adds little on its own.\n"
        f"- **No forensic check:** {mf_flags} of the formula's top names carry enough accounting red flags to be "
        "SELL candidates here. Quantitative Value screens those out first.\n"
        "- **One-year quality:** return on capital uses a single year, so a cyclical peak looks like a great "
        "business. My quality score averages several course measures (GPA, CFOA, Max-Margin, F-score).")
    footer()


# ============================================================================
# 20. PAGE: FUND BUILDER (Class 10 portfolio pitch)
# ============================================================================
def stock_reasons(row):
    """Two quantitative reasons from different dimensions and one key risk (Class 10 brief)."""
    reasons = []
    value = max(((row.get(c), YIELDS[c]) for c in ("Enterprise_Yield", "FCF_Yield", "Earnings_Yield")
                 if pd.notna(row.get(c))), default=None)
    if value:
        reasons.append(f"Value: {value[1]} of {fmt_pct(value[0])}")
    if pd.notna(row.get("quality_score")):
        reasons.append(f"Quality: score {row['quality_score']:.0f}/100 (F-score {fmt_num(row.get('F_Score'), 0)})")
    elif pd.notna(row.get("F_Score")):
        reasons.append(f"Strength: F-score {row['F_Score']:.0f}/9")
    if pd.notna(row.get("Share_Change")) and row["Share_Change"] < 0:
        reasons.append(f"Smart money: share count down {fmt_pct(-row['Share_Change'])}")
    risks = []
    if pd.notna(row.get("Short_Percent")) and row["Short_Percent"] > 0.05:
        risks.append(f"{fmt_pct(row['Short_Percent'])} of shares are sold short")
    if pd.notna(row.get("Altman_Z")) and row["Altman_Z"] < ALTMAN_ORIGINAL:
        zone = "distress zone" if row["Altman_Z"] < ALTMAN_DISTRESS else "grey zone"
        risks.append(f"Altman Z {row['Altman_Z']:.2f} is in the {zone}")
    if pd.notna(row.get("STA")) and row.get("STA_pct", 0) > 75:
        risks.append("earnings rely more on accruals than most peers")
    risks.append(f"sector concentration in {row.get('sector', 'its sector')}")
    return reasons[:2], risks[0]


def page_fund():
    page_header("Class 10 · portfolio pitch", "Fund Builder: five stocks, one strategy",
                "The Class 10 brief: exactly five long positions, 10–35% each, 100% in total; compare your "
                "weights with 20% in each; show return, volatility, drawdown, sector exposure and correlations.")
    candidates = buy["ticker"].tolist() or u.sort_values("value_rank")["ticker"].dropna().tolist()
    pickable = candidates + [t for t in u.sort_values("value_rank")["ticker"] if t not in candidates]
    c1, c2 = st.columns([1, 2])
    name = c1.text_input("Fund name", "Ledger Value Partners", key="fund_name")
    pitch = c2.text_input("Strategy in one sentence",
                          "Cheap, cash-generative small caps with clean accounts and shrinking share counts.",
                          key="fund_pitch")
    picks = st.multiselect("Five holdings (from my BUY list first)", pickable, default=pickable[:5],
                           max_selections=5, key="fund_picks")
    if len(picks) != 5:
        st.info("Choose exactly five companies.")
        return
    cols = st.columns(5)
    start = [30, 25, 20, 15, 10]          # the Class 9 worked example's weights, as a starting point
    weights = {t: cols[i].number_input(t, 10, 35, start[i], 1, key=f"w_{t}") / 100 for i, t in enumerate(picks)}
    total = sum(weights.values())
    if abs(total - 1) > 1e-9:
        st.warning(f"Weights add up to {total:.0%}; they must total exactly 100%.")
        return
    returns = monthly_returns(RAW, picks).iloc[-36:]
    mine, wealth_mine = portfolio_stats(returns, weights)
    equal, wealth_equal = portfolio_stats(returns, {t: 0.2 for t in picks})
    rows = u.set_index("ticker").reindex(picks)
    sectors = pd.Series(weights).groupby(rows["sector"]).sum().sort_values(ascending=False)
    corr = returns.dropna().corr()
    avg_corr = corr.where(~np.eye(5, dtype=bool)).stack().mean()
    k = st.columns(4)
    kpi(k[0], "Annualized return", fmt_pct(mine.get("Annualized return"), sign=True),
        f"equal weight {fmt_pct(equal.get('Annualized return'), sign=True)}")
    kpi(k[1], "Annualized volatility", fmt_pct(mine.get("Annualized volatility")),
        f"equal weight {fmt_pct(equal.get('Annualized volatility'))}")
    kpi(k[2], "Max drawdown", fmt_pct(mine.get("Max drawdown")), f"equal weight {fmt_pct(equal.get('Max drawdown'))}")
    kpi(k[3], "Largest sector", f"{sectors.iloc[0]:.0%}", f"{sectors.index[0]} · avg corr {avg_corr:.2f}")
    st.caption(f"Monthly returns over the last {mine.get('Months of history', 0)} months with every holding "
               "listed, weights rebalanced monthly; past results only (Class 10 asks for historical evidence).")
    c1, c2 = st.columns([3, 2])
    fig = go.Figure()
    for label, w, color, dash in (("My weights", wealth_mine, COLORS["buy"], "solid"),
                                  ("Equal weights", wealth_equal, COLORS["ink2"], "dash")):
        fig.add_trace(go.Scatter(x=w.index, y=w.values, name=label, line=dict(color=color, dash=dash, width=3)))
    fig.update_yaxes(tickprefix="$")
    c1.plotly_chart(finish(fig, "Growth of $1: my weights vs equal weights", 380), width="stretch")
    heat = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1,
                                colorscale=[[0, COLORS["buy"]], [0.5, "#F4EFE4" if THEME == "light" else "#26302B"],
                                            [1, COLORS["sell"]]], texttemplate="%{z:.2f}", showscale=False))
    c2.plotly_chart(finish(heat, "Return correlations (lower = more diversifying)", 380, legend=False, wrap=24),
                    width="stretch")
    st.markdown("### The pitch, stock by stock")
    lines = [f"# {name}", f"_{pitch}_", ""]
    for t in picks:
        row = rows.loc[t]
        reasons, risk = stock_reasons(row)
        corr_others = corr[t].drop(t).mean()
        role = ("diversifier" if corr_others == corr.where(~np.eye(5, dtype=bool)).mean().min()
                else "core position" if weights[t] == max(weights.values()) else "supporting position")
        st.markdown(f"**{t} · {row['company_name']}** ({weights[t]:.0%}, {role}) — "
                    + "; ".join(reasons) + f". **Key risk:** {risk}.")
        lines.append(f"- **{t}** ({weights[t]:.0%}, {role}): " + "; ".join(reasons) + f". Key risk: {risk}.")
    lines += ["", f"Annualized return {fmt_pct(mine.get('Annualized return'))} vs equal weight "
                  f"{fmt_pct(equal.get('Annualized return'))}; volatility {fmt_pct(mine.get('Annualized volatility'))}; "
                  f"max drawdown {fmt_pct(mine.get('Max drawdown'))}; largest sector {sectors.index[0]} "
                  f"{sectors.iloc[0]:.0%}. Rule {RULE_ID}."]
    st.download_button("Download the fund one-pager (Markdown)", "\n".join(lines), "fund_pitch.md", "text/markdown")
    footer()


# ============================================================================
# 21. PAGE: BLIND DRAFT (Class 9 challenge: commit before you see the answer)
# ============================================================================
def page_blind():
    year = 2025
    page_header("Chapter 10 · Class 9", "Blind Draft: pick five before you see the future",
                f"The Class 9 challenge on my universe. These are twelve anonymous companies exactly as an investor "
                f"saw them on July 1, {year}: statements at least six months old, prices from that day. Pick five, "
                f"weight them, lock the portfolio, then reveal what happened through June 30, {year + 1}.")
    m = PANEL[year]
    res = run_screen(m, settings, backtest=True)
    pool = res["buy"]["ticker"].tolist()
    if len(pool) < 12:
        rest = res["u"].sort_values("value_rank")["ticker"].dropna()
        pool += [t for t in rest if t not in pool][:12 - len(pool)]
    pool = pool[:12]
    order = sorted(pool, key=lambda t: hashlib.sha256((RULE_ID + t).encode()).hexdigest())
    ids = {f"L{i + 1:02d}": t for i, t in enumerate(order)}
    rows = m.set_index("ticker")
    cards = pd.DataFrame({
        "ID": list(ids),
        "EBIT/TEV": [rows.loc[t, "Enterprise_Yield"] for t in ids.values()],
        "FCF/TEV": [rows.loc[t, "FCF_Yield"] for t in ids.values()],
        "E/P": [rows.loc[t, "Earnings_Yield"] for t in ids.values()],
        "GPA": [rows.loc[t, "GPA"] for t in ids.values()],
        "STA": [rows.loc[t, "STA"] for t in ids.values()],
        "F-score": [rows.loc[t, "F_Score"] for t in ids.values()],
        "Shares (1 yr)": [rows.loc[t, "Share_Change"] for t in ids.values()],
    })
    pct_cols = ["EBIT/TEV", "FCF/TEV", "E/P", "GPA", "STA", "Shares (1 yr)"]
    shown = cards.copy()
    shown[pct_cols] = shown[pct_cols] * 100
    st.dataframe(shown, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(c, format="%.1f%%") for c in pct_cols}
                 | {"F-score": st.column_config.NumberColumn("F-score", format="%d")})
    locked = st.session_state.get("blind_lock")
    if not locked:
        chosen = st.multiselect("Your five IDs", list(ids), max_selections=5, key="blind_ids")
        cols = st.columns(5)
        weights = {i: cols[n].number_input(i, 1, 100, 20, 1, key=f"bw_{i}") / 100 for n, i in enumerate(chosen)}
        ready = len(chosen) == 5 and abs(sum(weights.values()) - 1) < 1e-9
        st.caption("Five distinct IDs and positive weights that total 100%, as in the class workbook.")
        if st.button("Lock my portfolio", type="primary", disabled=not ready, key="blind_lock_btn"):
            st.session_state["blind_lock"] = {"weights": weights,
                                              "time": pd.Timestamp.now(tz="America/Halifax").strftime("%Y-%m-%d %H:%M")}
            st.rerun()
        return
    weights = locked["weights"]
    st.success(f"Locked at {locked['time']} (Halifax time). No changes after the reveal.")
    returns = {i: rows.loc[ids[i], "stock_return"] for i in ids}
    portfolio = sum(w * returns[i] for i, w in weights.items())
    sp = BENCH["series"]["^SP500TR"]
    benchmark = sp["exit"][str(year)] / sp["entry"][str(year)] - 1
    k1, k2, k3 = st.columns(3)
    kpi(k1, "Your portfolio", fmt_pct(portfolio, sign=True), f"ending ${1_000_000 * (1 + portfolio):,.0f} on $1M")
    kpi(k2, "S&P 500 total return", fmt_pct(benchmark, sign=True), f"difference {fmt_pct(portfolio - benchmark, sign=True)}")
    kpi(k3, "All twelve, equal weight", fmt_pct(np.nanmean(list(returns.values())), sign=True))
    reveal = pd.DataFrame({"ID": list(ids), "Ticker": list(ids.values()),
                           "Company": [rows.loc[t, "company_name"] for t in ids.values()],
                           "Your weight": [weights.get(i, 0.0) for i in ids],
                           "Return Jul 2025–Jun 2026": [returns[i] for i in ids]})
    reveal["Contribution"] = reveal["Your weight"] * reveal["Return Jul 2025–Jun 2026"]
    shown = reveal.copy()
    for c in ("Your weight", "Return Jul 2025–Jun 2026", "Contribution"):
        shown[c] = shown[c] * 100
    st.dataframe(shown, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(c, format="%.1f%%")
                                for c in ("Your weight", "Return Jul 2025–Jun 2026", "Contribution")})
    st.markdown("**Debrief (Class 9):** which ratio drove your largest weight? Did one stock decide the result? "
                "Would the same rule work again next year? One profitable year is not proof of skill.")
    if st.button("Start a new draft", key="blind_reset"):
        del st.session_state["blind_lock"]
        st.rerun()
    footer()


# ============================================================================
# 22. PAGE: TEAR SHEET (any company, every chapter)
# ============================================================================
def page_tear():
    page_header("Every chapter, one company", "Tear sheet")
    if u.empty:
        st.warning("No companies match the sidebar filters.")
        return
    options = u.sort_values("current_market_cap", ascending=False)["ticker"].tolist()
    default = buy["ticker"].iloc[0] if len(buy) else options[0]
    pick = st.selectbox("Company", options, index=options.index(default), key="tear_pick",
                        format_func=lambda t: f"{t} · {u.loc[u['ticker'] == t, 'company_name'].iloc[0]}")
    row = u[u["ticker"] == pick].iloc[0]
    st.markdown(f"### {row['company_name']} ({pick})")
    md(f"{row['sector']} · {row['industry']} · market cap {fmt_money(row['current_market_cap'])} · "
       f"latest fiscal year ended {str(row['fiscal_period_end'])[:10]}", caption=True)
    if isinstance(row.get("business_summary"), str):
        st.markdown(f"<div class='vl-note'>{row['business_summary']}…</div>", unsafe_allow_html=True)
    verdict = "BUY" if row["BUY"] else ("SELL" if row["SELL"] else "No call")
    flags = " ".join(("🟥 " if row[f] else "⬜ ") + label for f, label in SELL_FLAGS.items())
    st.markdown(f"**Verdict: {verdict}** · SELL flags: {flags}")
    steps = [("Avoid", not row["SELL"]),
             ("Cheap", pd.notna(row["value_rank"]) and row["value_pct"] >= 100 - settings["cheap_pct"]),
             ("Durable", pd.notna(row["quality_score"]) and row["quality_score"] >= settings["quality_floor"]
              and (pd.notna(row["F_Score"]) and row["F_Score"] >= settings["fscore_min"])),
             ("Smart money", pd.notna(row["confirmed_signals"]) and row["confirmed_signals"] >= settings["min_signals"]), ("BUY list", row["BUY"])]
    st.markdown("**BUY ladder:** " + " → ".join(("✅ " if ok else "✖️ ") + name for name, ok in steps))
    k = st.columns(4)
    kpi(k[0], "EBIT / TEV", fmt_pct(row["Enterprise_Yield"]), f"FCF/TEV {fmt_pct(row['FCF_Yield'])}")
    kpi(k[1], "Quality score", fmt_num(row["quality_score"], 0), f"F-score {fmt_num(row['F_Score'], 0)}")
    kpi(k[2], "STA / SNOA", fmt_pct(row["STA"]), f"SNOA {fmt_pct(row['SNOA'], 0)}")
    kpi(k[3], "Altman Z", fmt_num(row["Altman_Z"]), row["Altman_zone"] or "n/a")
    c1, c2 = st.columns(2)
    prices = RAW.set_index("ticker").loc[pick, [c for c in RAW.columns if c.startswith("m20")]]
    months = pd.to_datetime([c[1:].replace("_", "-") for c in prices.index])
    sp = pd.Series([BENCH["series"]["^SP500TR"]["monthly"].get(c[1:].replace("_", "-")) for c in prices.index],
                   index=months, dtype=float)
    stock = pd.Series(prices.values, index=months, dtype=float)
    start = stock.first_valid_index()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=stock.index, y=stock / stock[start] * 100, name=pick, line=dict(color=COLORS["buy"], width=3)))
    fig.add_trace(go.Scatter(x=sp.index, y=sp / sp[start] * 100, name="S&P 500 TR", line=dict(color=COLORS["ink2"], dash="dash")))
    c1.plotly_chart(finish(fig, "Total return, rebased to 100", 360), width="stretch")
    years = [str(row["fiscal_period_end" + y])[:4] for y in YEARS]
    ebit = [row["ebit" + y] for y in YEARS]
    bars = go.Figure(go.Bar(x=years[::-1], y=np.array(ebit[::-1], dtype=float) / 1e6, marker_color=COLORS["buy"],
                            marker_cornerradius=3, name="EBIT"))
    norm = row.get(f"Normalized_EBIT_{settings['norm_years']}y")
    if pd.notna(norm):
        bars.add_hline(y=norm / 1e6, line_dash="dash", line_color=COLORS["sell"],
                       annotation_text=f"{settings['norm_years']}-yr normalized", annotation_position="top left")
    bars.update_yaxes(title="EBIT ($M)")
    c2.plotly_chart(finish(bars, "EBIT by fiscal year (Chapter 8 normalizing)", 360, legend=False), width="stretch")
    st.markdown("**Piotroski F-score checklist (Chapter 6)**")
    names = ["ROA > 0", "CFO > 0", "ROA improved", "CFO > ROA (accruals)", "Leverage fell", "Liquidity rose",
             "No net share issuance", "Gross margin rose", "Asset turnover rose"]
    st.markdown(" · ".join(("✅ " if row[s] == 1 else "✖️ " if row[s] == 0 else "❔ ") + n
                           for s, n in zip(F_SIGNALS, names)))
    footer()


# ============================================================================
# 23. PAGE: INVESTMENT CASE (my written conclusions, with live evidence)
# ============================================================================
def page_case():
    page_header("My conclusion", "Investment case",
                "The conclusion is my own writing about the screen at my default settings. Everything under it is "
                "calculated live, so it follows the sidebar.")
    st.markdown(f"<div class='vl-essay'><p>{html.escape(CONCLUSION, quote=False)}</p></div>",
                unsafe_allow_html=True)

    st.markdown("### Checking my conclusion against the data")
    if set(buy["ticker"]) != set(BASELINE["buy"]) or set(sell["ticker"]) != set(BASELINE["sell"]):
        st.info("The sidebar has changed the lists, so the numbers below describe your settings while my "
                "conclusion describes my defaults. Press **Reset: Gray & Carlisle QV** to compare like with like.")
    health = sell[sell["sector"].eq("Healthcare")]
    k1, k2, k3, k4 = st.columns(4)
    kpi(k1, "BUY sectors", f"{buy['sector'].nunique()}", f"across {len(buy)} BUY names")
    kpi(k2, "SELL in Healthcare", f"{len(health)} of {len(sell)}",
        f"Healthcare is {fmt_pct(u['sector'].eq('Healthcare').mean(), 0)} of all screened")
    kpi(k3, "Beneish flag (Healthcare SELL)", f"{int(health['flag_PMAN'].sum())} of {len(health)}",
        "the manipulation measure (Ch 3)")
    kpi(k4, "Smart-money signal (BUY)", f"{int(buy['confirmed_signals'].ge(1).sum())} of {len(buy)}",
        f"{fmt_pct(u['confirmed_signals'].ge(1).mean(), 0)} of all screened")
    if len(sell):
        groups = {"Healthcare": health, "Other sectors": sell[~sell["sector"].eq("Healthcare")]}
        fig = go.Figure()
        for (name, frame), color in zip(groups.items(), (COLORS["sell"], COLORS["other"])):
            if frame.empty:
                continue
            fig.add_trace(go.Bar(
                y=list(SELL_FLAGS.values()), x=[100 * frame[f].mean() for f in SELL_FLAGS], orientation="h",
                name=f"{name} ({len(frame)})", marker_color=color, marker_cornerradius=4,
                text=[f"{int(frame[f].sum())} of {len(frame)}" for f in SELL_FLAGS], textposition="outside",
                cliponaxis=False, hovertemplate="%{y}: %{x:.0f}% of " + name + " SELL names<extra></extra>"))
        fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08)
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(range=[0, 118], tickvals=[0, 25, 50, 75, 100],
                         ticktext=["0%", "25%", "50%", "75%", "100%"], title="Share of the group with the flag")
        fig = finish(fig, "Which red flags put the Healthcare names on the SELL list?", 400)
        fig.update_layout(margin_l=16 + 7 * max(len(label) for label in SELL_FLAGS.values()))
        st.plotly_chart(fig, width="stretch")
    if len(health):
        counts = {label: int(health[flag].sum()) for flag, label in SELL_FLAGS.items()}
        ranked = sorted(counts, key=counts.get, reverse=True)
        md(f"Of the {len(health)} Healthcare SELL names, {int(health['industry'].eq('Biotechnology').sum())} are "
           f"biotechnology companies and {int(health['net_income'].lt(0).sum())} reported a net loss in their latest "
           f"year. Their most common flags are {ranked[0]} ({counts[ranked[0]]} of {len(health)}) and {ranked[1]} "
           f"({counts[ranked[1]]}); the least common is {ranked[-1]} ({counts[ranked[-1]]}).", caption=True)

    for side, frame in (("BUY", buy), ("SELL", sell)):
        st.markdown(f"### Today's top {side} names")
        if side == "BUY":
            st.caption("The evidence for the current top three on each side. Open the Tear Sheet (Screens → Tear "
                       "Sheet) for every chapter's measures on any company.")
        if frame.empty:
            st.info(f"No {side} names with the current settings.")
            continue
        for rank, (_, row) in enumerate(frame.head(3).iterrows(), start=1):
            with st.expander(f"{rank} · {row['company_name']} ({row['ticker']}) · {row['sector']}",
                             expanded=rank == 1):
                if side == "BUY":
                    signals = [label for column, label in SIGNALS.items() if row[column] == 1]
                    st.caption("Smart-money signals: " + (", ".join(signals) if signals else "none confirmed"))
                else:
                    raised = [label for flag, label in SELL_FLAGS.items() if row[flag]]
                    st.caption(f"Red flags ({len(raised)} of 5): " + ", ".join(raised))
                cells = [cell for _ in range(2) for cell in st.columns(3)]
                facts = ([("EBIT/TEV", fmt_pct(row["Enterprise_Yield"])), ("FCF/TEV", fmt_pct(row["FCF_Yield"])),
                          ("Quality", fmt_num(row["quality_score"], 0)), ("F-score", fmt_num(row["F_Score"], 0)),
                          ("Share change", fmt_pct(row["Share_Change"], sign=True)),
                          ("Short %", fmt_pct(row["Short_Percent"]))] if side == "BUY" else
                         [("STA", fmt_pct(row["STA"])), ("SNOA", fmt_pct(row["SNOA"], 0)),
                          ("PROBM", fmt_num(row["PROBM_used"])), ("Altman Z", fmt_num(row["Altman_Z"])),
                          ("Short %", fmt_pct(row["Short_Percent"])),
                          ("Market cap", fmt_money(row["current_market_cap"]))])
                for cell, (label, value) in zip(cells, facts):
                    cell.metric(label, value)
    footer()


# ============================================================================
# 24. PAGE: METHODOLOGY
# ============================================================================
def formula_checks():
    """Re-run the slides' worked examples through this app's own functions."""
    def run(values):
        frame = pd.DataFrame([{**dict.fromkeys(RAW.columns, np.nan), "ticker": "CHECK",
                               "sector": "Consumer Defensive", "share_units_ok": True, **values}])
        return compute_measures(frame).iloc[0]
    y = run(dict(net_income=219_000, current_market_cap=11_377_000, ebit=652_000,
                 current_debt_and_capital_lease_obligation=831_000,
                 long_term_debt_and_capital_lease_obligation=7_026_000, cash_and_cash_equivalents=291_000,
                 operating_cash_flow=2_099_000, capital_expenditure=-863_000, total_revenue=32_167_000,
                 cost_of_revenue=23_469_000))
    sc = run(dict(ordinary_shares_number=230_350, ordinary_shares_number_prev=238_615,
                  shares_todays_basis=230_350, shares_todays_basis_prev=238_615,
                  fiscal_period_end="2025-05-03", fiscal_year=2025, fiscal_period_end_prev="2024-05-04",
                  fiscal_year_prev=2024))
    e = run(dict(gross_profit=8_070.4, total_assets=16_790.3, net_income=762.6, operating_cash_flow=2_074.3,
                 total_assets_prev=16_483.7, fiscal_period_end="2024-05-04", fiscal_year=2024,
                 fiscal_period_end_prev="2023-05-06", fiscal_year_prev=2023))
    checks = [("Ch 7 · Empire earnings yield", "2%", y["Earnings_Yield"], 0, 0.02),
              ("Ch 7 · Empire EBIT / TEV", "3.4%", y["Enterprise_Yield"], 1, 0.034),
              ("Ch 7 · Empire FCF / TEV", "6.5%", y["FCF_Yield"], 1, 0.065),
              ("Ch 7 · Empire gross profit / TEV", "45.9%", y["Gross_Profits_Yield"], 1, 0.459),
              ("Ch 9 · Empire change in shares", "−3.5%", sc["Share_Change"], 1, -0.035),
              ("Ch 10 · Empire GPA", "48.07%", e["GPA"], 2, 0.4807),
              ("Ch 10 · Empire STA", "−7.81%", e["STA"], 2, -0.0781),
              ("Ch 10 · Empire ROA on opening assets", "4.63%", e["ROA"], 2, 0.0463)]
    return pd.DataFrame([{"Check": c, "Slide": slide, "This app": fmt_pct(v, d),
                          "Match": "✓" if pd.notna(v) and round(v * 100, d) == round(t * 100, d) else "✗"}
                         for c, slide, v, d, t in checks])


def page_method():
    page_header("How the ledger is kept", "Methodology & data")
    st.markdown("### Rule 2: the two sides share no measure")
    st.dataframe(pd.DataFrame({
        "Side": ["SELL", "SELL", "SELL", "BUY", "BUY", "BUY", "BUY"],
        "Chapter": ["3", "4", "9", "7 – 8", "2, 5, 6", "9", "11"],
        "Measures": ["STA, SNOA, Beneish PROBM", "Altman Z", "Short interest (% of shares)",
                     "E/P, EBIT/TEV, FCF/TEV, GP/TEV, B/M, normalized EBIT/TEV (composite)",
                     "GPA, CFOA, Max-Margin, F-score", "Buybacks, open-market insider buying, 13D activists",
                     "Magic Formula: return on capital + EBIT/TEV (alternative ranking)"]}),
        hide_index=True, width="stretch")
    st.caption("The F-score includes an accrual test (CFO > ROA), one of nine signals; it is disclosed here.")
    st.markdown("### Chapter 10's three clocks")
    st.markdown(steps_html([
        ("1 · Reporting", 6, "A fiscal year counts only once 6 calendar months have passed (CHAPTER10_DATA.md)."),
        ("2 · Formation", 1, "July 1: rank with what was known, buy at the first close on or after July 1."),
        ("3 · Outcome", 12, "Hold to the last close on or before June 30; adjusted prices include dividends."),
    ]), unsafe_allow_html=True)
    st.markdown("### Formulas")
    st.latex(r"\text{TEV} = \text{Market cap} + \text{Current debt \& leases} + \text{LT debt \& leases} - \text{Cash}")
    st.latex(r"\frac{E}{P},\quad \frac{\text{EBIT}}{\text{TEV}},\quad \frac{\text{CFO}-|\text{CapEx}|}{\text{TEV}},"
             r"\quad \frac{\text{Revenue}-\text{COGS}}{\text{TEV}},\quad \frac{\text{Book equity}}{\text{Market cap}}")
    st.latex(r"\text{Normalized EBIT}_n = \tfrac{1}{n}\sum_{t=0}^{n-1}\text{EBIT}_{t},\qquad "
             r"\text{Composite} = \text{rank}\Big(\sum_k \text{rank}(\text{yield}_k)\Big)")
    st.latex(r"\text{STA} = \frac{NI - CFO}{TA},\qquad \text{SNOA} = \frac{(TA-\text{Cash}) - (TA - \text{Debt} - MI - PS - CE)}{TA}")
    st.latex(r"Z = 0.012X_1 + 0.014X_2 + 0.033X_3 + 0.006X_4 + 0.999X_5 \quad(X_1..X_4 \text{ in \% points})")
    st.latex(r"\text{Share change} = \frac{\text{Shares}_t - \text{Shares}_{t-1}}{\text{Shares}_{t-1}},\qquad "
             r"\text{Short \%} = \frac{\text{Shares short}}{\text{Shares outstanding}}")
    st.latex(r"\text{ROC}_{\text{Greenblatt}} = \frac{\text{EBIT}}{(CA - \text{Cash} - (CL - \text{ST debt})) + \text{Net PP\&E}}")
    st.latex(r"\text{CAGR} = \Big(\tfrac{V_{end}}{V_{start}}\Big)^{1/\text{years}} - 1,\quad "
             r"\text{Sharpe} = \frac{\bar r - r_f}{\sigma}\sqrt{12},\quad R_p - R_f = \alpha + \beta (R_m - R_f) + \varepsilon")
    st.markdown("### Formula checks against the slides")
    st.dataframe(formula_checks(), hide_index=True, width="stretch")
    st.caption("The same functions match the instructor's Chapter 2, 3, 5, 6 and 7 notebooks to 12 decimal "
               "places, and my backtest engine reproduces his Chapter 10 notebook's four strategies exactly "
               "(automated tests).")
    st.markdown("### Data")
    excluded = MEASURES["exclusion_reason"].value_counts()
    md(
        f"- **Source:** Yahoo Finance through yfinance, pulled {BENCH['pulled_on']}; five annual statements per "
        "company (Yahoo's fifth year is nearly empty, so four are used), month-end adjusted closes since June "
        "2021, and the closes on each July formation date. A share count that falls by more than half in one "
        "year is treated as a reorganization that Yahoo's split history missed, not as a buyback.\n"
        "- **Universe:** the instructor's screener query (US-listed, NYSE and Nasdaq, non-financial) for "
        "companies from $150M to $10B, minus every company in my short app, preferred shares and duplicate "
        f"share classes. {len(MEASURES):,} companies in the file, {len(USABLE):,} usable.\n"
        "- **Benchmarks:** S&P 500 total-return index (as in Class 9), the iShares S&P Small-Cap ETF as a "
        "small-cap total-return proxy, and 13-week T-bills for excess returns.\n"
        "- **Activist filings (Chapter 9):** not collected. SEC EDGAR, the only free source of Schedule 13D "
        "filings, refuses automated requests without a personal contact email, and I chose not to share mine. "
        "The smart-money step uses the signals that have data (buybacks and insider buying).\n"
        "- **Missing data:** never treated as zero. A missing input can't raise a SELL flag, and a company "
        "can't pass a BUY step without the data that step needs: a value rank, a quality score (at least 3 of its "
        "4 parts) and a complete F-score. "
        "The backtest skips a step in a year when fewer than a quarter of companies have its data, and says so.")
    if len(excluded):
        st.dataframe(excluded.rename_axis("Excluded because").reset_index(name="Companies"), hide_index=True)
    coverage_table = pd.DataFrame({"Measure": list(YIELDS.values()) + ["STA", "SNOA", "Beneish PROBM", "Altman Z",
                                                                      "F-score", "CFOA", "Short interest",
                                                                      "Insider trades"],
                                   "Share of companies": [USABLE[c].notna().mean() for c in
                                                          ["Earnings_Yield", "Enterprise_Yield", "FCF_Yield",
                                                           "Gross_Profits_Yield", "Book_Yield", "Normalized_Yield_3y",
                                                           "STA", "SNOA", "PROBM", "Altman_Z", "F_Score", "CFOA",
                                                           "Short_Percent", "Insider_Net_Value"]]})
    coverage_table["Share of companies"] = coverage_table["Share of companies"].map(lambda v: f"{v:.0%}")
    st.markdown("**Coverage today**")
    st.dataframe(coverage_table, hide_index=True)
    footer()


# ============================================================================
# 25. NAVIGATION: chapters of the ledger along the top
# ============================================================================
PAGE_FUNCTIONS = {
    "The Ledger": (page_ledger, ":material/menu_book:"),
    "BUY": (page_buy, ":material/trending_up:"),
    "SELL": (page_sell, ":material/trending_down:"),
    "Backtest Lab": (page_backtest, ":material/science:"),
    "Horse Race": (page_horse, ":material/sports_score:"),
    "Smart Money": (page_smart, ":material/visibility:"),
    "MF vs QV": (page_mf, ":material/compare_arrows:"),
    "Fund Builder": (page_fund, ":material/pie_chart:"),
    "Blind Draft": (page_blind, ":material/visibility_off:"),
    "Tear Sheet": (page_tear, ":material/description:"),
    "Investment Case": (page_case, ":material/edit_note:"),
    "Methodology": (page_method, ":material/functions:"),
}
SECTIONS = {"": ["The Ledger"], "Screens": ["BUY", "SELL", "Tear Sheet"],
            "Evidence": ["Backtest Lab", "Horse Race", "Smart Money", "MF vs QV"],
            "Portfolio": ["Fund Builder", "Blind Draft"], "Write-up": ["Investment Case", "Methodology"]}
current = st.navigation({section: [st.Page(PAGE_FUNCTIONS[t][0], title=t, icon=PAGE_FUNCTIONS[t][1],
                                           default=t == "The Ledger") for t in titles]
                         for section, titles in SECTIONS.items()}, position="top")
# The automated tests (tests/test_app.py) open each page by name through session state.
# A visitor never sets this key, so for them the navigation above picks the page.
if st.session_state.get("_test_page") in PAGE_FUNCTIONS:
    PAGE_FUNCTIONS[st.session_state["_test_page"]][0]()
else:
    current.run()

