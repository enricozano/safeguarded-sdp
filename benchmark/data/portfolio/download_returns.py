#!/usr/bin/env python3
"""
Rebuild benchmark/data/portfolio/returns_liquid_us.csv, the daily returns used by the
portfolio experiment. The file is not redistributed with this archive because its source
(Yahoo Finance) does not permit redistribution; this script downloads it with yfinance.

    pip install yfinance
    python benchmark/data/portfolio/download_returns.py

The file holds simple daily returns of dividend- and split-adjusted closing prices
(yfinance, auto_adjust=True) for the 174 liquid US large caps below, one row per trading
day from 2018-01-03 to 2024-12-30 (1759 rows), one column per ticker.

The paper's results were computed from a copy downloaded once, with SHA-256 checksum
ORIGINAL_SHA256 below. Yahoo re-adjusts historical prices when dividends are paid, so a
fresh download normally differs from that copy slightly (in a test on 2026-10-03: at most
1.5e-6 per entry, median relative difference about 1e-5). The script reports whether the
file it wrote is identical to the original.
"""
from __future__ import annotations

import argparse
import hashlib
import os

TICKERS = """
A AAPL ABBV ABT ACN ADBE ADI ADP AEP AFL AIG AJG ALL AMAT AMD AME AMGN AMP AMZN AON APD
APH AVGO AZO BAC BDX BKNG BLK BSX C CAT CB CDNS CI CL CME CMG COP COR COST CPRT CRM CSCO
CTAS DE DHI DHR DIS DLR DUK ECL ELV EMR EOG EQIX ETN F FAST FCX FDX FIS GD GE GILD GM GOOG
GOOGL GS GWW HCA HD HLT HON HUM IBM ICE IDXX INTU ISRG ITW JNJ JPM KLAC KMB KMI KO LEN LHX
LIN LLY LMT LOW MA MAR MCD MCK MCO MDLZ MDT MET META MMM MNST MO MPC MRK MSCI MSFT MSI MU
NEE NEM NFLX NKE NOC NOW NSC NVDA NXPI O OKE ORLY OXY PANW PAYX PCAR PEP PFE PG PH PLD PM
PNC PRU PSA PSX QCOM REGN ROP ROST RTX SHW SLB SNPS SO SPG SPGI SRE SYK T TDG TEL TGT TJX
TMO TRV TSLA TXN UNH UNP UPS URI USB V VLO VRTX VZ WELL WFC WM WMT XOM YUM ZTS
""".split()
FIRST_DAY, LAST_DAY = "2018-01-03", "2024-12-30"
N_DAYS = 1759
ORIGINAL_SHA256 = "2f789354cdbb6e31bef29aed49a771950c13b492126a5ef014e6dfbb3ac34a49"
DEFAULT_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "returns_liquid_us.csv")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=DEFAULT_OUT)
    args = p.parse_args()

    import yfinance as yf

    assert len(TICKERS) == 174
    # start a few days early so that the return of FIRST_DAY is defined
    prices = yf.download(TICKERS, start="2017-12-27", end="2024-12-31", auto_adjust=True,
                         progress=False, threads=True)["Close"][TICKERS]
    returns = prices.pct_change().loc[FIRST_DAY:LAST_DAY]
    if returns.shape != (N_DAYS, len(TICKERS)) or returns.isna().any().any():
        raise RuntimeError(f"unexpected download: shape {returns.shape}, "
                           f"{int(returns.isna().sum().sum())} missing values")
    returns.index = returns.index.strftime("%Y-%m-%d")
    returns.index.name = "date"
    returns.to_csv(args.out, float_format="%.10g")

    with open(args.out, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()
    print(f"wrote {args.out}: {N_DAYS} days x {len(TICKERS)} tickers")
    if digest == ORIGINAL_SHA256:
        print("identical to the file used in the paper (SHA-256 matches)")
    else:
        print("differs slightly from the file used in the paper (Yahoo re-adjusts historical "
              "prices); portfolio results may differ in the last digits")


if __name__ == "__main__":
    main()
