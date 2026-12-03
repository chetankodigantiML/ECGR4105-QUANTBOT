from __future__ import annotations

import argparse
import datetime as dt
import json
import logging

import numpy as np
import pandas as pd

from quantbot.config import MARKET_TICKER, MODEL_DIR, REPORT_DIR, SETTINGS, UNIVERSE
from quantbot.data import load_bars, resolve_source
from quantbot.features import build_features
from quantbot.models import SeedEnsemble
from quantbot.sentiment import get_sentiment, llm_available, warm_up

log = logging.getLogger("daily")


def load_models():
    meta = json.loads((MODEL_DIR / "meta.json").read_text())
    clf = SeedEnsemble.load(MODEL_DIR / "xgb_classifier", "clf", meta["n_seeds"])
    reg = SeedEnsemble.load(MODEL_DIR / "xgb_regressor", "reg", meta["n_seeds"])
    return clf, reg, meta


def score_universe(clf, reg, meta, source: str) -> pd.DataFrame:
    start = (dt.date.today() - dt.timedelta(days=450)).isoformat()
    bars = load_bars(UNIVERSE + [MARKET_TICKER], start=start, source=source, use_cache=False)
    now_ny = pd.Timestamp.now(tz="America/New_York")
    if now_ny.hour < 16 or (now_ny.hour == 16 and now_ny.minute < 15):
        bars = bars[bars["date"] < now_ny.normalize().tz_localize(None)]
    market = bars[bars["symbol"] == MARKET_TICKER]
    feat = build_features(bars[bars["symbol"] != MARKET_TICKER], market, horizon=meta["horizon"], with_labels=False)
    latest = feat[feat["date"] == feat["date"].max()].dropna(subset=meta["features"]).copy()
    latest["prob_up"] = clf.predict_proba(latest[meta["features"]])[:, 1]
    latest["pred_ret"] = reg.predict(latest[meta["features"]])
    return latest[["symbol", "date", "close", "prob_up", "pred_ret"]].sort_values("pred_ret", ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true", help="send orders to the Alpaca PAPER account")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--source", choices=["auto", "alpaca", "yfinance"], default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    clf, reg, meta = load_models()
    source = resolve_source(args.source)
    if source != meta["data_source"]:
        log.warning("Model trained on %s data but scoring with %s; retrain with the same source for best results.",
                    meta["data_source"], source)
    age = (dt.date.today() - dt.date.fromisoformat(meta["trained_through"])).days
    if age > 45:
        log.warning("Model is %d days old - run train.py again.", age)

    thr, min_ret, h = meta["prob_threshold"], meta["min_pred_return"], meta["horizon"]
    scores = score_universe(clf, reg, meta, source)
    asof = scores["date"].max().date()
    log.info("Scored %d stocks with data as of %s", len(scores), asof)

    broker = None
    held: dict = {}
    pending: set = set()
    if args.execute:
        from quantbot.broker import PaperBroker
        broker = PaperBroker()
        acct = broker.account()
        log.info("Paper account: equity $%s, buying power $%s", acct.equity, acct.buying_power)
        held = broker.positions()
        pending = broker.open_order_symbols()
        if pending:
            log.info("Open (unfilled) orders for %s - these stocks are skipped this sweep.", sorted(pending))

    use_llm = not args.no_llm and llm_available()
    if use_llm:
        use_llm = warm_up()
    elif not args.no_llm:
        log.warning("Local LLM not reachable at %s - continuing without sentiment.", SETTINGS.llm_url)

    scores["candidate"] = (scores["prob_up"] >= thr) & (scores["pred_ret"] >= min_ret)
    scores["sentiment"] = np.nan
    scores["action"] = "hold" if held else "-"
    ask = scores[scores["candidate"] | scores["symbol"].isin(held)]
    for i, row in ask.iterrows():
        if use_llm:
            s = get_sentiment(row["symbol"], row["prob_up"], row["pred_ret"], h)
            if s.available:
                scores.loc[i, "sentiment"] = s.score
                log.info("LLM %s: %+.2f  %s", row["symbol"], s.score, s.detail.get("reason", ""))
    sent = scores["sentiment"].fillna(0.0)
    scores["final_score"] = scores["pred_ret"] * (1 + SETTINGS.sentiment_weight * sent)

    exits = []
    for sym in held:
        r = scores[scores["symbol"] == sym]
        if r.empty:
            continue
        r = r.iloc[0]
        if (r["prob_up"] < 0.5 and r["pred_ret"] < 0) or (r["sentiment"] < SETTINGS.min_sentiment):
            exits.append(sym)
            scores.loc[r.name, "action"] = "SELL (close)"

    buys = scores[scores["candidate"] & ~scores["symbol"].isin(held) & ~scores["symbol"].isin(pending)
                  & ~(scores["sentiment"] < SETTINGS.min_sentiment)].nlargest(SETTINGS.top_k, "final_score")
    scores.loc[buys.index, "action"] = "BUY"
    scores.loc[scores["candidate"] & (scores["sentiment"] < SETTINGS.min_sentiment), "action"] = "veto (sentiment)"

    shorts = pd.DataFrame()
    if SETTINGS.allow_shorts:
        shorts = scores[(scores["prob_up"] <= 1 - thr) & (scores["pred_ret"] <= -min_ret)
                        & ~scores["symbol"].isin(held) & ~scores["symbol"].isin(pending)].nsmallest(SETTINGS.top_k, "final_score")
        scores.loc[shorts.index, "action"] = "SHORT"

    out = REPORT_DIR / f"decisions_{asof}.csv"
    scores.to_csv(out, index=False)
    pd.set_option("display.width", 140)
    print(f"\n=== QuantBot sweep - data as of {asof} - threshold P>={thr:.2f}, E[r]>={min_ret:.2%} ===")
    print(scores.head(15).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nCandidates: {int(scores['candidate'].sum())} | BUY: {list(buys['symbol'])} | "
          f"SELL: {exits} | SHORT: {list(shorts['symbol']) if len(shorts) else []}")
    print(f"Saved {out}")

    if not args.execute:
        print("\nDry run - no orders sent. Use --execute to trade on the Alpaca paper account.")
        return
    for sym in exits:
        o = broker.close(sym)
        log.info("Closing %s -> order %s", sym, getattr(o, "id", "sent"))
    for _, r in buys.iterrows():
        if broker.tradable(r["symbol"]):
            o = broker.buy_notional(r["symbol"], SETTINGS.position_dollars)
            log.info("BUY %s $%.0f -> order %s (%s)", r["symbol"], SETTINGS.position_dollars, o.id, o.status)
    for _, r in shorts.iterrows():
        qty = int(SETTINGS.position_dollars // r["close"])
        if qty > 0 and broker.tradable(r["symbol"]):
            o = broker.short_qty(r["symbol"], qty)
            log.info("SHORT %s x%d -> order %s (%s)", r["symbol"], qty, o.id, o.status)
    print("Market sweep complete - orders submitted to the paper account.")


if __name__ == "__main__":
    main()
