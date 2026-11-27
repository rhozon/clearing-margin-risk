"""Run the whole case: python -m ccp.cli [--out results] [--site path/to/assets/caseNN] [--quick]"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import apc, backtest, binary, data, liquidation, margin, stress
from .pricing import OptionPosition, black76

PORTFOLIOS = {"Long BTC": {"BTC": 1e6}, "Long ETH": {"ETH": 1e6}, "Long BTC, short ETH": {"BTC": 1e6, "ETH": -1e6}}


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def clean(x):
    if isinstance(x, float):
        return round(x, 6) if math.isfinite(x) else None
    if isinstance(x, (np.floating, np.integer)):
        return clean(float(x))
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    return x


def stressed_window(r: pd.Series, days: int = 250) -> tuple[pd.Timestamp, pd.Timestamp]:
    vol = r.rolling(days).std()
    end = vol.idxmax()
    return r.index[r.index.get_loc(end) - days + 1], end


def app_reference(R: dict) -> dict:
    """Margin of a reference book computed in Python on exactly the scenarios and the surface
    exported to the page, so the page can check its own JavaScript repricing against it."""
    sc = R["scenarios"]
    cm = R["current_margin"]
    F, T = cm["F"], cm["T"]
    straddle = cm["options"]["Short BTC straddle (30 days, 10 BTC)"]["legs"]
    put = cm["options"]["Short BTC 25-delta put (30 days, 10 BTC)"]["legs"][0]
    book = {"btc_usd": 1e6, "eth_usd": -5e5, "straddle_qty": -10.0, "put_qty": -5.0}
    ret = {"BTC": np.array(sc["BTC"]), "ETH": np.array(sc["ETH"])}
    dv = {"BTC": np.array(sc["dvol_BTC"]), "ETH": np.zeros(len(sc["BTC"]))}
    pnl = margin.linear_pnl({"BTC": book["btc_usd"], "ETH": book["eth_usd"]}, pd.DataFrame(ret))
    pos = [OptionPosition("BTC", l["kind"], l["K"], T, book["straddle_qty"], l["iv"]) for l in straddle]
    pos.append(OptionPosition("BTC", "P", put["K"], T, book["put_qty"], put["iv"]))
    pnl = pnl + margin.option_pnl(pos, {"BTC": F}, ret, dv)
    return {"book": book, "es99": margin.expected_shortfall(pnl), "var99": margin.value_at_risk(pnl)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(data.DATA_DIR))
    ap.add_argument("--out", default="results")
    ap.add_argument("--site", default=None)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    root, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R: dict = {}
    n_sc = 4000 if a.quick else 20000

    px = data.closes(root)
    ret = data.log_returns(px)
    dv = data.dvol(root)
    opts, futs = data.options(root), data.futures(root)
    fwd = {c: float(futs.loc[futs["instrument"] == f"{c}-PERPETUAL", "mark"].iloc[0]) for c in ("BTC", "ETH")}
    R["data"] = {"first": str(ret.index[0].date()), "last": str(ret.index[-1].date()), "days": len(ret),
                 "snapshot": data.snapshot_dir(root).name.replace("deribit_", ""), "options": len(opts), "futures": len(futs),
                 "forward": fwd, "dvol_first": str(dv.dropna().index[0].date())}

    log("current margin, FHS with GARCH and implied-volatility scenarios")
    rs, vs, now = margin.fhs_with_vol(ret, dv, n=n_sc, seed=1)
    R["vol_now"] = now
    cur_m = {}
    for name, ex in PORTFOLIOS.items():
        pnl = margin.linear_pnl(ex, pd.DataFrame(rs))
        cur_m[name] = {"es99": margin.expected_shortfall(pnl), "var99": margin.value_at_risk(pnl)}
    # option books: short 30-day straddle and short 25-delta put on BTC, from the live surface
    btc = opts[opts["cur"] == "BTC"]
    exp30 = btc.loc[(btc["T"] - 30 / 365).abs().idxmin(), "expiry"]
    g = btc[btc["expiry"] == exp30]
    F = float(g["F"].iloc[0])
    katm = float(g.loc[(g["K"] - F).abs().idxmin(), "K"])
    iv_atm = float(g[g["K"] == katm]["iv"].mean())
    T30 = float(g["T"].iloc[0])
    puts = g[g["kind"] == "P"].copy()
    from .pricing import delta as bdelta
    puts["d"] = [float(bdelta(F, k, T30, s, "P")) for k, s in zip(puts["K"], puts["iv"])]
    p25 = puts.loc[(puts["d"] + 0.25).abs().idxmin()]
    books_opt = {
        "Short BTC straddle (30 days, 10 BTC)": [OptionPosition("BTC", "C", katm, T30, -10, iv_atm), OptionPosition("BTC", "P", katm, T30, -10, iv_atm)],
        "Short BTC 25-delta put (30 days, 10 BTC)": [OptionPosition("BTC", "P", float(p25["K"]), T30, -10, float(p25["iv"]))],
        "Long BTC call spread (30 days, 10 BTC)": [OptionPosition("BTC", "C", katm, T30, 10, iv_atm),
                                                   OptionPosition("BTC", "C", float(g.loc[(g["K"] - 1.15 * F).abs().idxmin(), "K"]), T30, -10,
                                                                  float(g.loc[(g["K"] - 1.15 * F).abs().idxmin(), "iv"]))],
    }
    opt_rows = {}
    for name, pos in books_opt.items():
        pnl = margin.option_pnl(pos, {"BTC": F}, rs, vs)
        pnl_novol = margin.option_pnl(pos, {"BTC": F}, rs, {c: np.zeros_like(v) for c, v in vs.items()})
        prem = sum(p.qty * float(black76(F, p.K, p.T, p.iv, p.kind)) for p in pos)
        grid = margin.span_grid(pos, {"BTC": F}, {"BTC": 0.15})
        opt_rows[name] = {"es99": margin.expected_shortfall(pnl), "es99_price_only": margin.expected_shortfall(pnl_novol),
                          "premium": prem, "span_like": float(grid["loss"].max()),
                          "legs": [{"kind": p.kind, "K": p.K, "qty": p.qty, "iv": p.iv} for p in pos]}
    R["current_margin"] = {"linear": cur_m, "options": opt_rows, "expiry": exp30, "F": F, "T": T30}
    # sample of the joint scenarios for the app (price and vol changes)
    rng = np.random.default_rng(0)
    take = rng.choice(len(rs["BTC"]), 3000, replace=False)
    R["scenarios"] = {"BTC": rs["BTC"][take].round(5).tolist(), "ETH": rs["ETH"][take].round(5).tolist(),
                      "dvol_BTC": vs["BTC"][take].round(4).tolist()}
    R["surface"] = {"expiry": exp30, "F": F, "T": T30,
                    "K": g.groupby("K")["iv"].mean().index.tolist(), "iv": g.groupby("K")["iv"].mean().round(4).tolist()}

    log("back-testing, FHS with GARCH against plain historical simulation")
    start = "2019-01-01"
    bts, summ = {}, {}
    for name, ex in PORTFOLIOS.items():
        for model, garch in (("FHS (GARCH)", True), ("Historical simulation", False)):
            bt = backtest.rolling_margin(ret, ex, start, n=1500 if a.quick else 4000, refit_every=10, seed=7, garch=garch)
            bts[(name, model)] = bt
            summ[f"{name} | {model}"] = backtest.summary(bt)
            sm = summ[f"{name} | {model}"]
            log(f"  {name:22s} {model:22s} VaR breaches {int(bt['var_breach'].sum())}, margin breaches {sm['margin_breaches']} of {len(bt)}, Kupiec p {sm['kupiec']['p']:.3f}, zone {sm['zone']}")
    R["backtest"] = summ
    R["backtest_series"] = {f"{k[0]} | {k[1]}": {"dates": [d.date().isoformat() for d in v.index], "margin": v["margin"].round(0).tolist(),
                                                 "loss": (-v["pnl"]).round(0).tolist()} for k, v in bts.items()}

    log("procyclicality")
    s0, s1 = stressed_window(ret["BTC"])
    stressed = margin.expected_shortfall(np.expm1(ret["BTC"].loc[s0:s1].rolling(2).sum().dropna().to_numpy()) * 1e6)
    m = bts[("Long BTC", "FHS (GARCH)")]["margin"]
    tools = {"Model only": m, "Buffer 25%": apc.buffer(m, 0.25), "Floor at half the stressed margin": apc.stressed_floor(m, stressed, 0.5),
             "25% weight on stressed": apc.weighted(m, stressed, 0.25)}
    lossbt = -bts[("Long BTC", "FHS (GARCH)")]["pnl"]
    R["apc"] = {"stressed_window": [str(s0.date()), str(s1.date())], "stressed_margin": stressed,
                "tools": {k: {**apc.metrics(v, window=15), "breaches": int((lossbt > v).sum())} for k, v in tools.items()},
                "series": {k: v.round(0).tolist() for k, v in tools.items()}, "dates": [d.date().isoformat() for d in m.index],
                "hs": apc.metrics(bts[("Long BTC", "Historical simulation")]["margin"], window=15)}

    log("stress test and Cover 2")
    members = stress.synthetic_members(futs, opts, n=10, top_options=80, seed=3)
    mm = {}
    for mem in members:
        mm[mem.name] = margin.expected_shortfall(stress.member_pnl(mem, fwd, rs, vs))
    hs = stress.historical_scenarios(ret, dv)
    c2 = stress.cover2(members, mm, hs, fwd)
    R["stress"] = {"members": [{"name": mem.name, "futures": mem.futures, "margin": mm[mem.name],
                                "options_delta_usd": float(sum(o.qty * F for o in mem.options if o.cur == "BTC"))} for mem in members],
                   "scenarios": hs.to_dict(orient="records"),
                   "loss": c2["loss"].round(0).to_dict(orient="index"), "uncovered": c2["uncovered"].round(0).to_dict(orient="index"),
                   "cover2": c2["cover2"], "worst_scenario": c2["worst_scenario"], "members_in_cover2": c2["members_in_cover2"],
                   "total_margin": float(sum(mm.values())), "open_interest_usd": float(futs["oi_usd"].sum())}

    log("liquidation of the largest member in Cover 2")
    big = max((mem for mem in members if mem.name in c2["members_in_cover2"]), key=lambda x: abs(x.futures["BTC"]))
    qty = abs(big.futures["BTC"])
    bk = data.books("BTC", root)["BTC-PERPETUAL"]
    side = bk["bids"] if big.futures["BTC"] > 0 else bk["asks"]
    mid = 0.5 * (bk["bids"][0][0] + bk["asks"][0][0])
    depth = float(sum(s for _, s in side))
    dvol_day = now["BTC"]
    rows = []
    for hours, slices in ((0, 1), (1, 4), (4, 16), (12, 48), (24, 96), (72, 288)):
        rows.append(liquidation.schedule_cost(side, qty, mid, dvol_day, max(hours, 1e-9), slices))
    opt_cost = sum(liquidation.option_close_cost(o.qty, *opts.loc[(opts["cur"] == o.cur) & (opts["K"] == o.K) & (opts["kind"] == o.kind)
                                                                 & ((opts["T"] - o.T).abs() < 1e-9), ["bid", "ask", "F", "oi"]].iloc[0].tolist())
                   for o in big.options)
    R["liquidation"] = {"member": big.name, "btc_futures_usd": big.futures["BTC"], "book_depth_usd": depth,
                        "spread_bps": 1e4 * (bk["asks"][0][0] - bk["bids"][0][0]) / mid, "schedules": rows,
                        "options_close_cost": float(opt_cost), "member_margin": mm[big.name],
                        "levels": [[p, s] for p, s in side[:400]], "mid": mid, "daily_vol": dvol_day}

    log("binary options")
    Ks, ivs, Fb, Tb = binary.smile(opts, "BTC", exp30)
    dig = []
    for k in np.linspace(0.8, 1.2, 9) * Fb:
        dig.append({"K": float(k), "surface": binary.digital_from_surface(k, Ks, ivs, Fb, Tb),
                    "flat_atm": float(__import__("ccp.pricing", fromlist=["digital_call"]).digital_call(Fb, k, Tb, float(np.interp(Fb, Ks, ivs))))})
    curve = []
    for days in (30, 14, 7, 4, 3):
        T = days / 365
        r2 = margin.fhs_with_vol(ret, dv, n=n_sc // 2, seed=11)[0]["BTC"]
        mres = binary.short_digital_margin(Fb, Fb, T, float(np.interp(Fb, Ks, ivs)), r2, np.zeros_like(r2))
        curve.append({"days": days, **mres})
    R["binary"] = {"digitals": dig, "margin_by_days": curve, "F": Fb, "expiry": exp30}

    R["app_reference"] = app_reference(clean(R))
    (out / "results.json").write_text(json.dumps(clean(R), indent=1))
    if a.site:
        site = Path(a.site)
        site.mkdir(parents=True, exist_ok=True)
        (site / "data.json").write_text(json.dumps(clean(R), separators=(",", ":"), allow_nan=False))
    log("done")


if __name__ == "__main__":
    main()
