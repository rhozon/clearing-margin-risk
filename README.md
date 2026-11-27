# Clearing house margin and default resources

Initial margin, back-testing, procyclicality, stress testing, default fund sizing (Cover 2),
liquidation cost and binary-option margin for a clearing house of bitcoin and ether futures and
options, on public market data. The model is documented in a whitepaper written the way a risk
committee or a regulator reviews one: [paper/whitepaper.pdf](paper/whitepaper.pdf).

Case study page: <https://rhozon.github.io/portfolio/clearing-margin-risk.html>

## Data

All public, downloaded by `tools/fetch_clearing_data.py` (no account needed) to `~/data/clearing`
(or set `CCP_DATA`):

* Coinbase Exchange daily closes, BTC-USD (from July 2015) and ETH-USD (from May 2016).
* Deribit public API: a snapshot of every BTC and ETH option and future (mark price, mark
  implied volatility, open interest), the order books of the futures, the DVOL implied
  volatility index and the daily history of the perpetuals.

## What the code does

| Step | Module | Method |
|---|---|---|
| Initial margin | `ccp/margin.py` | Filtered historical simulation: GARCH(1,1)-t per asset, joint standardised residuals, 2-day margin period of risk, 99% expected shortfall |
| Options | `ccp/pricing.py`, `ccp/margin.py` | Full Black-76 revaluation on price and implied-volatility scenarios; a SPAN-style grid as benchmark |
| Back-testing | `ccp/backtest.py` | Margin set from the past only, non-overlapping 2-day windows from 2019; Kupiec, Christoffersen, traffic light |
| Procyclicality | `ccp/apc.py` | Peak-to-trough and largest increases; 25% buffer, floor on the stressed margin, 25% stressed weight |
| Stress and default fund | `ccp/stress.py` | Ten synthetic members holding the real open interest, zero-sum; historical and hypothetical 2-day scenarios; Cover 2 |
| Default management | `ccp/liquidation.py` | Walking the real order book; sliced execution with a price-risk charge (Almgren and Chriss) |
| Binary options | `ccp/binary.py` | Digital prices from the smile; scenario margin against the maximum loss as expiry nears |
| Monitoring | `ccp/monitor.py`, `config/monitoring.yml` | Amber and red thresholds per metric, with escalation |
| Governance | `docs/` | Model inventory, change policy, changelog |

## Results

Snapshot of 27 November 2026; full tables in `results/results.json` and in the whitepaper.

**Margin today** (2-day 99% ES, US$ 1 m positions): long BTC 122 thousand, long ETH 147
thousand, long BTC against short ETH 134 thousand (ETH's own right tail makes the short leg
expensive). A short 30-day at-the-money straddle on 10 BTC: 39 thousand by FHS against 73
thousand on the SPAN-style grid.

**Back-test**, 1,443 non-overlapping windows from 2019, 99% VaR:

| Portfolio | Model | VaR breaches | Kupiec p | Christoffersen p | Mean margin |
|---|---|---:|---:|---:|---:|
| Long BTC | FHS (GARCH) | 16 | 0.683 | 0.549 | 160 thousand |
| Long BTC | Historical simulation | 9 | 0.123 | 0.737 | 165 thousand |
| Long ETH | FHS (GARCH) | 20 | 0.164 | 0.279 | 191 thousand |
| Long ETH | Historical simulation | 7 | 0.029 | 0.794 | 218 thousand |
| Long BTC, short ETH | FHS (GARCH) | 12 | 0.508 | 0.654 | 167 thousand |
| Long BTC, short ETH | Historical simulation | 7 | 0.029 | 0.794 | 195 thousand |

**Procyclicality** (long BTC): the model's margin moves 9.5 times from trough to peak; a 25%
weight on the stressed-period margin brings that to 5.3 times for 9% more margin on average.

**Cover 2**: US$ 149.6 million in the worst scenario (BTC -40% and implied volatility +30
points), against US$ 194.3 million of total member margin; the March 2020 move gives US$ 142.3
million.

**Liquidation**: the largest member in Cover 2 holds US$ 286 million of net long BTC futures;
the visible bid side of the perpetual holds US$ 48 million. Selling over about four hours costs
least, about US$ 4 million, assuming the book refills.

**Binary options**: a short at-the-money binary needs 65% of its maximum loss 30 days before
expiry by scenario, and the whole maximum loss within four days.

## Run it

Python 3.11 or later:

```bash
pip install -e ".[dev]"
pytest -v
python -I tools/fetch_clearing_data.py ~/data/clearing    # public data
python -m ccp.cli --out results                            # about 3 minutes
cd paper && quarto render whitepaper.qmd --to pdf          # the whitepaper
```

## Limits

Demonstration on public data: one exchange, one snapshot of the options and order books, synthetic
members. No figure is a margin requirement of any clearing house, and no model here has had an
independent validation.

## License

Code under the MIT license. Market data belongs to its providers.
