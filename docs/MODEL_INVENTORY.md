# Model inventory

| ID | Model | Purpose | Method | Owner | Tier | Version | Last validation |
|---|---|---|---|---|---|---|---|
| IM-01 | Initial margin, futures and options | Member margin requirement | FHS, GARCH(1,1)-t per asset, 2-day MPOR, 99% ES, full revaluation (Black-76) on price and implied-volatility scenarios | Risk methodology | 1 | 0.1.0 | Internal back-test, see `results/` |
| IM-02 | SPAN-style grid | Benchmark for IM-01 | 16-scenario price and volatility grid, extreme moves at 35% | Risk methodology | 3 | 0.1.0 | Comparison only |
| APC-01 | Anti-procyclicality tools | Limit margin swings | 25% buffer, floor on stressed margin, 25% stressed weight | Risk methodology | 2 | 0.1.0 | Metrics in `results/` |
| ST-01 | Stress test and default fund | Cover 2 sizing | Historical and hypothetical 2-day scenarios on synthetic members | Risk methodology | 1 | 0.1.0 | Internal |
| LQ-01 | Liquidation cost | Default management | Order-book walk, sliced execution with a price-risk charge | Risk methodology | 2 | 0.1.0 | Internal |
| BN-01 | Binary option margin | New product | Scenario ES capped at the maximum loss | Risk methodology | 2 | 0.1.0 | Internal |

Tier 1 models need independent validation before use and every year after; tier 2 every two
years; tier 3 at the owner's discretion. No model here has had an independent validation:
this repository is a demonstration on public data.
