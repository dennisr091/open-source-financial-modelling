# Disclaimer

**quant-loop is research software. It is not financial advice, investment advice,
trading advice, or a recommendation of any kind.**

## No advice and no relationship

Nothing in this repository is an offer, solicitation or recommendation to buy, sell or
hold any security or financial instrument. That covers code, documentation, forecasts,
backtests, model outputs and issue discussions. The authors and contributors are not
registered investment advisers, broker-dealers or financial planners. Using this software
creates no advisory, fiduciary or client relationship.

## Backtests are not predictive

- Past performance, simulated or real, does not indicate future results.
- Walk-forward and holdout results still suffer from model-selection bias, regime change,
  data errors and unmodelled costs (market impact, borrow fees, short-sale constraints,
  taxes, financing).
- The Deflated Sharpe Ratio and the other gates *reduce* overfitting risk. They do not
  remove it.
- Synthetic data ships so the pipeline can run without paid data. Results on synthetic
  data say nothing about real markets.
- Free public data (for example via the optional `public-data` extra) is usually **not
  survivorship-bias-free**, which systematically inflates backtested returns. quant-loop
  warns whenever such data is used.

## Execution risk

quant-loop does **not** connect to brokers and does not place orders. The `production/`
module runs in *shadow mode* only: it writes forecasts to local files for monitoring. If
you wire its outputs to live trading yourself, you accept all of the risk, including total
loss of capital, software defects, data outages, model drift and regulatory obligations
in your jurisdiction.

## LLM-generated code

The autonomous loop executes code written by a language model. It is sandboxed (see
[SECURITY.md](SECURITY.md)), but no sandbox is perfect. Run the loop only on machines and
networks where you accept that risk.

## No warranty

This software is provided "AS IS", WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, as stated
in the [Apache License 2.0](LICENSE), Sections 7 and 8. You are solely responsible for
any decision you make based on this software.
