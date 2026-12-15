# Hawkes order flow in reinforcement-learning execution

MSc Financial Economics thesis, Manipal School of Commerce and Economics (MAHE). Guide: Dr. Sanket Ledwani.

**Question.** Does information from a Hawkes model of order flow lower the cost of executing a large order with a
reinforcement-learning agent, compared with the same agent without that information and with standard execution
benchmarks?

## What this project does

1. **Data.** A self-built collector records the full Binance spot order book (BTCUSDT, later ETHUSDT and SOLUSDT;
   depth snapshots and diff-depth streams at 100 ms) on an AWS EC2 server, running continuously since
   6 October 2026. AAPL and other stocks from IEX DEEP serve as a control market.
2. **Hawkes model.** A two-dimensional Hawkes process of buyer- and seller-initiated market orders with a
   multi-scale exponential kernel, estimated by maximum likelihood, with goodness-of-fit tests (QQ plots) and
   stability checks across days.
3. **Signals.** Online Hawkes intensities turned into forecasts of order-flow direction, short-horizon
   volatility and limit-order fills, each tested out of sample against standard order-book features.
4. **Execution.** A PPO agent sells a large order in a replay of the recorded book with market impact, with and
   without the Hawkes inputs. It is compared with TWAP, Almgren–Chriss, a volatility-adaptive Almgren–Chriss
   schedule, capacity-matched and placebo (time-shuffled) controls, and an agent initialised by imitation of a
   Hawkes-informed teacher.
5. **Pre-registered tests.** Every final claim is tested on fresh days, under a test plan committed to Git
   **before** those days were downloaded. The commit history is the record
   ([`TEST_PLAN.md`](TEST_PLAN.md), [`TEST_PLAN_2.md`](TEST_PLAN_2.md), [`TEST_PLAN_3.md`](TEST_PLAN_3.md),
   [`TEST_PLAN_4.md`](TEST_PLAN_4.md) and their addenda).

## Main findings

- The Hawkes model fits BTC market-order arrivals far better than a Poisson model; about three quarters of
  BTC market orders are triggered by earlier orders.
- RL beats TWAP on unseen days through genuine timing (about 16% lower cost on BTC, 34% on AAPL).
- Hawkes inputs do not make the RL agent cheaper than its controls. Extra inputs of any kind cost about
  0.1 bps when learned from scratch; a function-preserving warm start removes that cost.
- Under risk aversion, volatility timing pays. Plain RL does not find risk-averse schedules, but an agent
  initialised by imitation of a volatility-adaptive Almgren–Chriss teacher does.
- The Hawkes model predicts limit-order fills slightly better than counts of past orders, and this replicated
  on every pre-registered criterion, though the economic value on a one-tick market without fees is very small.

Negative results are reported as they came out: the point of the pre-registration is that they can be trusted.

## Repository layout

```
src/data         extraction and cleaning (IEX DEEP pcap, Binance depth/diff-depth, deep book rebuild)
src/hawkes       Hawkes MLE, goodness of fit, stability, IEX cross-section
src/signal       online intensities, direction / risk / fill forecasts, feature gates, reversal analysis
src/env          order-book replay execution environment (market orders, limit orders with queue model)
src/agents       PPO training, Hawkes-informed teacher, placebo students
src/benchmarks   TWAP and Almgren–Chriss
src/eval         implementation shortfall, adaptive Almgren–Chriss, permutation and placebo tests
server/          Binance collector (systemd service), compression cron job, status scripts
tests/           unit tests for the environment, deep book and Hawkes MLE
results/         figures, fitted models (JSON) and run logs
config.toml      paths, symbols, train / validation / test splits, seeds
```

## Running

```bash
pip install -r requirements.txt
pytest tests
```

Raw data is not in the repository (the Binance recordings alone are tens of GB). Set the data locations in
`config.toml`. The collector in `server/` can be deployed on any Linux server to record your own data.

## Author

Gagana A — MSc Financial Economics, Manipal Academy of Higher Education; B.Sc. in computer science and physics.
