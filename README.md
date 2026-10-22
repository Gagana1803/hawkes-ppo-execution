# Hawkes order-flow signal for PPO optimal execution

MSc Financial Economics research project, Manipal School of Commerce and Economics.

A multivariate Hawkes process (estimated by maximum likelihood) models buy/sell order flow.
Its intensity-based order-flow forecast is added to the state of a PPO execution agent, which is
compared with TWAP, Almgren-Chriss and a PPO agent without the Hawkes feature.

Data: IEX DEEP (AAPL, July 2026), Binance spot BTCUSDT (from 2026-10-06), LOBSTER samples.

## Layout
- `src/data`        extraction and cleaning (IEX DEEP, Binance)
- `src/hawkes`      Hawkes MLE, goodness of fit
- `src/signal`      online intensities and the order-flow signal
- `src/env`         execution environments (order-book replay, ABIDES-gym)
- `src/agents`      PPO training
- `src/benchmarks`  TWAP, Almgren-Chriss
- `src/eval`        implementation shortfall, statistical tests
- `results/`        figures and tables, one folder per phase
- `config.toml`     paths, symbols, train/validation/test split, seeds

Data files are not in Git. Raw data locations are set in `config.toml`.
