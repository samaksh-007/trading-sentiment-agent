# Trading Sentiment Agent

A Python pipeline for five Hong Kong equities and five South Korean equities. It ranks assets by social mentions and sentiment, forecasts each next available session close, and reports historical forecast errors beside two baselines. It does not place trades.

## Run the reproducible demo

```text
python -m pip install -r requirements.txt
python -m unittest -v
python agent.py demo --out demo-report
```

Open `demo-report/report.html`. The included report and CSVs use deterministic synthetic data. The generator intentionally makes earlier sentiment correlate with the next synthetic return, so the scores test the pipeline and do not establish predictive performance on real markets.

## Connect live data

1. Run `python fetch_prices.py --out bars.csv` or provide an authorized daily price export with columns `ticker,close_at,close,low,high`. Each row must represent a completed trading session and its actual close timestamp as a timezone-aware ISO 8601 value. Use the tickers in `agent.py`, unadjusted prices, and consistent HKD or KRW per exchange. Include exchange holidays by omitting sessions that did not trade.
2. Copy `sources.example.json` to `live.json`. The example includes actor IDs for LIHKG, Naver Finance and Telegram. The Telegram inputs point to StockIntelligence for Hong Kong and stock_messenger for South Korea. Verify source permissions and coverage before running or substitute other authorized public channels. For each actor, customize its input keys and map its result fields from the actual dataset schema. Include a stable post ID, timestamp and text. Add optional engagement and author fields when available. The adapter passes ticker, cashtag and company aliases using `$queries` where supported. For ticker-specific boards use `$code` to select the board.
3. Set `APIFY_TOKEN` and `EXA_API_KEY` as environment variables. Keep credentials outside the repository and use reviewer-owned keys for reproduction. The standalone demo needs neither key. Tavily is not called.
4. Run:

   ```text
   python agent.py live --bars bars.csv --config live.json --out report
   ```

Live mode requests a ten-calendar-day window. Each Apify request has a per-run cost limit and a 200-item response limit. Source access, quotas and actor schemas vary. A ten-day run yields too few sessions for strong conclusions. For a larger study, collect timestamped snapshots prospectively and replay them alongside a longer price history:

```text
python agent.py replay --bars bars.csv --events events.jsonl --out report
```

Each JSONL record has `ticker`, `source` (lihkg, telegram, naver, telegram_kr or exa), `id`, `timestamp`, `text`, and optionally `available_at`, `likes`, `reposts`, `views`, and `followers`. Provide `available_at` when the content was first observable after its publication time. Live mode can write normalized raw events with `--export-events`. Omit or redact text and identifiers before distributing any live dataset.

## Model and validation

- Convert publication and market cutoffs to UTC. Deduplicate within source and ticker. Aggregate the preceding 72 hours for each of two social sources and Exa news independently.
- Compute a compact English, Chinese and Korean lexicon sentiment score, source volume and missing-source indicators. Likes, reposts, views and followers are captured when available. Historical point-in-time snapshots of these counters are needed before using them as model inputs, since counts seen later could leak future information.
- Train one standardized ridge regression per exchange to predict next-session return. Convert the return to a close forecast. Use the previous close-to-close return as the price feature. Compare against the same ridge model with price only and the unchanged-close baseline.
- Use expanding time-ordered folds. Training labels must resolve strictly before the forecast cutoff. Fit scaling and regression within each fold, and evaluate the second half of the available session cutoffs. The last close has no realized next-session label and is reported separately. Compare MAE and RMSE in return basis points and exact sign accuracy. Display direction uses a ±10 bp flat band.
- Support and resistance are the trailing 20-session low and high. Position remains empty of exposure because this is a research prototype.

## What's verified

Offline execution, report generation, duplicate handling, delayed text exclusion, label cutoff isolation, and one forecast per ticker were tested. The December 6 live run used Apify and Exa. See the [live report](live-report/report.html), [coverage](live-report/coverage.csv) and [metrics](live-report/metrics.csv). It ingested 516 raw text items alongside 70 completed price bars and produced ten next-session forecasts. Only Alibaba had eligible items from both social feeds and Exa in the final 72-hour window. LIHKG returned partial results on some requests and Naver reached its per-run spending limit. The unchanged-close baseline had lower MAE in both exchanges across the 15 held-out observations per exchange. Live evaluation can still have retrospective retrieval bias because indexed articles or scraped posts may have changed since publication. Historical data with recorded availability and immutable versions is needed to assess actual forecast performance.

Provider references: [Apify synchronous actor endpoint](https://docs.apify.com/api/v2/actor-run-sync-get-dataset-items-post), [Telegram actor input](https://apify.com/practicalsystems/telegram-channel-scraper/input-schema), and [Exa Search API](https://docs.exa.ai/reference/search).

The separate **market-price-report** uses actual Yahoo Finance price bars for ten tickers and shows only price-based baselines. Generate it with python agent.py price --bars bars.csv --out market-price-report. It is not a live sentiment evaluation.
