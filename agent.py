"""Build a next-session forecast and an audit report for HKEX and KRX."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timedelta, timezone
from getpass import getpass
from html import escape
import json
from math import isfinite, log1p
import os
from pathlib import Path
import random
import re
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ASSETS = {
    '0700.HK': ('HKEX', 'Tencent', '騰訊'), '9988.HK': ('HKEX', 'Alibaba', '阿里巴巴'),
    '3690.HK': ('HKEX', 'Meituan', '美團'), '1810.HK': ('HKEX', 'Xiaomi', '小米'),
    '0005.HK': ('HKEX', 'HSBC', '匯豐'),
    '005930.KS': ('KRX', 'Samsung Electronics', '삼성전자'),
    '000660.KS': ('KRX', 'SK Hynix', 'SK하이닉스'),
    '035420.KS': ('KRX', 'Naver', '네이버'),
    '005380.KS': ('KRX', 'Hyundai Motor', '현대차'),
    '068270.KS': ('KRX', 'Celltrion', '셀트리온'),
}
SOURCES = {'HKEX': ('lihkg', 'telegram'), 'KRX': ('naver', 'telegram_kr')}
POS = ('bullish', 'beat', 'surge', 'upgrade', 'growth', 'gain', '看好', '上升', '看漲', '상승', '호재', '매수')
NEG = ('bearish', 'miss', 'drop', 'downgrade', 'loss', 'sell', '看淡', '下跌', '看跌', '하락', '악재', '매도')


def utc(value):
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if parsed.tzinfo is None:
        raise ValueError('Timestamps must include a time zone')
    return parsed.astimezone(timezone.utc)


def sentiment(text):
    words = set(re.findall(r'[a-z]+', text.lower()))
    def count(vocabulary):
        return sum(term in words if term.isascii() else term in text for term in vocabulary)
    up, down = count(POS), count(NEG)
    return (up - down) / max(1, up + down)


def post_json(url, headers, body, timeout=40):
    req = Request(url, json.dumps(body).encode(),
                  headers | {'Content-Type': 'application/json'}, method='POST')
    with urlopen(req, timeout=timeout) as response:
        return json.load(response)


def lookup(record, path):
    for piece in path.split('.'):
        if not isinstance(record, dict):
            return None
        record = record.get(piece)
    return record


def live_events(config, start, end):
    apify_key, exa_key = os.environ.get('APIFY_TOKEN'), os.environ.get('EXA_API_KEY')
    if not apify_key or not exa_key:
        raise ValueError('Set APIFY_TOKEN and EXA_API_KEY or use --prompt-keys')
    for source in sorted({s for group in SOURCES.values() for s in group}):
        adapter = config['sources'][source]
        if (not adapter.get('actor_id') or not adapter.get('input')
                or 'REPLACE_WITH_' in json.dumps(adapter['input'])):
            raise ValueError(f'Configure an Apify actor and input for {source}')
    events = []
    for ticker, (exchange, name, local_name) in ASSETS.items():
        aliases = [ticker, ticker.split('.')[0], '$' + ticker.split('.')[0], name, local_name]
        replacements = {'$ticker': ticker, '$code': aliases[1], '$cashtag': aliases[2],
                        '$name': name, '$local_name': local_name,
                        '$start_date': start.date().isoformat(), '$start_us': start.strftime('%m/%d/%y'),
                        '$start': start.isoformat(), '$end': end.isoformat(), '$queries': aliases}

        def render(value):
            if isinstance(value, str):
                return replacements.get(value, value)
            if isinstance(value, list):
                return [render(item) for item in value]
            if isinstance(value, dict):
                return {key: render(item) for key, item in value.items()}
            return value

        for source in SOURCES[exchange]:
            adapter = config['sources'][source]
            path = quote(adapter['actor_id'].replace('/', '~'), safe='~')
            response = post_json(
                f'https://api.apify.com/v2/acts/{path}/run-sync-get-dataset-items'
                '?limit=200&maxTotalChargeUsd=0.15',
                {'Authorization': 'Bearer ' + apify_key}, render(adapter['input']), 310,
            )
            if not isinstance(response, list):
                raise ValueError(f'Expected an Apify item list for {source}')
            for record in response:
                fields = {key: lookup(record, path) for key, path in adapter['fields'].items()}
                events.append(fields | {'ticker': ticker, 'source': source})
        news = post_json('https://api.exa.ai/search', {'x-api-key': exa_key}, {
            'query': f'{name} {local_name} {ticker} stock company news',
            'category': 'news', 'numResults': 10, 'startPublishedDate': start.isoformat(),
            'endPublishedDate': end.isoformat(), 'contents': {'highlights': True},
        })
        for item in news['results']:
            events.append({'ticker': ticker, 'source': 'exa', 'id': item.get('url'),
                           'timestamp': item.get('publishedDate'),
                           'text': (item.get('title') or '') + ' ' + ' '.join(item.get('highlights') or [])})
    return events


def demo():
    rng = random.Random(21)
    bars, events = [], []
    first = datetime(2026, 8, 3, tzinfo=timezone.utc)
    for index, (ticker, (exchange, _, _)) in enumerate(ASSETS.items()):
        close = 60 + 16 * index if exchange == 'HKEX' else 45000 + 9000 * index
        signal = 0
        for day in range(120):
            cutoff = first + timedelta(days=day, hours=8 if exchange == 'HKEX' else 6.5)
            if cutoff.weekday() >= 5:
                continue
            close *= 1 + 0.004 * signal + rng.gauss(0, 0.009)
            bars.append({'ticker': ticker, 'close_at': cutoff.isoformat(), 'close': close,
                         'low': close * 0.99, 'high': close * 1.01})
            signal = rng.choice((-1, 0, 1))
            for source in (*SOURCES[exchange], 'exa'):
                for n in range(rng.randint(1, 3)):
                    word = {-1: 'bearish', 0: 'update', 1: 'bullish'}[signal]
                    events.append({'ticker': ticker, 'source': source,
                                   'id': f'{ticker}-{day}-{source}-{n}',
                                   'timestamp': (cutoff - timedelta(hours=n + 1)).isoformat(),
                                   'text': f'Synthetic {word} example {day} {n}',
                                   'likes': n, 'reposts': 0, 'views': n * 26, 'followers': 50})
    return bars, events


def point_in_time(bars, events):
    grouped, feeds, seen = defaultdict(list), defaultdict(list), set()
    for bar in bars:
        if bar['ticker'] not in ASSETS:
            continue
        close, low, high = (float(bar[k]) for k in ('close', 'low', 'high'))
        if not all(isfinite(v) for v in (close, low, high)) or not 0 < low <= close <= high:
            raise ValueError(f'Invalid price bar for {bar["ticker"]}')
        grouped[bar['ticker']].append((utc(bar['close_at']), close, low, high))
    for event in events:
        ticker = event['ticker']
        if ticker not in ASSETS:
            continue
        source, body = event['source'], event.get('text')
        if source not in (*SOURCES[ASSETS[ticker][0]], 'exa') or not isinstance(body, str) or not body.strip():
            continue
        try:
            timestamp = utc(event['timestamp'])
            available = max(timestamp, utc(event.get('available_at') or event['timestamp']))
        except (AttributeError, ValueError, TypeError, KeyError):
            continue
        key = (ticker, source, str(event.get('id') or ' '.join(body.lower().split())))
        if key in seen:
            continue
        seen.add(key)
        feeds[ticker, source].append((available, sentiment(body)))
    for feed in feeds.values():
        feed.sort()
    rows = []
    for ticker, series in grouped.items():
        series.sort()
        if len({v[0] for v in series}) != len(series):
            raise ValueError(f'Duplicate price bar for {ticker}')
        exchange = ASSETS[ticker][0]
        for i, (cutoff, close, _, _) in enumerate(series):
            features = [close / series[i-1][1] - 1 if i else 0]
            scores, counts = [], []
            for source in (*SOURCES[exchange], 'exa'):
                values = [v for t, v in feeds[ticker, source] if cutoff - timedelta(days=3) < t <= cutoff]
                avg = sum(values) / max(1, len(values))
                scores.append(avg)
                counts.append(len(values))
                features.extend((avg, log1p(len(values)), int(bool(values))))
            forward = series[i+1] if i+1 < len(series) else None
            trailing = series[max(0, i-19):i+1]
            rows.append(dict(ticker=ticker, exchange=exchange, at=cutoff, close=close,
                             features=features, social=sum(scores[:2])/2, counts=counts,
                             mentions=sum(counts[:2]), support=min(v[2] for v in trailing),
                             resistance=max(v[3] for v in trailing), target_at=forward[0] if forward else None,
                             actual=forward[1] if forward else None))
    return rows


def evaluate(rows):
    folds, predictions = [], []
    for exchange in SOURCES:
        panel = [r for r in rows if r['exchange'] == exchange]
        days = sorted({r['at'] for r in panel if r['actual'] is not None})
        if len(days) < 5:
            continue
        start = max(3, len(days) // 2)
        for day in days[start:]:
            train = [r for r in panel if r['target_at'] and r['target_at'] < day]
            test = [r for r in panel if r['at'] == day and r['actual'] is not None]
            if len(train) >= 10 and test:
                forecast(train, test, folds)
        train = [r for r in panel if r['target_at']]
        latest = [r for r in panel if r['target_at'] is None]
        for row in latest:
            eligible = [r for r in train if r['target_at'] < row['at']]
            if len(eligible) >= 10:
                forecast(eligible, [row], predictions)
    return folds, predictions


def forecast(train, test, result):
    y = [r['actual']/r['close']-1 for r in train]
    for kind, width in [('sentiment', None), ('price_only', 1)]:
        model = make_pipeline(StandardScaler(), Ridge(alpha=10))
        model.fit([r['features'][:width] for r in train], y)
        for row, change in zip(test, model.predict([r['features'][:width] for r in test])):
            result.append(row | {'model': kind, 'forecast': row['close'] * (1 + float(change)),
                                 'train_rows': len(train)})


def write_report(output, folds, forecasts, mode):
    output.mkdir(parents=True, exist_ok=True)
    display_model = 'price_only' if mode == 'price' else 'sentiment'
    predictions = sorted((r for r in forecasts if r['model'] == display_model),
                         key=lambda r: (r['exchange'], -r['mentions'], -r['social']))
    def direction(change):
        return 'Up' if change > 0.001 else 'Down' if change < -0.001 else 'Flat'
    metrics = []
    for exchange in SOURCES:
        for kind in ('sentiment', 'price_only', 'unchanged_close'):
            if mode == 'price' and kind == 'sentiment':
                continue
            subset = [r for r in folds if r['exchange'] == exchange
                      and r['model'] == (kind if kind != 'unchanged_close' else display_model)]
            if subset:
                actual = np.array([r['actual']/r['close']-1 for r in subset])
                predicted = np.array([r['forecast']/r['close']-1 if kind != 'unchanged_close'
                                      else 0 for r in subset])
                error = predicted - actual
                metrics.append((exchange, kind, len(subset), 10000*np.mean(abs(error)),
                                10000*np.sqrt(np.mean(error**2)),
                                100*np.mean(np.sign(actual)==np.sign(predicted))))
    def save_csv(name, header, records):
        with (output / name).open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(records)
    save_csv('walk_forward.csv', ['exchange','ticker','cutoff_utc','target_at_utc','model',
             'train_rows','close','forecast','actual'],
             ([r[k] for k in ('exchange','ticker','at','target_at','model','train_rows',
                              'close','forecast','actual')] for r in folds
              if mode != 'price' or r['model'] == 'price_only'))
    save_csv('metrics.csv', ['Exchange','Model','Observations','MAE (bp)','RMSE (bp)','Sign accuracy (%)'], metrics)
    def forecast_row(r):
        ticker = r['ticker']
        return (r['exchange'], ticker, ASSETS[ticker][1], r['at'].isoformat(), r['mentions'],
                f"{r['social']:+.2f}", 'Positive' if r['social']>0 else 'Negative' if r['social']<0 else 'Neutral',
                '/'.join(map(str,r['counts'])), f"{r['close']:,.2f}", f"{r['forecast']:,.2f}",
                direction(r['forecast']/r['close']-1),
                f"{r['support']:,.2f}", f"{r['resistance']:,.2f}", 'None')
    headers = ['Exchange','Ticker','Asset','Close time (UTC)','Mentions','Social sentiment','Sentiment direction',
               'Source counts¹','Close','Next close','Forecast direction','Support','Resistance','Position']
    save_csv('forecast.csv', headers, map(forecast_row, predictions))
    if mode == 'live':
        save_csv('coverage.csv', ['Exchange', 'Ticker', 'Cutoff UTC',
                 'Social source 1 items', 'Social source 2 items', 'Exa items'],
                 ((r['exchange'], r['ticker'], r['at'].isoformat(), *r['counts']) for r in predictions))
    def table(header, records):
        head = ''.join(f'<th>{escape(str(v))}</th>' for v in header)
        body = ''.join('<tr>' + ''.join(f'<td>{escape(str(v))}</td>' for v in row) + '</tr>' for row in records)
        return f'<div class="table"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'
    label = {'demo': 'SYNTHETIC DEMO DATA', 'live': 'LIVE SOURCES / RETROSPECTIVE EVALUATION',
             'replay': 'USER-SUPPLIED REPLAY DATA',
             'price': 'REAL PRICE BARS · SENTIMENT FEEDS PENDING'}[mode]
    missing = [r['ticker'] for r in predictions if not all(r['counts'])]
    coverage = ''
    if mode == 'live' and missing:
        coverage = '<p>At least one feed returned no eligible items in the final 72-hour window for ' + escape(', '.join(missing)) + '.</p>'
    sections = []
    for exchange, currency in [('HKEX','HKD'),('KRX','KRW')]:
        group = [r for r in predictions if r['exchange'] == exchange]
        max_mentions = max((r['mentions'] for r in group), default=1) or 1
        bars = ''.join(f'<div class="rank"><b>{r["ticker"]}</b><div><span style="width:{100*r["mentions"]/max_mentions:.1f}%"></span></div><small>{r["mentions"]} · {r["social"]:+.2f}</small></div>' for r in group)
        sections.append(f'<section><h2>{exchange} · {currency}</h2>{bars or "<p>Insufficient history for a forecast.</p>"}{table(headers,map(forecast_row,group))}</section>')
    metric_table = table(['Exchange','Model','Observations','MAE (bp)','RMSE (bp)','Sign accuracy (%)'],
                         (row[:3]+tuple(f'{v:.2f}' for v in row[3:]) for row in metrics))
    (output / 'report.html').write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Market Sentiment Monitor</title>
<style>body{{margin:0;background:#edf2f6;color:#14293a;font:15px system-ui}}main{{max-width:1400px;margin:auto;padding:28px}}
header{{background:#122e43;padding:30px;color:white;border-radius:18px}}header strong{{color:#89f1d5;font-size:12px;letter-spacing:.14em}}
section{{background:white;margin-top:18px;padding:22px;border-radius:14px}}h1,h2{{margin:.3em 0}}
.rank{{display:grid;grid-template-columns:90px minmax(70px,350px) 100px;gap:10px;align-items:center;margin:9px 0}}
.rank div{{background:#e6eef2;border-radius:8px;height:12px}}.rank span{{display:block;background:#007f72;height:100%;border-radius:8px}}
.table{{overflow:auto}}table{{border-collapse:collapse;width:100%;margin-top:14px}}th,td{{padding:9px;text-align:left;border-bottom:1px solid #dbe3ea}}th{{background:#edf6f5}}</style>
<main><header><strong>{label}</strong><h1>Market Sentiment Monitor</h1>
<p>Next-session closes for Hong Kong and South Korea. Mentions are ranked within each exchange.</p>{coverage}</header>
{''.join(sections)}<section><h2>Walk-forward validation</h2>{metric_table}
<p>¹ Source counts follow HKEX: LIHKG / Telegram / Exa and KRX: Naver / Telegram / Exa. Counts cover 72 hours before each close.</p>
<p>Support and resistance are rolling 20-session lows and highs. Position is None because the pipeline does not execute orders.</p>
</section></main></html>''', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('demo', 'replay', 'live', 'price'))
    parser.add_argument('--bars', type=Path)
    parser.add_argument('--events', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--as-of')
    parser.add_argument('--export-events', action='store_true')
    parser.add_argument('--prompt-keys', action='store_true',
                        help='Enter missing provider credentials privately in an interactive terminal')
    parser.add_argument('--out', type=Path, default=Path('report'))
    args = parser.parse_args()
    if args.mode == 'demo':
        bars, events = demo()
    else:
        if not args.bars:
            parser.error('--bars is required for replay or live')
        with args.bars.open(encoding='utf-8-sig') as stream:
            bars = list(csv.DictReader(stream))
        if args.mode == 'live':
            if not args.config:
                parser.error('--config is required for live')
            end = utc(args.as_of) if args.as_of else datetime.now(timezone.utc)
            start = end - timedelta(days=10)
            bars = [r for r in bars if start <= utc(r['close_at']) <= end]
            config = json.loads(args.config.read_text(encoding='utf-8'))
            if args.prompt_keys:
                for key in ('APIFY_TOKEN', 'EXA_API_KEY'):
                    if not os.environ.get(key):
                        os.environ[key] = getpass(f'{key}: ').strip()
            events = live_events(config, start, end)
            events = [e for e in events if isinstance(e.get('timestamp'), str)
                      and re.match(r'^\d{4}-\d\d-\d\dT.*(?:Z|[+-]\d\d:\d\d)$', e['timestamp'])]
            valid = []
            for event in events:
                try:
                    if start <= utc(event['timestamp']) <= end:
                        valid.append(event)
                except ValueError:
                    continue
            events = valid
        elif args.mode == 'replay':
            if not args.events:
                parser.error('--events is required for replay')
            events = [json.loads(line) for line in args.events.read_text(encoding='utf-8').splitlines() if line.strip()]
        else:
            events = []
    rows = point_in_time(bars, events)
    folds, forecasts = evaluate(rows)
    write_report(args.out, folds, forecasts, args.mode)
    if args.export_events:
        with (args.out / 'events.jsonl').open('w', encoding='utf-8') as stream:
            for event in events:
                stream.write(json.dumps(event, ensure_ascii=False) + '\n')
    print(f'{len(rows)} price bars, {len(events)} raw text items, {len(folds)} validation predictions')
    if not forecasts:
        print('Insufficient labelled history. Supply more price sessions and aligned historical events.')


if __name__ == '__main__':
    main()
