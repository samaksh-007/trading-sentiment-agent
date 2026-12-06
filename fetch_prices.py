"""Fetch completed daily price bars from the Yahoo Finance chart endpoint."""
import argparse
import csv
from datetime import datetime, time, timedelta, timezone
import json
from pathlib import Path
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

from agent import ASSETS, utc


def fetch(end, days):
    query = urlencode({'period1': int((end - timedelta(days=days)).timestamp()),
                       'period2': int(end.timestamp()), 'interval': '1d'})
    result = []
    for ticker, (exchange, _, _) in ASSETS.items():
        url = f'https://query1.finance.yahoo.com/v8/finance/chart/{quote(ticker)}?{query}'
        with urlopen(Request(url, headers={'User-Agent': 'Mozilla/5.0'}), timeout=20) as response:
            payload = json.load(response)['chart']['result'][0]
        zone = ZoneInfo('Asia/Hong_Kong' if exchange == 'HKEX' else 'Asia/Seoul')
        cutoff = time(16, 10) if exchange == 'HKEX' else time(15, 30)
        prices = payload['indicators']['quote'][0]
        rows = []
        for stamp, close, low, high in zip(payload['timestamp'], prices['close'], prices['low'], prices['high']):
            session = datetime.fromtimestamp(stamp, zone).date()
            close_at = datetime.combine(session, cutoff, zone).astimezone(timezone.utc)
            if close_at <= end and None not in (close, low, high):
                rows.append((ticker, close_at.isoformat(), close, low, high))
        if not rows:
            raise ValueError(f'No completed daily bars for {ticker}')
        result.extend(rows)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--as-of')
    parser.add_argument('--days', type=int, default=90)
    parser.add_argument('--out', type=Path, default=Path('bars.csv'))
    args = parser.parse_args()
    rows = fetch(utc(args.as_of) if args.as_of else datetime.now(timezone.utc), args.days)
    with args.out.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('ticker','close_at','close','low','high'))
        writer.writerows(rows)
    print(f'Wrote {len(rows)} completed daily bars for {len(ASSETS)} tickers.')
