from datetime import timedelta
import unittest
from unittest.mock import patch

import agent


class AgentTest(unittest.TestCase):
    def test_point_in_time_eligibility_and_duplicates(self):
        bars, _ = agent.demo()
        ticker = '0700.HK'
        bars = [bar for bar in bars if bar['ticker'] == ticker][:2]
        close = agent.utc(bars[0]['close_at'])
        bullish = {'ticker': ticker, 'source': 'lihkg', 'id': 'one',
                   'timestamp': close.isoformat(), 'text': '看好'}
        later = bullish | {'id': 'two', 'available_at': (close + timedelta(seconds=1)).isoformat(),
                           'text': '看淡'}
        rows = agent.point_in_time(bars, [bullish, bullish, later])
        self.assertEqual([1, 0, 0], rows[0]['counts'])
        self.assertEqual(0.5, rows[0]['social'])
        self.assertEqual([2, 0, 0], rows[1]['counts'])
        self.assertEqual(rows[1]['close'], rows[0]['actual'])
        self.assertIsNone(rows[1]['actual'])

    def test_every_validation_fold_excludes_unresolved_labels(self):
        rows = agent.point_in_time(*agent.demo())
        actual_forecast = agent.forecast
        def check(train, test, result):
            self.assertLess(max(row['target_at'] for row in train), min(row['at'] for row in test))
            self.assertEqual({train[0]['exchange']}, {row['exchange'] for row in train + test})
            actual_forecast(train, test, result)
        with patch.object(agent, 'forecast', side_effect=check):
            folds, future = agent.evaluate(rows)
        self.assertGreater(len(folds), 500)
        self.assertEqual(10, len([row for row in future if row['model'] == 'sentiment']))
