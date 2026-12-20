"""
Totals per day since the app went online, for the page about the server: page opens, figures, waiting times.

They are in one table, counts.csv (day, what, number), in a folder that survives a restart. Nothing in it is about a
person, a file or a single figure.
"""

import csv
import os
import threading
import time
from collections import Counter
from pathlib import Path

LONGEST = 'longest wait'  # the only number that is not a sum
PROBLEMS = (OSError, ValueError, KeyError, TypeError)  # the folder is gone or full, or the table is damaged


def _join(total, new):
    for key, n in new.items(): total[key] = max(total[key], n) if key[1] == LONGEST else total[key] + n
    return total


class Counts:
    def __init__(self, folder=None):
        # the folder is not made here: if it is missing, the storage is not connected, and the totals would be lost
        self.file = Path(folder) / 'counts.csv' if folder and Path(folder).is_dir() and os.access(folder, os.W_OK) else None
        self.new, self.lock = Counter(), threading.Lock()  # what is not in the table yet

    def add(self, numbers):
        """Adds to the numbers of today, e.g. {'page opened': 1}."""
        if not self.file: return
        day = time.strftime('%Y-%m-%d', time.gmtime())
        with self.lock: _join(self.new, {(day, what): n for what, n in numbers.items()})

    def _saved(self):
        if not self.file.exists(): return Counter()
        with open(self.file, newline='') as f:
            return Counter({(row['day'], row['what']): float(row['number']) for row in csv.DictReader(f)})

    def save(self):
        """Adds what is new to the table. It is read again each time, as two servers share it for a moment during an
        update. If something is wrong the table is left as it is, and the next save tries again."""
        with self.lock:
            if not self.new: return
            try:
                total = _join(self._saved(), self.new)
                part = self.file.with_suffix('.tmp')
                with open(part, 'w', newline='') as f:
                    csv.writer(f).writerows([('day', 'what', 'number'),
                                             *((*key, int(n) if n == int(n) else round(n, 1)) for key, n in sorted(total.items()))])
                part.replace(self.file)
                self.new.clear()
            except PROBLEMS as e: print(f'counts.csv could not be saved: {e!r}')

    def totals(self):
        """All days together, with the figures of each month (the last 24). None if they are not kept."""
        if not self.file: return None
        with self.lock:
            try: days = _join(self._saved(), self.new)
            except PROBLEMS: return None
        total, months = Counter(), Counter()
        for (day, what), n in days.items():
            _join(total, {('', what): n})
            if what == 'figures done': months[day[:7]] += n
        total = Counter({what: n for (_, what), n in total.items()})
        most = lambda kind: sorted(([what.removeprefix(kind), n] for what, n in total.items() if what.startswith(kind)), key=lambda x: -x[1])
        today = time.strftime('%Y-%m-%d', time.gmtime())
        since = min((day for day, _ in days), default=today)
        month, every = since[:7], []
        while month <= today[:7]:
            every.append([month, months[month]])
            year, m = int(month[:4]), int(month[5:])
            month = f'{year + m // 12}-{m % 12 + 1:02}'
        done = total['figures done']
        return {'since': since, 'opened': total['page opened'], 'done': done, 'failed': total['figures failed'],
                'refused': total['figures refused'], 'waited': total['seconds waited'] / done if done else None,
                'longest': total[LONGEST], 'drawing': total['seconds drawing'], 'months': every[-24:],
                'plots': most('plot '), 'atlases': most('atlas ')[:10]}
