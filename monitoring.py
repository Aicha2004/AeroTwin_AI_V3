"""Local inference audit and descriptive telemetry-shift indicators."""
import hashlib
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import engine

DB=Path(os.environ.get('AEROTWIN_DB',Path(__file__).resolve().parent/'runtime'/'monitoring.sqlite3'))

@lru_cache(maxsize=1)
def model_id():
    return hashlib.sha256((engine.ART/'GRU.pt').read_bytes()).hexdigest()

@contextmanager
def connect():
    DB.parent.mkdir(parents=True,exist_ok=True)
    c=sqlite3.connect(DB,timeout=10)
    c.row_factory=sqlite3.Row
    c.execute('CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, timestamp TEXT NOT NULL, kind TEXT NOT NULL, status TEXT NOT NULL, latency_ms REAL NOT NULL, engine_id INTEGER, cycles INTEGER, model_id TEXT NOT NULL, details TEXT NOT NULL)')
    try:
        with c: yield c
    finally: c.close()

def log(kind,status,ms,engine_id=None,cycles=None,details=None):
    with connect() as c:
        c.execute('INSERT INTO events (timestamp,kind,status,latency_ms,engine_id,cycles,model_id,details) VALUES (?,?,?,?,?,?,?,?)',
                  (datetime.now(timezone.utc).isoformat(timespec='seconds'),kind,status,float(ms),engine_id,cycles,model_id(),json.dumps(details or {},allow_nan=False)))

def shift(data):
    """Descriptive statistics, not statistical drift tests or safety thresholds."""
    z=engine.standardized(data).astype(float)
    result=[]
    for s in engine.SENSORS:
        col=z[:,engine.FEATURES.index(s)]
        result.append({'sensor':s,'mean_z':float(col.mean()),'std_z':float(col.std()),'extreme_pct':float(100*np.mean(np.abs(col)>3))})
    return {'rows':len(data),'sensors':sorted(result,key=lambda r:abs(r['mean_z']),reverse=True),
            'extreme_pct':float(np.mean([r['extreme_pct'] for r in result])),
            'note':'Descriptive shift relative to training normalization. Degradation, operating regimes and shift may be confounded; this is not calibrated drift detection.'}

def summary():
    with connect() as c:
        rows=[dict(r) for r in c.execute('SELECT * FROM events ORDER BY id DESC LIMIT 100')]
        total=c.execute('SELECT COUNT(*), SUM(CASE WHEN status=\'ok\' THEN 1 ELSE 0 END) FROM events').fetchone()
        latency=[r[0] for r in c.execute('SELECT latency_ms FROM events WHERE kind=\'replay\' AND status=\'ok\' ORDER BY id DESC LIMIT 1000')]
    for r in rows: r['details']=json.loads(r['details'])
    return {'total':total[0],'success':total[1] or 0,'recent_replay_count':len(latency),
            'median_replay_ms':float(np.median(latency)) if latency else None,
            'p95_replay_ms':float(np.percentile(latency,95)) if latency else None,
            'model_sha256':model_id(),'events':rows,'scope':'Local request logs. Replay latency includes all cycles, not per-cycle inference; success means request completed, not prediction accuracy.'}
