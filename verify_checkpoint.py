"""Verify actual local inference, optionally compare official test endpoints to Colab export."""
import argparse,csv
from pathlib import Path
import numpy as np
import engine
p=argparse.ArgumentParser()
p.add_argument('telemetry',nargs='?',type=Path)
args=p.parse_args()
engine.load_model()
sample=np.zeros((1,engine.WINDOW,len(engine.FEATURES)),dtype=np.float32)
print('GRU checkpoint loaded; smoke prediction:',float(engine.predict(sample)[0]))
if args.telemetry:
    data=engine.parse_telemetry(args.telemetry.read_bytes())
    with (engine.ART/'test_predictions.csv').open() as f:
        expected={int(r['engine']):r for r in csv.DictReader(f)}
    if set(data)!=set(expected) or any(len(data[k])!=int(expected[k]['last_observed_cycle']) for k in data):
        raise SystemExit('Telemetry is not the matching official FD001 test fleet.')
    ids=sorted(data)
    pred=engine.predict(np.stack([engine.windows(data[i])[-1] for i in ids]))
    ref=np.array([float(expected[i]['champion_prediction']) for i in ids])
    error=np.abs(pred-ref)
    print('Compared endpoints:',len(ids))
    print('Maximum difference (cycles):',float(error.max()))
    print('Mean difference (cycles):',float(error.mean()))
    if error.max()>0.05:
        raise SystemExit('MISMATCH: review model, data and preprocessing.')
    print('PASS: matches Colab predictions within 0.05 cycles.')
