"""Causal RUL inference from the supplied FD001 checkpoint; no raw data is persisted."""
import json
import threading
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
ART=ROOT/'artifacts'
CONFIG=json.loads((ART/'config.json').read_text())
FEATURES=CONFIG['features']
COLS=['engine','cycle','setting_1','setting_2','setting_3']+[f'sensor_{i}' for i in range(1,22)]
INDICES=[COLS.index(f) for f in FEATURES]
SENSORS=[f for f in FEATURES if f.startswith('sensor_')]
MEAN=np.array(CONFIG['scaler_mean'])
SCALE=np.array(CONFIG['scaler_scale'])
WINDOW=CONFIG['window']
RADIUS=CONFIG['conformal_radius']
MAX_BYTES=20*1024*1024
MAX_ROWS=100000
_model=None
_lock=threading.Lock()

def parse_telemetry(raw):
    """Accept C-MAPSS whitespace format, with exactly 26 finite columns."""
    if not raw or len(raw)>MAX_BYTES:
        raise ValueError('Upload a nonempty C-MAPSS text file of at most 20 MB.')
    try:
        rows=[]
        for line in raw.decode('utf-8-sig').splitlines():
            if not line.strip(): continue
            vals=line.split()
            if len(vals)!=26: raise ValueError('Expected 26 whitespace-separated C-MAPSS columns per row.')
            rows.append([float(v) for v in vals])
            if len(rows)>MAX_ROWS: raise ValueError('Maximum 100,000 telemetry rows.')
        a=np.array(rows,dtype=np.float64)
    except (UnicodeError,OverflowError) as e: raise ValueError('Invalid numeric C-MAPSS text file.') from e
    if a.ndim!=2 or a.shape[1]!=26 or not np.isfinite(a).all():
        raise ValueError('Telemetry must contain 26 finite numeric columns.')
    ids=a[:,:2]
    if np.any(ids<1) or np.any(ids>100000) or np.any(ids!=np.floor(ids)):
        raise ValueError('Engine IDs and cycles must be positive integers <= 100000.')
    if np.max(np.abs(a[:,2:]))>1e9: raise ValueError('Telemetry values outside supported numeric range.')
    a=a[np.lexsort((a[:,1],a[:,0]))]
    engines={}
    for i in np.unique(a[:,0]).astype(int):
        data=a[a[:,0]==i]
        if len(data)>2000 or not np.array_equal(data[:,1],np.arange(1,len(data)+1)):
            raise ValueError(f'Engine {i}: cycles must be contiguous, unique and start at 1 (max 2000).')
        engines[int(i)]=data
    return engines

def standardized(data):
    return ((data[:,INDICES]-MEAN)/SCALE).astype(np.float32)

def windows(data):
    z=standardized(data)
    padded=np.concatenate([np.repeat(z[:1],WINDOW-1,axis=0),z],axis=0)
    return np.stack([padded[i:i+WINDOW] for i in range(len(z))])

def load_model():
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                import torch
                from torch import nn
                class RecurrentRegressor(nn.Module):
                    def __init__(self):
                        super().__init__()
                        w=CONFIG['width']
                        self.sequence=nn.GRU(len(FEATURES),w,batch_first=True,num_layers=2,dropout=.1)
                        self.head=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,32),nn.GELU(),nn.Dropout(.1),nn.Linear(32,1))
                    def forward(self,x):
                        z,_=self.sequence(x)
                        return self.head(z[:,-1,:]).squeeze(-1)
                torch.set_num_threads(min(4,torch.get_num_threads()))
                m=RecurrentRegressor()
                m.load_state_dict(torch.load(ART/'GRU.pt',map_location='cpu',weights_only=True),strict=True)
                _model=m.eval()
    return _model

def predict(x):
    import torch
    m=load_model()
    with torch.inference_mode():
        out=np.concatenate([m(torch.from_numpy(b)).numpy() for b in np.array_split(x,max(1,(len(x)+127)//128))])
    out=np.maximum(out*CONFIG['target_scale'],0)
    if not np.isfinite(out).all(): raise RuntimeError('Nonfinite predictions; review telemetry.')
    return out

def make_replay(data):
    z=standardized(data)
    p=predict(windows(data))
    idx=[FEATURES.index(s) for s in SENSORS]
    return {'cycles':data[:,1].astype(int).tolist(),'prediction':p.tolist(),
            'lower':np.maximum(0,p-RADIUS).tolist(),'upper':(p+RADIUS).tolist(),
            'sensors':{s:data[:,COLS.index(s)].tolist() for s in SENSORS},
            'deviations':{s:z[:,FEATURES.index(s)].tolist() for s in SENSORS},
            'flag_count':(np.abs(z[:,idx])>3).sum(axis=1).tolist()}

def explain(data,cycle):
    if cycle<1 or cycle>len(data): raise ValueError('Cycle not present.')
    w=windows(data[:cycle])[-1:]
    variants=np.repeat(w,len(FEATURES)+1,axis=0)
    for i in range(len(FEATURES)): variants[i+1,:,i]=0
    p=predict(variants)
    out=[{'feature':f,'effect':float(p[i+1]-p[0])} for i,f in enumerate(FEATURES)]
    return {'cycle':cycle,'prediction':float(p[0]),'effects':sorted(out,key=lambda x:abs(x['effect']),reverse=True)}
