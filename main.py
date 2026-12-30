"""Local research dashboard; one uploaded telemetry session in memory."""
import csv
import importlib.util
import threading
import time
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
import engine
import monitoring
import copilot

ROOT=Path(__file__).resolve().parent
app=FastAPI(title='AeroTwin AI',version='0.3.1')
app.mount('/static',StaticFiles(directory=ROOT/'static'),name='static')
lock=threading.Lock()
session={'engines':{},'name':'','generation':0}

def read_records(name):
    with (engine.ART/name).open(newline='',encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    for row in rows:
        for k,v in row.items():
            try: row[k]=float(v)
            except (ValueError,TypeError): pass
        if 'engine' in row: row['engine']=int(row['engine'])
        if 'last_observed_cycle' in row: row['last_observed_cycle']=int(row['last_observed_cycle'])
    return rows

@app.get('/')
def home(): return FileResponse(ROOT/'static/index.html')

@app.get('/api/overview')
def overview():
    return {'config':engine.CONFIG,'fleet':read_records('test_predictions.csv'),
            'validation':read_records('validation_metrics.csv'),'test':read_records('test_metrics.csv'),
            'history':read_records('training_history.csv')}

@app.get('/api/health')
def health():
    return {'checkpoint_present':(engine.ART/'GRU.pt').is_file(),
            'torch_available':importlib.util.find_spec('torch') is not None}

@app.get('/plots/{name}')
def plots(name:str):
    if name not in {'training_curves.png','test_evaluation.png','uncertainty.png'}: raise HTTPException(404)
    return FileResponse(engine.ART/name,media_type='image/png')

@app.post('/api/upload')
async def upload(file:UploadFile=File(...)):
    raw=await file.read(engine.MAX_BYTES+1)
    if len(raw)>engine.MAX_BYTES: raise HTTPException(413,'Maximum upload is 20 MB.')
    try: data=await run_in_threadpool(engine.parse_telemetry,raw)
    except ValueError as e: raise HTTPException(400,str(e)) from e
    with lock:
        session['engines']=data
        session['name']=Path(file.filename or 'telemetry.txt').name
        session['generation']+=1
        return {'generation':session['generation'],'name':session['name'],
                'engines':[{'id':k,'cycles':len(v)} for k,v in data.items()]}

def get_data(engine_id,generation):
    with lock:
        if generation!=session['generation']: raise HTTPException(409,'Upload changed; select an engine again.')
        if engine_id not in session['engines']: raise HTTPException(404,'Engine not found; upload telemetry first.')
        return session['engines'][engine_id]

@app.get('/api/replay/{engine_id}')
def replay(engine_id:int,generation:int):
    data=get_data(engine_id,generation)
    start=time.perf_counter()
    try:
        result=engine.make_replay(data)
        ms=(time.perf_counter()-start)*1000
        monitoring.log('replay','ok',ms,engine_id,len(data),{'endpoint_rul':result['prediction'][-1]})
        return result
    except (ImportError,OSError,RuntimeError) as e:
        monitoring.log('replay','error',(time.perf_counter()-start)*1000,engine_id,len(data),{'error_type':type(e).__name__})
        raise HTTPException(503,'GRU unavailable or incompatible. Verify PyTorch and the bundled checkpoint.') from e

@app.get('/api/explain/{engine_id}/{cycle}')
def explain(engine_id:int,cycle:int,generation:int):
    data=get_data(engine_id,generation)
    try: return engine.explain(data,cycle)
    except ValueError as e: raise HTTPException(400,str(e)) from e
    except (ImportError,OSError,RuntimeError) as e: raise HTTPException(503,'GRU unavailable or incompatible.') from e

@app.delete('/api/upload')
def clear():
    with lock:
        session['engines']={}
        session['name']=''
        session['generation']+=1
    return {'cleared':True}

@app.get('/api/monitoring')
def monitor():
    return monitoring.summary()

@app.get('/api/shift/{engine_id}/{cycle}')
def shift(engine_id:int,cycle:int,generation:int):
    data=get_data(engine_id,generation)
    if not 1<=cycle<=len(data): raise HTTPException(400,'Cycle not present.')
    return monitoring.shift(data[:cycle])

@app.get('/api/copilot/{engine_id}/{cycle}')
def copilot_report(engine_id:int,cycle:int,generation:int,task:str='summary',use_llm:bool=False):
    if task not in copilot.TASKS: raise HTTPException(400,'Unknown report task.')
    data=get_data(engine_id,generation)
    start=time.perf_counter()
    try:
        e=copilot.evidence(data,cycle,engine_id)
    except ValueError as exc: raise HTTPException(400,str(exc)) from exc
    except (ImportError,OSError,RuntimeError) as exc: raise HTTPException(503,'GRU unavailable.') from exc
    report={'evidence':e,'findings':copilot.deterministic(task,e),'mode':'Evidence report','llm_text':None,'llm_status':'Not requested'}
    if use_llm:
        try:
            model,answer=copilot.ollama(task,e)
            report.update(mode='Evidence report + validated local selection',llm_text=answer,llm_status=model)
        except (OSError,ValueError,KeyError,TypeError) as exc:
            report['llm_status']='Ollama unavailable or selection rejected; evidence report retained.'
    monitoring.log('copilot','ok',(time.perf_counter()-start)*1000,engine_id,cycle,{'task':task,'llm':bool(report['llm_text'])})
    return report
