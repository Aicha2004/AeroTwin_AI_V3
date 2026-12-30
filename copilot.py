"""Evidence-first simulation summaries; optional allowlisted Ollama evidence selection."""
import csv, json, urllib.request, urllib.error, os, re
import engine

TASKS={'summary','uncertainty','sensitivity','data_quality'}

def evidence(data,cycle,engine_id):
    # Only observed records through the requested cycle are used.
    if not 1<=cycle<=len(data): raise ValueError('Cycle not present.')
    past=data[:cycle]
    x=engine.explain(past,cycle)
    z=engine.standardized(past)[-1]
    sensors=[{'sensor':s,'z':round(float(z[engine.FEATURES.index(s)]),4)} for s in engine.SENSORS]
    p=x['prediction']
    with (engine.ART/'test_metrics.csv').open(newline='') as f:
        metrics=next(r for r in csv.DictReader(f) if r['model']==engine.CONFIG['model_choice'])
    return {'engine_id':engine_id,'cycle':cycle,'prediction':round(p,3),
            'interval':[round(max(0,p-engine.RADIUS),3),round(p+engine.RADIUS,3)],
            'priority':'Review' if p<=30 else 'Watch' if p<=60 else 'Monitor',
            'deviations':sorted(sensors,key=lambda a:abs(a['z']),reverse=True),
            'extreme_count':sum(abs(a['z'])>3 for a in sensors),'sensitivity':x['effects'][:5],
            'test_mae':float(metrics['mae']),'test_rmse':float(metrics['rmse']),
            'limits':'Simulated FD001, reference interval calibrated at endpoints only. Priority categories illustrative; sensitivity is not causal; z-score flags are not diagnosis.'}

def deterministic(task,e):
    p=e['prediction']; a,b=e['interval']; s=e['deviations'][0]; effect=e['sensitivity'][0]
    report=[f"ENG-{e['engine_id']:03d}, observed cycle {e['cycle']}: estimated RUL {p:.1f} cycles.",
            f"Illustrative priority: {e['priority']}. Reference interval: {a:.1f}–{b:.1f} cycles."]
    if task in ('summary','data_quality'):
        report.append(f"{e['extreme_count']} retained sensors exceed |z| > 3 at this cycle. Largest absolute standardized value: {s['sensor']} ({s['z']:+.2f}). This does not establish a fault.")
    if task in ('summary','sensitivity'):
        report.append(f"Replacing the {effect['feature']} history with its training mean changed estimated RUL by {effect['effect']:+.1f} cycles. This is a model perturbation, not a physical cause.")
    if task in ('summary','uncertainty'):
        report.append(f"The reference band spans {b-a:.1f} cycles. The held-out endpoint MAE is {e['test_mae']:.2f} cycles, not a per-engine error guarantee; replay coverage is not established.")
    return report

def render_selection(answer, facts):
    """Accept only existing fact IDs, never model-authored prose or numbers."""
    if not isinstance(answer,str) or len(answer)>2000:
        raise ValueError('Invalid selection response.')
    parsed=json.loads(answer)
    if not isinstance(parsed,dict) or set(parsed)!={'selection'}:
        raise ValueError('Unknown response fields.')
    chosen=parsed['selection']
    allowed={key for key in facts if key not in {'f0','f1'}}
    if (not isinstance(chosen,list) or not 1<=len(chosen)<=min(3,len(allowed))
            or any(not isinstance(x,str) or x not in allowed for x in chosen)
            or len(set(chosen))!=len(chosen)):
        raise ValueError('Selection must contain unique allowed fact IDs.')
    return '\n\n'.join([facts['f0'],facts['f1']]+[facts[x] for x in chosen]+[
        'Simulated FD001 research only. Reference intervals are endpoint-calibrated; priorities are illustrative; neither perturbations nor sensor flags establish a diagnosis.'])

def ollama(task,e):
    """Model selects existing evidence; server renders approved numeric statements."""

    model=os.environ.get('AEROTWIN_OLLAMA_MODEL','qwen2.5:3b')
    if not re.fullmatch(r'[A-Za-z0-9_.:/-]{1,100}',model): raise ValueError('Invalid local model name.')
    # Ignore proxy environment and prohibit redirects outside localhost.
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self,*args,**kwargs): return None
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
    def request(path,payload=None,timeout=3):
        req=urllib.request.Request('http://127.0.0.1:11434'+path,
           data=None if payload is None else json.dumps(payload).encode(),
           headers={'Content-Type':'application/json'})
        with opener.open(req,timeout=timeout) as r:
            return json.loads(r.read(256000))
    tags=request('/api/tags')
    if model not in {x.get('name') for x in tags.get('models',[])}:
        raise ValueError('Requested Ollama model is not installed.')
    facts={f'f{i}':v for i,v in enumerate(deterministic(task,e))}
    candidates={key:value for key,value in facts.items() if key not in {'f0','f1'}}
    prompt=('Select one to three most relevant fact IDs from the candidate facts for the requested focus. '
       'Return ONLY a JSON object with key selection and an array of unique allowed IDs. '
       'Example: {"selection":["f2"]}. Do not write prose, numbers, or new facts. '
       'Focus: '+task+'\nCandidate facts:\n'+json.dumps(candidates))
    out=request('/api/generate',{'model':model,'prompt':prompt,'stream':False,'format':'json',
                          'options':{'temperature':0,'num_predict':80}},timeout=150)
    return model,render_selection(out.get('response'),facts)
