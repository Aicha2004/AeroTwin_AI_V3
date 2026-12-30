import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from fastapi.testclient import TestClient
import engine
import monitoring
import copilot
from main import app

def raw(n=8):
    a=np.zeros((n,26))
    a[:,0]=1
    a[:,1]=np.arange(1,n+1)
    a[:,engine.INDICES[1:]]=engine.MEAN[1:]
    return '\n'.join(' '.join(map(str,row)) for row in a).encode()

class UpgradeTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.db=patch.object(monitoring,'DB',Path(self.tmp.name)/'test.sqlite3')
        self.db.start()
        self.c=TestClient(app)
        self.gen=self.c.post('/api/upload',files={'file':('test.txt',raw())}).json()['generation']
    def tearDown(self):
        self.c.delete('/api/upload')
        self.db.stop()
        self.tmp.cleanup()
    def test_audit_persistence(self):
        with patch('engine.predict',side_effect=lambda x:np.full(len(x),42.,np.float32)):
            self.assertEqual(self.c.get('/api/replay/1',params={'generation':self.gen}).status_code,200)
        s=self.c.get('/api/monitoring').json()
        self.assertEqual(s['total'],1)
        self.assertEqual(s['success'],1)
        self.assertEqual(s['events'][0]['cycles'],8)
        self.assertEqual(len(s['model_sha256']),64)
        self.assertEqual(monitoring.summary()['events'][0]['details']['endpoint_rul'],42)
    def test_report_causality(self):
        seen=[]
        def fake(x):
            seen.append(x.copy())
            return np.full(len(x),42.,np.float32)
        with patch('engine.predict',side_effect=fake):
            r=self.c.get('/api/copilot/1/3',params={'generation':self.gen})
        self.assertEqual(r.status_code,200)
        x=r.json()
        self.assertEqual(x['evidence']['cycle'],3)
        self.assertEqual(x['evidence']['prediction'],42)
        self.assertEqual(x['evidence']['test_mae'],20.742241349220276)
        self.assertEqual(x['mode'],'Evidence report')
        data=engine.parse_telemetry(raw())[1]
        np.testing.assert_array_equal(seen[0][0],engine.windows(data[:3])[-1])
    def test_ollama_offline(self):
        with patch('engine.predict',side_effect=lambda x:np.full(len(x),42.,np.float32)),patch('copilot.ollama',side_effect=OSError()):
            x=self.c.get('/api/copilot/1/4',params={'generation':self.gen,'use_llm':True}).json()
        self.assertIsNone(x['llm_text'])
        self.assertIn('unavailable',x['llm_status'])
        self.assertTrue(x['findings'])
    def test_shift(self):
        x=self.c.get('/api/shift/1/5',params={'generation':self.gen}).json()
        self.assertEqual(x['rows'],5)
        self.assertEqual(len(x['sensors']),len(engine.SENSORS))
        self.assertAlmostEqual(x['extreme_pct'],0)
    def test_invalid(self):
        self.assertEqual(self.c.get('/api/shift/1/9',params={'generation':self.gen}).status_code,400)
        self.assertEqual(self.c.get('/api/copilot/1/2',params={'generation':self.gen,'task':'invalid'}).status_code,400)
        self.assertEqual(self.c.get('/api/copilot/1/2',params={'generation':self.gen-1}).status_code,409)
    def test_llm_not_required(self):
        with patch('engine.predict',side_effect=lambda x:np.full(len(x),42.,np.float32)),patch('copilot.ollama') as mocked:
            self.c.get('/api/copilot/1/1',params={'generation':self.gen})
            mocked.assert_not_called()
if __name__=='__main__': unittest.main()
