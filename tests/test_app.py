import unittest
from unittest.mock import patch
import numpy as np
from fastapi.testclient import TestClient
import engine
from main import app

def raw(n=5):
    a=np.zeros((n,26))
    a[:,0]=1
    a[:,1]=np.arange(1,n+1)
    a[:,engine.INDICES[1:]]=engine.MEAN[1:]
    return '\n'.join(' '.join(map(str,row)) for row in a).encode()

class Tests(unittest.TestCase):
    def setUp(self): self.c=TestClient(app)
    def test_artifacts(self):
        r=self.c.get('/api/overview').json()
        self.assertEqual(len(r['fleet']),100)
        self.assertEqual(r['config']['model_choice'],'GRU')
        p=np.array([x['champion_prediction'] for x in r['fleet']])
        y=np.array([x['true_rul'] for x in r['fleet']])
        self.assertAlmostEqual(np.sqrt(np.mean((p-y)**2)),28.183224,places=4)
        self.assertAlmostEqual(np.mean(np.abs(p-y)),20.742241,places=4)
    def test_causal_padding(self):
        data=engine.parse_telemetry(raw(40))[1]
        w=engine.windows(data)
        self.assertEqual(w.shape,(40,30,18))
        np.testing.assert_allclose(w[0],np.repeat(w[0,:1],30,axis=0))
        np.testing.assert_allclose(w[:15],engine.windows(data[:15]))
    def test_invalid(self):
        for blob in (b'',b'bad',raw().replace(b'1.0 2.0',b'1.0 1.0',1),raw().replace(b'642.687',b'nan',1)):
            self.assertEqual(self.c.post('/api/upload',files={'file':('bad.txt',blob)}).status_code,400)
    def test_replay_and_explain(self):
        k=self.c.post('/api/upload',files={'file':('test.txt',raw())}).json()['generation']
        with patch('engine.predict',side_effect=lambda x:np.full(len(x),40.,np.float32)):
            out=self.c.get('/api/replay/1',params={'generation':k}).json()
            self.assertEqual(out['prediction'],[40.]*5)
            self.assertEqual(out['lower'],[0.]*5)
            x=self.c.get('/api/explain/1/3',params={'generation':k}).json()
            self.assertEqual(len(x['effects']),18)
            self.assertEqual(x['cycle'],3)
            self.assertEqual(self.c.get('/api/explain/1/6',params={'generation':k}).status_code,400)
        self.c.delete('/api/upload')
        self.assertEqual(self.c.get('/api/replay/1',params={'generation':k}).status_code,409)
    def test_home_and_plot(self):
        self.assertEqual(self.c.get('/').status_code,200)
        self.assertEqual(self.c.get('/plots/training_curves.png').status_code,200)
        self.assertEqual(self.c.get('/plots/GRU.pt').status_code,404)
    def test_real_checkpoint_if_torch_available(self):
        import importlib.util
        if importlib.util.find_spec('torch') is None: self.skipTest('PyTorch not installed in test environment')
        out=engine.predict(engine.windows(engine.parse_telemetry(raw())[1]))
        self.assertEqual(out.shape,(5,))
        self.assertTrue(np.isfinite(out).all())
if __name__=='__main__': unittest.main()
