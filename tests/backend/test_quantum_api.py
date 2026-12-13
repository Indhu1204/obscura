import json, unittest
from io import BytesIO
from pathlib import Path
from backend.import_research import build_catalog, sync
from backend.app import application

class BackendTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls): cls.data=build_catalog()
 def request(self,path,query=''):
  captured={}
  def start(status,headers): captured['status']=status
  body=b''.join(application({'REQUEST_METHOD':'GET','PATH_INFO':path,'QUERY_STRING':query,'wsgi.input':BytesIO()},start))
  return captured['status'],json.loads(body)
 def test_import_phase5_is_null_and_gate_blocked(self):
  rows=[r for r in self.data['experiments'] if r['phase_id']=='5']
  self.assertTrue(rows);self.assertTrue(all(r['metrics']['test'] is None for r in rows))
  self.assertEqual(self.data['phase5_gate']['test_data_accessed'],False)
 def test_phase41_exact_final_metrics(self):
  rows={r['name']:r for r in self.data['experiments'] if r['experiment_id'].startswith('F41_TEST_')}
  self.assertAlmostEqual(rows['Original RBF SVM']['metrics']['test']['average_precision'],.3227468,places=6)
  self.assertAlmostEqual(rows['Original QSVC']['metrics']['test']['average_precision'],.1416248,places=6)
  self.assertAlmostEqual(rows['Optimized QSVC']['metrics']['test']['average_precision'],.2474458,places=6)
  self.assertAlmostEqual(rows['Matched RBF SVM']['metrics']['test']['average_precision'],.1621829,places=6)
  self.assertEqual(len({r['evaluation']['test_window_id'] for r in rows.values()}),1)
 def test_api_filter_pagination_and_detail(self):
  status,d=self.request('/api/quantum/experiments','phase=5&limit=2')
  self.assertEqual(status,'200 OK');self.assertEqual(len(d['experiments']),2);self.assertEqual(d['total'],28)
  status,d=self.request('/api/quantum/experiments/P5_C_SELECTED2_PLUS_SUPERVISED_LATENT2_RY_RZ_RING')
  self.assertEqual(status,'200 OK');self.assertIsNone(d['experiment']['metrics']['test'])
 def test_api_rejects_unsafe_or_invalid_input(self):
  self.assertEqual(self.request('/api/quantum/experiments/..%2Fsecrets')[0],'404 Not Found')
  self.assertEqual(self.request('/api/quantum/experiments','limit=1000')[0],'400 Bad Request')
  self.assertEqual(self.request('/api/quantum/experiments','unknown=x')[0],'400 Bad Request')
 def test_comparison_groups_preserve_windows(self):
  _,d=self.request('/api/quantum/comparisons')
  pairs=[p for p in d['paired_test_comparisons'] if p['phase_id']=='4.1']
  self.assertTrue(pairs)
  self.assertTrue(all(p['left']['evaluation']['test_window_id']==p['right']['evaluation']['test_window_id']==p['window_id'] for p in pairs))
  self.assertIn('future evaluation pending',d['phase5_notice'])
 def test_public_payload_omits_private_source_paths(self):
  _,d=self.request('/api/quantum/experiments','limit=100')
  self.assertTrue(all('source_metadata' not in r and 'training_ids_sha256' not in r for r in d['experiments']))
  self.assertTrue(all('validation_split_id' not in r['evaluation'] for r in d['experiments']))
  self.assertTrue(all(not any(len(token)>=32 and all(c in '0123456789abcdef' for c in token.lower()) for token in (r['evaluation'].get('test_window_id') or '').split('-')) for r in d['experiments']))
 def test_sync_is_idempotent_in_record_identity(self):
  a=sync();b=sync()
  self.assertEqual([r['experiment_id'] for r in a['experiments']],[r['experiment_id'] for r in b['experiments']])
 def test_artifact_source_hashes_unchanged(self):
  manifest=json.loads(Path('backend/data/source_integrity.json').read_text())
  import hashlib
  for item in manifest['files']:
   self.assertEqual(hashlib.sha256(Path(item['path']).read_bytes()).hexdigest(),item['sha256'],item['path'])

if __name__=='__main__':unittest.main()
