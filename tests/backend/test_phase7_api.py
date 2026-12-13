import json
import re
import unittest
from io import BytesIO
from pathlib import Path

from backend.app import application, create_app
from backend.import_research import ROOT, build_catalog

class Phase7ApiAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.catalog=build_catalog()
    def request(self,path,query='',method='GET',origin=None,app=application):
        out={}
        def start(status,headers):out['status']=status;out['headers']=dict(headers)
        env={'REQUEST_METHOD':method,'PATH_INFO':path,'QUERY_STRING':query,'wsgi.input':BytesIO()}
        if origin:env['HTTP_ORIGIN']=origin
        data=b''.join(app(env,start))
        try:payload=json.loads(data) if data else None
        except ValueError:payload=data
        return out['status'],payload,out['headers']
    def test_all_94_ids_unique_and_status_counts_preserved(self):
        rows=self.catalog['experiments'];ids=[r['experiment_id'] for r in rows]
        self.assertEqual(len(rows),94);self.assertEqual(len(ids),len(set(ids)))
        self.assertEqual({s:sum(r['status']==s for r in rows) for s in ('completed','failed','skipped','blocked')},{'completed':83,'failed':4,'skipped':3,'blocked':4})
        self.assertEqual({p:sum(r['phase_id']==p for r in rows) for p in ('2.5','3','4','4.1','5')},{'2.5':10,'3':14,'4':30,'4.1':12,'5':28})
    def test_phase5_metrics_match_source_registry_and_tests_stay_null(self):
        src=json.loads((ROOT/'obscura_quantum/phase5/phase5_experiment_registry.json').read_text(encoding='utf-8'))['records']
        rows={r['experiment_id']:r for r in self.catalog['experiments'] if r['phase_id']=='5'}
        self.assertEqual(set(rows),{r['experiment_id'] for r in src})
        for r in src:
            d=rows[r['experiment_id']]
            self.assertEqual(d['status'],r['status']);self.assertEqual(d['metrics']['test'],r['metrics_test'])
            if r['metrics_validation'] is not None:self.assertEqual(d['metrics']['validation']['average_precision'],r['metrics_validation'].get('average_precision'))
        self.assertTrue(all(r['metrics']['test'] is None for r in rows.values()))
        self.assertFalse(self.catalog['phase5_gate']['test_data_accessed'])
        self.assertAlmostEqual(rows['P5_C_SELECTED2_PLUS_SUPERVISED_LATENT2_RY_RZ_RING']['metrics']['validation']['average_precision'],.40579103417598,places=10)
        self.assertAlmostEqual(rows['P5_B_SELECTED2_PLUS_SUPERVISED_LATENT2_RBF']['metrics']['validation']['average_precision'],.10608042759059498,places=10)
    def test_phase41_source_metric_values_and_pair_window(self):
        rows={r['name']:r for r in self.catalog['experiments'] if r['experiment_id'].startswith('F41_TEST_')}
        self.assertEqual(len({r['evaluation']['test_window_id'] for r in rows.values()}),1)
        for name,value in [('Original RBF SVM',.3227468),('Original QSVC',.1416248),('Optimized QSVC',.2474458),('Matched RBF SVM',.1621829)]:self.assertAlmostEqual(rows[name]['metrics']['test']['average_precision'],value,places=6)
    def test_phase3_and_phase4_registry_ids_statuses_and_metrics_are_retained(self):
        p3=json.loads((ROOT/'obscura_quantum/phase3/artifacts/phase3_final/results.json').read_text(encoding='utf-8'))
        rows={r['experiment_id']:r for r in self.catalog['experiments']}
        import re
        for name,metrics in p3['metrics'].items():
            eid='P3_'+re.sub('[^A-Za-z0-9]+','_',name).strip('_').upper()
            self.assertEqual(rows[eid]['metrics']['validation']['average_precision'],metrics['validation']['average_precision'])
            self.assertEqual(rows[eid]['metrics']['test']['average_precision'],metrics['test']['average_precision'])
        p4=json.loads((ROOT/'obscura_quantum/phase4/results/experiment_registry.json').read_text(encoding='utf-8'))
        for source in p4:
            self.assertIn(source['experiment_id'],rows)
            self.assertEqual(rows[source['experiment_id']]['source_status'],source['status'])
    def test_phase25_source_baselines_and_sweep_metrics_are_retained(self):
        root=ROOT/'obscura_quantum'/'artifacts'
        base=json.loads((root/'experiment_results.json').read_text(encoding='utf-8-sig'))
        rows={r['experiment_id']:r for r in self.catalog['experiments']}
        for key,eid in [('QSVC_Aer_fidelity','P25_BASE_QSVC'),('classical_RBF_SVM','P25_BASE_RBF')]:
            source=base['models'][key];normalized=rows[eid]
            self.assertEqual(normalized['metrics']['validation']['average_precision'],source['validation_metrics']['average_precision'])
            self.assertEqual(normalized['metrics']['test']['average_precision'],source['test_metrics']['average_precision'])
        sweep=json.loads((root/'training_size_sweep.json').read_text(encoding='utf-8-sig'))
        for row in sweep['training_size_results']:
            window=next(w for w in row['test_windows'] if w['rows']==100000)
            for kind in ('qsvc','classical'):
                model='QSVC' if kind=='qsvc' else 'CLASSICAL'
                eid=f"P25_SIZE_{row['training_rows']}_{model}_100K"
                metric=window[f'{kind}_metrics_at_frozen_validation_threshold']
                self.assertEqual(rows[eid]['metrics']['test']['average_precision'],metric['average_precision'])
    def test_read_endpoints_content_and_empty_page(self):
        self.assertEqual(self.request('/')[0],'200 OK')
        status,overview,_=self.request('/api/quantum/overview');self.assertEqual(status,'200 OK');self.assertEqual(overview['experiment_count'],94)
        self.assertIn('Validation result only — future evaluation pending.',overview['phase5_notice'])
        self.assertEqual(len(self.request('/api/quantum/phases')[1]['phases']),5)
        self.assertEqual(self.request('/api/quantum/experiments','limit=100')[1]['total'],94)
        self.assertIsNotNone(self.request('/api/quantum/experiments/P5_C_SELECTED2_PLUS_SUPERVISED_LATENT2_RY_RZ_RING')[1]['experiment'])
        pairs=self.request('/api/quantum/comparisons')[1]['paired_test_comparisons'];f41=[p for p in pairs if p['phase_id']=='4.1'];self.assertEqual(len(f41),6);self.assertTrue(all(p['left']['evaluation']['test_window_id']==p['right']['evaluation']['test_window_id']==p['window_id'] for p in f41))
        self.assertTrue(all(p['left']['evaluation']['test_window_id']==p['right']['evaluation']['test_window_id']==p['window_id'] for p in pairs))
        self.assertEqual(len(self.request('/api/quantum/reports')[1]['reports']),5)
        status,empty,_=self.request('/api/quantum/experiments','offset=1000&limit=10');self.assertEqual(status,'200 OK');self.assertEqual(empty['experiments'],[]);self.assertEqual(empty['total'],94)
    def test_phase5_validation_pair_uses_source_values_and_same_window(self):
        d=self.request('/api/quantum/comparisons')[1]['phase5_validation_comparison']
        self.assertEqual(d['qsvc']['evaluation']['validation_window_id'],d['matched_rbf']['evaluation']['validation_window_id'])
        self.assertAlmostEqual(d['qsvc']['metrics']['validation']['average_precision'],.40579103417598,places=10)
        self.assertAlmostEqual(d['matched_rbf']['metrics']['validation']['average_precision'],.10608042759059498,places=10)
        self.assertIsNone(d['qsvc']['metrics']['test'])
    def test_malformed_queries_unknown_and_missing_ids(self):
        for q in ('phase','limit=%ZZ','phase=5&phase=4','limit=oops','limit=1000','notallowed=1'):
            self.assertEqual(self.request('/api/quantum/experiments',q)[0],'400 Bad Request',q)
        for path in ('/api/quantum/experiments/NO_SUCH','/api/quantum/experiments/../../README.md','/api/quantum/reports/nope','/../README.md'):
            self.assertEqual(self.request(path)[0],'404 Not Found',path)
        self.assertEqual(self.request('/api/quantum/overview',method='POST')[0],'405 Method Not Allowed')
    def test_allowlisted_cors_and_health(self):
        app=create_app(self.catalog,allowed_origins={'https://obscura.example'})
        status,health,_=self.request('/healthz',app=app);self.assertEqual(status,'200 OK');self.assertEqual(health['records'],94)
        _,_,headers=self.request('/api/quantum/overview',origin='https://obscura.example',app=app);self.assertEqual(headers['Access-Control-Allow-Origin'],'https://obscura.example')
        _,_,headers=self.request('/api/quantum/overview',origin='https://evil.example',app=app);self.assertNotIn('Access-Control-Allow-Origin',headers)
        self.assertEqual(self.request('/api/quantum/overview',method='OPTIONS',origin='https://obscura.example',app=app)[0],'204 No Content')
    def test_public_api_omits_hashes_paths_and_internal_metadata(self):
        _,d,_=self.request('/api/quantum/experiments','limit=100')
        self.assertEqual(len(d['experiments']),94)
        raw=json.dumps(d)
        for secret in ('C:\\Users\\Admin','configuration_fingerprint','source_metadata','validation_split_id','source_file','training_ids_sha256'):
            self.assertNotIn(secret,raw)
        self.assertEqual(re.findall(r'\b[0-9a-f]{32,}\b',raw,re.I),[])
        for row in d['experiments']:
            self.assertTrue(all(not any(len(part)>=32 and all(c in '0123456789abcdef' for c in part.lower()) for part in (row['evaluation'].get(k) or '').split('-')) for k in ('validation_window_id','test_window_id')))

if __name__=='__main__':unittest.main()
