import json
import unittest
from io import BytesIO
from uuid import uuid4

from backend.app import create_app
from backend.simulation_service import SimulationService

BASE={"amount":"2200","currency":"INR","merchant":"NOVA MARKET","location":"Bengaluru","device":"Recognised mobile device","category":"groceries","scenario":"normal"}

class SwipeApiTests(unittest.TestCase):
 def setUp(self):
  self.service=SimulationService(max_transactions=3,max_requests_per_minute=20)
  self.app=create_app(allowed_origins={'https://demo.example'},simulation_service=self.service)
  self.a=uuid4().hex;self.b=uuid4().hex
 def request(self,path,*,method='GET',body=None,session=None,key=None,content_type='application/json',origin=None):
  raw=b'' if body is None else body if isinstance(body,bytes) else json.dumps(body).encode()
  env={'REQUEST_METHOD':method,'PATH_INFO':path,'QUERY_STRING':'','CONTENT_TYPE':content_type,'CONTENT_LENGTH':str(len(raw)),'wsgi.input':BytesIO(raw)}
  if session is not None:env['HTTP_X_OBSCURA_SESSION']=session
  if key is not None:env['HTTP_IDEMPOTENCY_KEY']=key
  if origin:env['HTTP_ORIGIN']=origin
  out={}
  def start(status,headers):out['status']=status;out['headers']=dict(headers)
  result=b''.join(self.app(env,start))
  return int(out['status'].split()[0]),json.loads(result) if result else None,out['headers']
 def create(self,session=None,key=None,body=None):
  return self.request('/api/transactions/simulate',method='POST',body=BASE if body is None else body,session=session or self.a,key=key or uuid4().hex)
 def test_success_has_educational_provenance_and_explained_outcome(self):
  status,d,_=self.create()
  self.assertEqual(status,200);self.assertEqual(d['source'],'educational_simulation')
  self.assertEqual(d['model']['name'],'Educational Fraud Simulation');self.assertEqual(d['model']['version'],None)
  self.assertIn('not a probability',d['risk_score']['semantics'])
  self.assertEqual(d['decision']['outcome'],'APPROVED');self.assertFalse(d['risk_signals'])
  self.assertEqual([x['stage'] for x in d['investigation']],['payment_initiated','transaction_received','input_validated','signals_evaluated','decision_generated'])
  self.assertGreaterEqual(d['processing_time_ms'],0)
 def test_rules_use_transaction_fields_not_scenario_label(self):
  unusual=dict(BASE,amount='50000',location='Reykjavik',device='Unrecognised browser',category='electronics',scenario='normal')
  status,d,_=self.create(body=unusual)
  self.assertEqual(status,200);self.assertEqual(d['decision']['outcome'],'DECLINED')
  codes={s['code'] for s in d['risk_signals']}
  self.assertEqual(codes,{'amount_far_above_demo_reference','location_differs_from_demo_profile','device_not_recognised_in_demo_profile','category_differs_from_demo_profile'})
  scenario_only=dict(BASE,scenario='suspicious_device')
  _,plain,_=self.create(session=self.b,body=scenario_only)
  self.assertEqual(plain['risk_signals'],[]);self.assertEqual(plain['decision']['outcome'],'APPROVED')
 def test_validation_rejects_missing_invalid_and_extra_fields(self):
  for body in ({k:v for k,v in BASE.items() if k!='merchant'},dict(BASE,amount=-1),dict(BASE,amount='NaN'),dict(BASE,amount='1.001'),dict(BASE,currency='CAD'),dict(BASE,scenario='unknown'),dict(BASE,scenario=[]),dict(BASE,device=[]),dict(BASE,card_number='4111111111111111'),dict(BASE,merchant='sample@example.com'),dict(BASE,location='555 123 4567')):
   status,_,_=self.create(body=body);self.assertEqual(status,400,body)
 def test_malformed_json_and_request_size_content_type(self):
  self.assertEqual(self.request('/api/transactions/simulate',method='POST',body=b'{',session=self.a,key=uuid4().hex)[0],400)
  self.assertEqual(self.request('/api/transactions/simulate',method='POST',body=BASE,session=self.a,key=uuid4().hex,content_type='text/plain')[0],415)
  self.assertEqual(self.request('/api/transactions/simulate',method='POST',body=b'x'*16385,session=self.a,key=uuid4().hex)[0],413)
  no_length={'REQUEST_METHOD':'POST','PATH_INFO':'/api/transactions/simulate','QUERY_STRING':'','CONTENT_TYPE':'application/json','wsgi.input':BytesIO(b'{}')}
  out={};result=b''.join(self.app(no_length,lambda s,h:out.update(status=s)));self.assertIn('411',out['status'])
 def test_lookup_history_replay_and_reset(self):
  _,d,_=self.create();tid=d['transaction_id']
  self.assertEqual(self.request('/api/transactions/'+tid,session=self.a)[1]['transaction_id'],tid)
  history=self.request('/api/transactions/session',session=self.a)[1]['transactions'];self.assertEqual(len(history),1)
  replay=self.request('/api/transactions/'+tid+'/replay',method='POST',session=self.a)[1]
  self.assertTrue(replay['replayed']);self.assertEqual(replay['decision'],d['decision']);self.assertIn('no new evaluation',replay['investigation'][-1]['message'])
  reset=self.request('/api/transactions/reset',method='POST',session=self.a)[1];self.assertEqual(reset['transactions_cleared'],1)
  self.assertEqual(self.request('/api/transactions/session',session=self.a)[1]['transactions'],[])
  self.assertEqual(self.request('/api/transactions/'+tid,session=self.a)[0],404)
 def test_idempotency_prevents_duplicates_and_rejects_payload_reuse(self):
  key=uuid4().hex
  _,a,_=self.create(key=key);_,again,_=self.create(key=key)
  self.assertEqual(a['transaction_id'],again['transaction_id']);self.assertTrue(again['idempotent_replay'])
  changed=dict(BASE,amount='2400')
  self.assertEqual(self.create(key=key,body=changed)[0],409)
  self.assertEqual(len(self.request('/api/transactions/session',session=self.a)[1]['transactions']),1)
 def test_session_isolation_and_bad_session(self):
  _,d,_=self.create(session=self.a)
  self.assertEqual(self.request('/api/transactions/'+d['transaction_id'],session=self.b)[0],404)
  self.assertEqual(self.request('/api/transactions/session',session='bad-token')[0],400)
  self.assertEqual(self.request('/api/transactions/session',session=self.b)[1]['transactions'],[])
 def test_wrong_method_and_unknown_transaction_route(self):
  self.assertEqual(self.request('/api/transactions/session',method='POST',session=self.a)[0],405)
  self.assertEqual(self.request('/api/transactions/simulate',method='GET',session=self.a)[0],405)
  status,error,_=self.request('/api/quantum/overview',method='POST')
  self.assertEqual(status,405);self.assertEqual(error['error'],'GET only')
  self.assertEqual(self.request('/api/transactions/not-an-id',session=self.a)[0],404)
 def test_history_limit_and_request_limit(self):
  for _ in range(3): self.assertEqual(self.create()[0],200)
  self.assertEqual(self.create()[0],429)
  tiny=SimulationService(max_requests_per_minute=1)
  app=create_app(allowed_origins=set(),simulation_service=tiny)
  self.app=app;self.create(session=self.b)
  self.assertEqual(self.create(session=self.b)[0],429)
 def test_signal_details_and_threshold_policy_are_explicit(self):
  _,d,_=self.create(body=dict(BASE,amount='50000',currency='INR'))
  s=d['risk_signals'][0]
  self.assertEqual(s['code'],'amount_far_above_demo_reference');self.assertGreater(s['points'],0);self.assertTrue(s['explanation'])
  self.assertEqual(d['risk_score']['scale_max'],10);self.assertIn('REVIEW REQUIRED',d['decision']['policy'])
 def test_cors_preflight_session_and_existing_quantum_contract(self):
  status,_,headers=self.request('/api/transactions/session',session=self.a,origin='https://demo.example')
  self.assertEqual(status,200);self.assertEqual(headers['Access-Control-Allow-Origin'],'https://demo.example')
  self.assertIn('X-Obscura-Session',headers['Access-Control-Allow-Headers'])
  self.assertEqual(self.request('/api/transactions/session',session=self.a,method='OPTIONS',origin='https://demo.example')[0],204)
  status,overview,_=self.request('/api/quantum/overview')
  self.assertEqual(status,200);self.assertEqual(overview['experiment_count'],94)
 def test_service_contains_no_rf_v2_adapter_or_model_reference(self):
  from pathlib import Path
  text=(Path(__file__).resolve().parents[2]/'backend'/'simulation_service.py').read_text(encoding='utf-8').lower()
  self.assertNotIn('obscura_scorer',text);self.assertNotIn('predict_proba',text);self.assertNotIn('rf_v2',text)

if __name__=='__main__':unittest.main()
