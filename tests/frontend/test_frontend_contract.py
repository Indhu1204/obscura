import subprocess
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
class ExistingFrontendContract(unittest.TestCase):
 def test_existing_routes_and_workflows_remain(self):
  html=(ROOT/'public/index.html').read_text(encoding='utf-8')
  for token in ('#intel','#lab','#arena','#tx','#res','#swipe','FileReader','function route()','function build()'):
   self.assertIn(token,html,token)
 def test_duplicate_destinations_are_consolidated(self):
  import re
  html=(ROOT/'public/index.html').read_text(encoding='utf-8')
  nav=html[html.index('<nav id="nv">'):html.index('</nav>')]
  self.assertNotIn('Quantum Registry',nav)
  self.assertNotIn('Circuit Studio</a>',nav)
  self.assertNotIn('<section id="quantum"',html)
  self.assertNotIn('<section id="circuit-studio"',html)
  self.assertIn("aliases={quantum:'res','circuit-studio':'lab'}",html)
  ids=re.findall(r'<section\s+id="([^"]+)"',html)
  self.assertEqual(len(ids),len(set(ids)))
  links=set(re.findall(r'href="#([^"]+)"',html))
  links-={'${i}','${nx[0]}','${pv[0]}'}
  self.assertTrue(links <= set(ids))
  self.assertIn('Validation result only '+chr(8212)+' future evaluation pending.',(ROOT/'backend/app.py').read_text(encoding='utf-8'))
 def test_dashboard_controls_and_charts_are_present(self):
  html=(ROOT/'public/index.html').read_text(encoding='utf-8')
  for token in ('id="research-registry"','id="qphase"','id="qmodel"','id="qstatus"','id="qsplit"','id="qsearch"','id="qdetail"','role="img"','phase5_validation_comparison','test_window_id','runtime-config.js','OBSCURA_CONFIG','Complete model architecture','architecture-node','id="circuit-explorer"'):
   self.assertIn(token,html,token)
  api=(ROOT/'backend/app.py').read_text(encoding='utf-8')
  self.assertIn('Validation result only',api)
 def test_production_build_requires_explicit_api_origin(self):
  script=(ROOT/'scripts/build_frontend.mjs').read_text(encoding='utf-8')
  self.assertIn('OBSCURA_API_BASE_URL',script);self.assertIn('https:',script)
 def test_swipe_lab_is_backend_connected_and_educational_only(self):
  html=(ROOT/'public/index.html').read_text(encoding='utf-8')
  for token in ('href="#swipe"','id="swipe"','id="demoCard"','id="swipeTerminal"','id="swipeScenario"','id="swipeAmount"','id="swipeCurrency"','id="swipeMerchant"','id="swipeLocation"','id="swipeDevice"','submitSwipe','replaySwipe','resetSwipe','X-Obscura-Session','Idempotency-Key','/simulate','/replay','No new evaluation'):
   self.assertIn(token,html,token)
  self.assertIn('Educational Fraud Simulation',html)
  self.assertIn('RF V2 is an optional trained model mode',html)
 def test_swipe_submission_uses_post_without_native_form_navigation(self):
  html=(ROOT/'public/index.html').read_text(encoding='utf-8')
  swipe=html[html.index('id="swipe"'):html.index('</section>',html.index('id="swipe"'))]
  script=html[html.index("(()=>{const configuredApiBase="):]
  self.assertNotIn('<form',swipe.lower())
  for button in ('id="submitSwipe" class="btn" type="button"','id="replaySwipe" type="button"','id="resetSwipe" type="button"'):
   self.assertIn(button,swipe)
  self.assertIn("api=apiOrigin+'/api/transactions'",script)
  self.assertIn("request(endpoint,{method:'POST',body,key:pendingKey})",script)
  self.assertIn("addEventListener('click',submit)",script)
  self.assertIn("addEventListener('drop',e=>{e.preventDefault()",script)
  self.assertIn("if(e.dataTransfer.getData('text/plain')==='obscura-synthetic-card')submit()",script)
  self.assertIn('showResult(result)',script)
  self.assertIn('pendingPayload!==encoded',script)
  self.assertIn("throw Error(data.error||`Request failed (${response.status}).`)",script)
 def test_swipe_interactions_issue_post_and_render_result(self):
  subprocess.run(['node',str(ROOT/'tests'/'frontend'/'swipe_interaction_test.mjs')],cwd=ROOT,check=True)
 def test_circuit_studio_interaction_uses_backend_preview(self):
  subprocess.run(['node',str(ROOT/'tests'/'frontend'/'circuit_studio_test.mjs')],cwd=ROOT,check=True)
 def test_variable_qubit_playground_is_inside_quantum_lab(self):
  html=(ROOT/'public/index.html').read_text(encoding='utf-8')
  lab=html[html.index('<section id="lab"'):html.index('</section>',html.index('<section id="lab"'))]
  for token in ('id="circuit-explorer"','id="circuitMode"','value="custom"','id="customQubits"',
                'id="customDepth"','id="customRotationGate"','id="customEntanglement"',
                'id="customEntangler"','id="customReset"','id="circuitGateHelp"',
                'Custom experimental configuration &mdash; not a frozen research result.'):
   self.assertIn(token,lab,token)
  for i in range(8):
   self.assertIn(f'id="customAngle{i}"',lab)
   self.assertIn(f'id="customRotationQ{i}"',lab)
  self.assertNotIn('<section id="custom',html)
  self.assertIn('for(let q=0;q<qubits;q++)',html)
  self.assertIn('configuration.qubits',html)
 def test_dataset_circuit_workflow_has_two_sample_backend_previews(self):
  html=(ROOT/'public/index.html').read_text(encoding='utf-8')
  ui=(ROOT/'public/dataset-circuit-ui.js').read_text(encoding='utf-8')
  prep=(ROOT/'public/dataset-circuit.js').read_text(encoding='utf-8')
  for token in ('dataset-circuit.js','dataset-circuit-ui.js','id="circuit-explorer"'):
   self.assertIn(token,html)
  for token in ('dsSample','dsSampleB','dsCompare','dsComparisonTabs','dsDifferences','getPreview','validatePreview','function svg(','changeFeatures','dsCircuitDiagram','dataset_ref','sample_index','feature_names','ObscuraOpenDatasetCircuit','location.hash=\'#lab\'','datasetCircuitPanel'):
   self.assertIn(token,ui)
  profiler=(ROOT/'public/dataset-profiler.js').read_text(encoding='utf-8')
  ingestion=(ROOT/'public/dataset-evaluation-ui.js').read_text(encoding='utf-8')
  self.assertIn('<a href="#lab" id="ipQuantum"',profiler)
  self.assertIn("else location.hash='#lab'",ingestion)
  self.assertIn("scrollIntoView({behavior:'smooth',block:'start'})",ui)
  self.assertIn("api+'/preview'",ui)
  self.assertIn('id="dsSimulation"',ui)
  self.assertIn('Exact CPU statevector results',ui)
  self.assertIn('data.execution?.available!==true',ui)
  self.assertIn("Cannot reach the Quantum API at '+apiOrigin+'. Check the configured API origin",ui)
  self.assertIn("CORS allowlist for '+location.origin+'.",ui)
  self.assertIn("$('dsGenerate').addEventListener('click',()=>preview())",ui)
  self.assertIn("async function preview(){if(!active?.verified)return",ui)
  self.assertIn("'Generating a validated preview from this transaction and selected dataset features...'",ui)
  self.assertIn('one indicator per category',prep)
  self.assertIn('unknown indicators',prep)
 def test_dataset_profiler_uses_real_profiles_and_protects_features(self):
  subprocess.run(['node',str(ROOT/'tests'/'frontend'/'dataset_profiler_test.mjs')],cwd=ROOT,check=True)
  html=(ROOT/'public/index.html').read_text(encoding='utf-8')
  profiler=(ROOT/'public/dataset-profiler.js').read_text(encoding='utf-8')
  circuit=(ROOT/'public/dataset-circuit-ui.js').read_text(encoding='utf-8')
  self.assertIn('id="intelProfiler"',html)
  self.assertIn('dataset-profiler.js',html)
  for token in ('standard_deviation','histogram','duplicate_timestamps','HIGH POTENTIAL RELEVANCE','LABEL / TARGET','rf_fields','quantum_eligible','obscura:quantum-feature-selection','Fraud-versus-legitimate comparisons are unavailable'):
   self.assertIn(token,profiler,token)
  for token in ('id="ipSearch"','aria-label="Search dataset columns"',"['missing','Has missing values']",'ipResultCount','Go to Quantum Lab','Advanced analysis','Review recommended'):
   self.assertIn(token,profiler,token)
  self.assertIn('obscura:quantum-feature-selection',circuit)
  self.assertNotIn('JSON.stringify(current.rows)',profiler)
 def test_intelligence_csv_feature_ui_escapes_names_without_external_scope(self):
  html=(ROOT/'public/index.html').read_text(encoding='utf-8')
  start=html.index("let quantumFeatureIndices=[],quantumDatasetKey='';")
  end=html.index('/* arena */',start)
  workflow=html[start:end]
  self.assertIn('function escapeKernelHtml(value)',workflow)
  self.assertIn('escapeKernelHtml(S.cols[i])',workflow)
  self.assertIn('featureNames.map(escapeKernelHtml)',workflow)
  self.assertNotIn('esc(',workflow)
 def test_intelligence_kernel_fit_uses_selected_features_and_ordered_split(self):
  html=(ROOT/'public/index.html').read_text(encoding='utf-8')
  service=(ROOT/'backend'/'quantum_kernel.py').read_text(encoding='utf-8')
  self.assertIn('id="quantumFeatureChoices"',html)
  self.assertNotIn('id="pc"',html)
  for token in ('prepareKernelData','trainRows=S.rows.slice(0,split)','testRows=S.rows.slice(split)','/api/quantum-kernel/fit','X-Obscura-Session','FIT COMPLETE','View predictions in Transactions','window.OBSCURA_EXPERIMENTAL_QSVC_RUN','threshold_source','Decision margin'):
   self.assertIn(token,html,token)
  for token in ('statevector','SVC(kernel="precomputed"','average_precision_score','no QPU execution','_select_threshold','validation tail','"predictions": predictions','"confusion": {'):
   self.assertIn(token,service,token)
 def test_transaction_dataset_ingestion_formats_and_limits(self):
  subprocess.run(['node',str(ROOT/'tests'/'frontend'/'dataset_evaluation_ingestion_test.mjs')],cwd=ROOT,check=True)
  ui=(ROOT/'public/dataset-evaluation-ui.js').read_text(encoding='utf-8')
  for token in ('accept=".csv,text/csv','/transactions/evaluate','Idempotency-Key','field_mapping','exportPredCsv','exportReportJson','predictionFilter','scoreFilter','Upload your transaction dataset','Download sample CSV template','Analyse transactions','datasetLoaded','datasetExplore','Classical RBF'):
   self.assertIn(token,ui)
 def test_model_arena_and_quantum_lab_share_dataset_identity(self):
  ui=(ROOT/'public/dataset-evaluation-ui.js').read_text(encoding='utf-8')
  circuit=(ROOT/'public/dataset-circuit-ui.js').read_text(encoding='utf-8')
  for token in ('datasetKey:crypto.randomUUID()','window.OBSCURA_DATASET_SELECTION','datasetExplore','Upload a CSV file','Structurally valid rows','/datasets/register','obscura:dataset-registered'):
   self.assertIn(token,ui)
  for token in ('active.dataset_ref','dataset_ref','sample_index:i','feature_names','validatePreview','X-Obscura-Session','Dataset session expired'):
   self.assertIn(token,circuit)
 def test_model_results_transfer_to_transactions_page(self):
  subprocess.run(['node',str(ROOT/'tests'/'frontend'/'model_results_handoff_test.mjs')],cwd=ROOT,check=True)
 def test_model_arena_pipeline_displays_real_stage_inputs_and_outputs(self):
  js=(ROOT/'public/dataset-evaluation-ui.js').read_text(encoding='utf-8')
  html=(ROOT/'public/index.html').read_text(encoding='utf-8')
  for token in ('arenaPipeline','pipeline-track','pipelineDetail','data-pipeline-stage','INPUT','WHAT HAPPENS','OUTPUT SO FAR',
                'RF V2 returns fraud probabilities','QSVC returns decision margins','rows scored by both','matching decisions'):
   self.assertIn(token,js,token)
  for token in ('.pipeline-node.is-active','.pipeline-io section:hover','.pipeline-controls','.pipeline-stage-title'):
   self.assertIn(token,html,token)
  self.assertIn('state.results&&state.qsvcResults',js)
 def test_transactions_comparison_reports_only_observed_model_agreement(self):
  js=(ROOT/'public/dataset-evaluation-ui.js').read_text(encoding='utf-8')
  html=(ROOT/'public/index.html').read_text(encoding='utf-8')
  for token in ('const comparisonHtml=hasBoth','common=rf.filter(x=>qmap.has(x.row_index))','matching decisions','different decisions',
                'QSVC scores are decision margins; compare their labels and metrics only on the overlapping scored rows.',
                'sharedRowIds=hasBoth','matchedMetrics=run=>'):
   self.assertIn(token,js,token)
  self.assertIn('.tx-agreement-track span',html)
 def test_three_circuit_experiences_have_separate_inputs_outputs_and_navigation(self):
  html=(ROOT/'public/index.html').read_text(encoding='utf-8')
  js=(ROOT/'public/dataset-evaluation-ui.js').read_text(encoding='utf-8')
  for phrase in ('Circuit used by the saved fraud model','Verified research circuits','Build and simulate your own circuit',
                 'actual preprocessed angles','archived four-qubit','manual circuit settings','does not perform fraud detection',
                 'decision margin','statevector probabilities','id="goResearchCircuit"','id="goCustomCircuit"'):
   self.assertIn(phrase,html,phrase)
  for phrase in ('goResearchCircuit','goCustomCircuit','dispatchEvent(new Event(\'change\'))','refreshPreset()','queueCustom()'):
   self.assertIn(phrase,html,phrase)
  self.assertIn("circuit_preview:result.circuit_preview",js)
  self.assertIn('renderSavedQsvcCircuit(models.qsvc)',js)
  self.assertIn('Actual preprocessed angles from this transaction',js)
  self.assertIn('These probabilities describe the circuit state; they are not fraud probabilities.',js)
  ui=(ROOT/'public/dataset-evaluation-ui.js').read_text(encoding='utf-8')
  self.assertEqual(ui.count('id="datasetModelState"'),1)
  self.assertEqual(ui.count('id="qsvcModelState"'),1)
  for token in ('/transactions/evaluate','/qsvc/predict','/qsvc/status','datasetCompareModels','datasetConfigureRf','datasetConfigureQsvc','publishModelRun','transactionModelResults'):
   self.assertIn(token,ui,token)
  circuit=(ROOT/'public/dataset-circuit-ui.js').read_text(encoding='utf-8')
  self.assertIn('data-show-sample="A"',circuit);self.assertIn('data-show-sample="B"',circuit)
  self.assertNotIn('JSON.stringify(active.rows)',circuit)
 def test_stage12_model_selector_and_circuit_studio_contracts(self):
  html=(ROOT/'public/index.html').read_text(encoding='utf-8')
  tokens=('id="swipeModel"','value="rf_v2"','id="rfAdvanced"','id="rfTransTime"','id="rfCardId"','id="rfGender"','id="rfCategory"','id="rfDob"','id="rfCityPop"','id="rfLat"','id="rfLong"','id="rfMerchLat"','id="rfMerchLong"',"request(endpoint,{method:'POST'","endpoint=rf?'/rf-v2':'/simulate'",'showRFResult(result)','id="circuit-explorer"','id="circuitFeatureMap"','id="circuitDiagram"','id="circuitConfiguration"',"api=origin+'/api/circuit-studio'")
  for token in tokens:self.assertIn(token,html,token)
  adapter=(ROOT/'backend/rf_v2_adapter.py').read_text(encoding='utf-8')
  for token in ('EXPECTED_ARCHIVE_SHA256','state={}','explain=False, commit=True','no simulation fallback'):
   self.assertIn(token,adapter,token)
 def test_backend_transaction_routes_use_separate_simulation_service(self):
  app=(ROOT/'backend/app.py').read_text(encoding='utf-8')
  service=(ROOT/'backend/simulation_service.py').read_text(encoding='utf-8')
  for route in ('/api/transactions/simulate','/api/transactions/session','/api/transactions/reset','/replay'):
   self.assertIn(route,app)
  for token in ('educational_simulation','Educational Fraud Simulation','risk_signals','idempotency','session_ttl_seconds','max_transactions'):
   self.assertIn(token,service)
if __name__=='__main__':unittest.main()



