import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import vm from 'node:vm';

let source=readFileSync('public/dataset-evaluation-ui.js','utf8');
source=source.replace(/window\.ObscuraDatasetParser=.*?;window\.ObscuraSavedQSVC=.*?;mount\(\);\s*\}\)\(\);\s*$/,'window.workflowTest={state,publishModelRun,renderTransactionModelResults,renderExperimentalQsvcResults};})();');
const elements={
 datasetViewTransactions:{hidden:true},transactionModelResults:{innerHTML:''},transactionExperimentalQsvcResults:{innerHTML:''},
 txModelSelect:{value:'',onchange:null},txModelFilter:{value:'',onchange:null},
 txModelSearch:{value:'',oninput:null},txModelMore:null,
};
const window={OBSCURA_CONFIG:{apiBaseUrl:''},dispatchEvent(){return true}};
const context={window,document:{getElementById:id=>elements[id]||null},location:{origin:'http://localhost',href:'http://localhost/#tx'},
 sessionStorage:{getItem:()=>null,setItem(){}},crypto:{randomUUID:()=> 'a'.repeat(32)},URL,Event};
vm.runInNewContext(source,context);
const api=window.workflowTest,active={datasetKey:'dataset-shared-1',name:'same-upload.csv',labelIndex:5,
 headers:['trans_date_trans_time','cc_num','merchant','category','amt','Class','transaction_id'],
 rows:[['2024-01-01T00:00:00Z','4111111111111111','Morrow Market','food','24.50','0','private-tx-1'],
       ['2024-01-02T00:00:00Z','5555555555554444','North Travel','travel','180.00','1','private-tx-2'],
       ['2024-01-03T00:00:00Z','4000000000000002','River Books','retail','12.00','0','private-tx-3']]};
window.OBSCURA_ACTIVE_DATASET=active;api.state.dataset=active;
api.publishModelRun('rf_v2',{model:'RF V2',source:'saved predict_proba scorer',threshold:.4,score_type:'Fraud probability',
 metrics:{accuracy:.5,precision:1,recall:.5,f1:.67,average_precision:.8,roc_auc:.75,metric_rows:2},
 predictions:[{row_index:0,prediction:'LEGIT',score:.12,label:0},{row_index:1,prediction:'FRAUD',score:.82,label:1}],rejected:[{row_index:2,reason:'amt must be a finite positive number.'}]});
api.publishModelRun('qsvc',{model:'Saved Phase 2.5 QSVC',source:'saved_qsvc_artifact',threshold:.98,score_type:'SVC decision margin',
 metrics:{accuracy:1,precision:1,recall:1,f1:1,average_precision:1,roc_auc:1,rows:2},
 predictions:[{row_index:0,prediction:'LEGIT',score:-.4,label:0},{row_index:1,prediction:'LEGIT',score:.2,label:1}],rejected:[{row:2,reason:'Timestamp, card identifier or nonnegative amount is invalid.'}],sample_row_index:0,
 circuit_preview:{configuration:{id:'zz_full_r1',features:[.11,.22,.33,.44]},gates:[{gate:'H',qubits:[0]},{gate:'CX',qubits:[0,1]}],execution:{available:true,probabilities:Array.from({length:16},(_,i)=>({state:i.toString(2).padStart(4,'0'),probability:i===0?.5:1/30}))}}});
assert.equal(window.OBSCURA_MODEL_RESULTS.datasetKey,active.datasetKey,'results retain the uploaded dataset reference');
assert.deepEqual(Object.keys(window.OBSCURA_MODEL_RESULTS.models).sort(),['qsvc','rf_v2']);
assert.equal(elements.datasetViewTransactions.hidden,false);
api.renderTransactionModelResults();
const html=elements.transactionModelResults.innerHTML;
assert.match(html,/Compare RF V2 and saved QSVC/);
assert.match(html,/RF V2 prediction/);assert.match(html,/QSVC prediction/);
assert.match(html,/North Travel/);assert.match(html,/180\.00/);
assert.match(html,/Evaluation metrics/);assert.match(html,/Decision margin|SVC decision margin/);
assert.match(html,/Circuit used by the saved fraud model/);assert.match(html,/Actual encoded angles/);
assert.match(html,/0\.110/);assert.match(html,/CPU statevector output/);assert.match(html,/not fraud probabilities/);
assert.match(html,/Analysis summary/);assert.match(html,/Fraud predictions/);assert.match(html,/2 of 2 matching scored transactions shown/);
assert.match(html,/rejected 1 row/);assert.match(html,/amt must be a finite positive number/);
assert.doesNotMatch(html,/4111111111111111|5555555555554444|private-tx-1|private-tx-2/,'identifiers remain masked from the results view');
elements.txModelSelect.value='rf_v2';elements.txModelSelect.onchange();
assert.match(elements.transactionModelResults.innerHTML,/Fraud probability/);
elements.txModelFilter.value='FRAUD';elements.txModelFilter.onchange({target:elements.txModelFilter});
assert.match(elements.transactionModelResults.innerHTML,/North Travel/);
assert.doesNotMatch(elements.transactionModelResults.innerHTML,/Morrow Market/);
window.OBSCURA_EXPERIMENTAL_QSVC_RUN={datasetKey:active.datasetKey,datasetName:active.name,threshold:-0.15,thresholdSource:'training-prefix validation only',metrics:{precision:.5,recall:1,f1:.667,confusion:{tp:1,tn:0,fp:1,fn:0}},predictions:[{row_index:98,predicted:1,actual:1,score:-.1,correct:true},{row_index:99,predicted:1,actual:0,score:-.12,correct:false}]};
api.renderExperimentalQsvcResults();
const experimental=elements.transactionExperimentalQsvcResults.innerHTML;
assert.match(experimental,/Experimental QSVC holdout predictions/);
assert.match(experimental,/Decision margin/);assert.match(experimental,/False positives/);assert.match(experimental,/Missed fraud/);
assert.match(experimental,/training-prefix validation only/);assert.match(experimental,/Row 99|99/);
assert.doesNotMatch(experimental,/4111111111111111|private-tx-1/,'experimental results do not reveal raw transaction identifiers');
assert.deepEqual(Object.keys(window.OBSCURA_MODEL_RESULTS.models).sort(),['qsvc','rf_v2'],'experimental results remain separate from saved model runs');
window.OBSCURA_ACTIVE_DATASET={...active,datasetKey:'another-dataset'};api.renderExperimentalQsvcResults();assert.equal(elements.transactionExperimentalQsvcResults.innerHTML,'','experimental output is scoped to its source dataset');
console.log('Model results handoff passed: shared upload state, model comparison, metrics, row filters and identifier privacy.');
