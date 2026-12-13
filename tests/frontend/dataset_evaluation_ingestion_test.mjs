import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import vm from 'node:vm';
let source=readFileSync('public/dataset-evaluation-ui.js','utf8');
source=source.trimEnd();assert.ok(source.endsWith('})();'));
source=source.replace(/window\.ObscuraDatasetParser=.*?;window\.ObscuraSavedQSVC=.*?;mount\(\);\s*\}\)\(\);\s*$/,'window.ingestionTest={decode:decode,parseCsv:normalizeCsv,parseJson:normalizeJson,findLabelIndex:labelIndex,buildHistoricalFeatures:buildHistoricalFeatures,metrics:qsvcMetrics};})();');
const store=new Map(),window={OBSCURA_CONFIG:{apiBaseUrl:''}},context={window,location:{origin:'http://localhost',href:'http://localhost/#arena'},
 sessionStorage:{getItem:k=>store.get(k)||null,setItem:(k,v)=>store.set(k,v)},crypto:{randomUUID:()=> 'a'.repeat(32)},
 URL,TextDecoder,fetch:async()=>{throw Error('not called')}};
vm.runInNewContext(source,context);
const api=window.ingestionTest;
for(const header of ['fraud_label','Fraud Label','is_fraud','isFraudLabel','Class','target'])assert.equal(api.findLabelIndex(['amount',header,'merchant']),1,header+' is detected as the ground-truth label');
assert.equal(api.findLabelIndex(['amount','merchant']),-1,'datasets without a target stay in prediction-only mode');
for(const payload of [
 {dataset_name:'format-a',records:[{amt:125.5,merchant:'Example Store',category:'shopping'}]},
 [{amt:125.5,merchant:'Example Store',category:'shopping'}],
 {data:[{amt:125.5,merchant:'Example Store',category:'shopping'}]},
]){
 const d=api.parseJson(JSON.stringify(payload));
 assert.deepEqual(Array.from(d.headers),['amt','merchant','category']);
 assert.equal(d.rows.length,1);assert.equal(d.rows[0][0],'125.5');
}
const csv=api.parseCsv('amt,merchant,category\r\n125.5,"Example, Store",shopping\r\n');
assert.deepEqual(Array.from(csv.headers),['amt','merchant','category']);
assert.equal(csv.rows[0][1],'Example, Store');
const ragged=api.parseCsv('amt,merchant\n10,Shop\n11\n');
assert.equal(ragged.issues.size,1);
assert.throws(()=>api.parseCsv('a,A\n1,2\n'),/Duplicate CSV column/);
assert.throws(()=>api.parseCsv('a,b\n"unterminated,x'),/not closed/);
assert.throws(()=>api.parseCsv('a,b\n'),/no transaction rows/);
assert.throws(()=>api.parseJson('{oops'),/Invalid JSON/);
assert.throws(()=>api.parseJson('{"models":[]}'),/Unsupported transaction JSON/);
assert.throws(()=>api.parseJson('{"records":[]}'),/no records/);
assert.throws(()=>api.parseJson('{"records":[{"cc_num":12345678901234567}]}'),/Quote card identifiers/);
const historical={headers:['time','card','amount','Class'],rows:[
 ['2024-01-02T00:00:00Z','card-A','40','1'],
 ['2024-01-01T00:00:00Z','card-A','10','0'],
 ['2024-01-01T00:00:00Z','card-A','30','1'],
 ['2024-01-03T00:00:00Z','card-A','70','0'],
],issues:new Map()};
const replay=api.buildHistoricalFeatures(historical,{time:0,card:1,amount:2});
assert.equal(replay.rejected.length,0);
assert.deepEqual(Array.from(replay.rows.map(x=>x.index)),[1,2,0,3]);
assert.equal(replay.rows[0].features[3],0);assert.equal(replay.rows[1].features[3],0);
assert.equal(replay.rows[2].features[2],20);assert.equal(replay.rows[2].features[3],0);
assert.ok(replay.rows[3].features[1]>3.4&&replay.rows[3].features[1]<3.6);
const changedLabel={...historical,rows:historical.rows.map(row=>[...row.slice(0,3),row[3]==='1'?'0':'1'])};
assert.deepEqual(Array.from(api.buildHistoricalFeatures(changedLabel,{time:0,card:1,amount:2}).rows.flatMap(x=>x.features)),Array.from(replay.rows.flatMap(x=>x.features)));
const metrics=api.metrics([{label:'0'},{label:'1'},{label:'1'},{label:'0'}],['LEGIT','FRAUD','LEGIT','LEGIT'],[-1,2,1,0],0.5);
assert.equal(metrics.accuracy,0.75);assert.equal(metrics.average_precision,1);assert.equal(metrics.roc_auc,1);assert.deepEqual(JSON.parse(JSON.stringify(metrics.confusion)),{tp:1,tn:2,fp:0,fn:1});
const decoded=api.decode(new TextEncoder().encode('amount,café'));
assert.equal(decoded.encoding,'UTF-8');assert.ok(decoded.value.includes('café'));
console.log('Dataset ingestion tests passed: CSV, JSON formats A/B/C, malformed rows, encodings and validation.');
