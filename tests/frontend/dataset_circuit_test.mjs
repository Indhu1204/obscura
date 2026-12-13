import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import vm from 'node:vm';
const source=readFileSync('public/dataset-circuit.js','utf8'),window={};
vm.runInNewContext(source,{window});
const api=window.ObscuraDatasetCircuit;
const headers=['amount','category','cc_num','is_fraud','merchant'],rows=[
 ['10','food','1111','0','A'],['20','travel','2222','1','B'],['30','food','3333','0','A'],
 ['40','travel','4444','1','B'],['50','food','5555','0','A'],['60','travel','6666','1','B'],
 ['70','food','7777','0','A'],['80','travel','8888','1','B'],['90','food','9999','0','A'],['100','travel','0000','1','B']
];
const c=api.catalog(headers,rows,3);
assert.deepEqual(Array.from(c.fields,x=>x.name),['amount','category','merchant']);
assert.ok(c.excluded.some(x=>x.name==='cc_num'));assert.ok(c.excluded.some(x=>x.name==='is_fraud'));
const highRows=Array.from({length:40},(_,i)=>['category-'+i]);
const high=api.catalog(['description'],highRows);
assert.equal(high.dimensions.length,0);assert.ok(high.excluded[0].reason.includes('20-level limit'));
const catIds=Array.from(c.dimensions.filter(x=>x.source==='category'),x=>x.id);
assert.deepEqual(catIds,['category::category::0','category::category::1','category::missing','category::unknown']);
const fit=api.fit(headers,rows,['amount','category::category::0','category::category::1','category::missing','category::unknown'],3),first=api.encode(fit,rows[0]),last=api.encode(fit,rows.at(-1));
assert.equal(fit.features[0].median,45,'missing-value median comes from observed training-prefix rows');
assert.equal(first.length,5);assert.equal(first[0].angle,0);assert.ok(last[0].angle>first[0].angle);
assert.notEqual(first[0].angle,last[0].angle);
assert.ok(fit.method.includes('first 80%'));
assert.equal(first[1].angle,Math.PI);assert.equal(first[2].angle,0);
const unknown=api.encode(fit,['25','new-category','x','0','A']);
assert.equal(unknown[4].angle,Math.PI);assert.ok(unknown[4].warnings[0].includes('unknown indicator'));
assert.throws(()=>api.fit(headers,rows,['cc_num'],3),/Unsupported encoded feature/);
const missing=api.encode(fit,['','', 'x','0','A']);
assert.ok(missing[0].warnings[0].includes('imputed'));
assert.ok(Math.abs(missing[0].angle-Math.PI/2)<1e-12);
assert.equal(missing[3].angle,Math.PI);
const later=rows.slice();later[9][0]='100000';
const fitLater=api.fit(headers,later,['amount'],3);
assert.equal(fit.features[0].max,fitLater.features[0].max,'training-prefix statistics ignore later evaluation rows');
console.log('Dataset feature preprocessing passed.');
