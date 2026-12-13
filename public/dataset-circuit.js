(()=>{'use strict';
const sensitive=/(^|_)(id|cc_num|card|card_number|cardnumber|trans_num|transaction_id|unix_time|dob|ssn|email|phone|name|address|zip|zipcode|street|city|state|country|lat|long|longitude|latitude|is_fraud|fraud|label|target|class)(_|$)/i;
const missing=v=>v==null||String(v).trim()==='';
function catalog(headers,rows,labelIndex=-1){
 const n=Math.max(1,Math.floor(rows.length*.8)),fields=[],dimensions=[],excluded=[],dimensionLimit=64;
 headers.forEach((name,index)=>{
  const reason=index===labelIndex||/(is_fraud|fraud|label|target|^class$)/i.test(name)?'Target label excluded to prevent leakage.':sensitive.test(name)?'Sensitive identifier or location field excluded by default.':null;
  if(reason){excluded.push({name,reason});return}
  const vals=rows.slice(0,n).map(r=>r[index]).filter(v=>!missing(v)),numeric=vals.filter(v=>Number.isFinite(Number(v))).length,uniqueShare=vals.length?new Set(vals.map(v=>String(v))).size/vals.length:0;
  if(!vals.length){excluded.push({name,reason:'No observed training-prefix values.'});return}
  if(numeric/vals.length>=.95){if(dimensions.length>=dimensionLimit){excluded.push({name:name,reason:'Encoded dimension limit of 64 reached; excluded to keep shared dataset sessions bounded.'});return}fields.push({name:name,index:index,type:'numeric'});dimensions.push({id:name,label:name,source:name,index:index,type:'numeric'});return}
  if(uniqueShare>=.98&&new Set(vals.map(v=>String(v))).size>1){excluded.push({name,reason:'Nearly every observed value is unique; this looks like a row-level identifier and is excluded from circuit features.'});return}
  const levels=[...new Set(vals.map(v=>String(v)))].sort();
  if(levels.length>20){excluded.push({name:name,reason:'Categorical cardinality exceeds the 20-level limit; excluded to prevent uncontrolled one-hot expansion.'});return}
  if(dimensions.length+levels.length+2>dimensionLimit){excluded.push({name:name,reason:'This field would exceed the 64 encoded-dimension limit; excluded as a whole.'});return}
  fields.push({name:name,index:index,type:'categorical',levels:levels});
  levels.forEach((v,position)=>dimensions.push({id:name+'::category::'+position,label:name+' = '+v,source:name,index:index,type:'categorical',bucket:'category',value:v,levels:levels}));
  dimensions.push({id:name+'::missing',label:name+' = [missing]',source:name,index:index,type:'categorical',bucket:'missing',levels:levels});
  dimensions.push({id:name+'::unknown',label:name+' = [unknown]',source:name,index:index,type:'categorical',bucket:'unknown',levels:levels});
 });
 return{fields:fields,dimensions:dimensions,excluded:excluded,training_rows:n,cardinality_limit:20,dimension_limit:dimensionLimit};
}
function fit(headers,rows,selected,labelIndex=-1){
 const c=catalog(headers,rows,labelIndex),training=rows.slice(0,c.training_rows),features=[];
 for(const id of selected){const d=c.dimensions.find(x=>x.id===id);if(!d)throw Error('Unsupported encoded feature: '+id);
  if(d.type==='numeric'){const vals=training.map(r=>r[d.index]).filter(v=>!missing(v)).map(Number).filter(Number.isFinite).sort((a,b)=>a-b);if(!vals.length)throw Error('No numeric training values for '+d.source);const m=Math.floor(vals.length/2),median=vals.length%2?vals[m]:(vals[m-1]+vals[m])/2;features.push(Object.assign({},d,{median:median,min:vals[0],max:vals[vals.length-1]}))}
  else features.push(Object.assign({},d));
 }
 return{features:features,range:[0,Math.PI],training_rows:c.training_rows,method:'Numeric missing values use the training-prefix median; numeric min-max scaling uses training-prefix min/max, clips future values, then maps to [0, π]. Categorical vocabularies are fit on the same prefix (first 80% by source order), sorted, and expanded to one indicator per category plus separate missing and unknown indicators. Active one-hot indicators map to π and inactive indicators to 0. Categorical cardinality is limited to 20 observed levels per source field.'};
}
function encode(fitted,row){return fitted.features.map(f=>{
 if(f.type==='numeric'){let v=Number(row[f.index]),warning='';if(missing(row[f.index])||!Number.isFinite(v)){v=f.median;warning='missing value imputed with training-prefix median'}const clipped=Math.max(f.min,Math.min(f.max,v));if(clipped!==v)warning='value clipped to training-prefix range';const angle=f.max===f.min?0:(clipped-f.min)/(f.max-f.min)*Math.PI;return{name:f.id,label:f.label,source:f.source,value:row[f.index],angle:angle,warnings:warning?[warning]:[]}}
 const value=row[f.index],isMissing=missing(value),known=f.bucket==='category'&&!isMissing&&String(value)===f.value,unknown=f.bucket==='unknown'&&!isMissing&&!f.levels.includes(String(value)),active=f.bucket==='missing'?isMissing:f.bucket==='unknown'?unknown:known;
 const warning=isMissing&&f.bucket!=='missing'?'missing category represented by an inactive indicator; select the missing bucket to encode it':!isMissing&&!f.levels.includes(String(value))&&f.bucket!=='unknown'?'unseen category represented by an inactive indicator; select the unknown bucket to encode it':unknown&&active?'unseen category mapped to explicit unknown indicator':'';
 return{name:f.id,label:f.label,source:f.source,value:value,angle:active?Math.PI:0,warnings:warning?[warning]:[]}
 })}
window.ObscuraDatasetCircuit={catalog:catalog,fit:fit,encode:encode};
})();
