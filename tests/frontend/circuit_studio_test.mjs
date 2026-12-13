import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

const html=readFileSync('public/index.html','utf8');
const script=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(x=>x[1])
  .find(x=>x.includes("api=origin+'/api/circuit-studio'"));
assert.ok(script,'Quantum Lab circuit preview script is present');
for(const token of ['id="circuitMode"','id="customQubits"','id="customDepth"','id="customRotationGate"',
  'id="customEntanglement"','id="customEntangler"','id="customReset"','Build and simulate your own circuit','Verified research circuits'])
  assert.ok(html.includes(token),`markup includes ${token}`);

const elements=new Map();
const ids=['goResearchCircuit','goCustomCircuit','circuitMode','presetControls','customControls','circuitFeatureMap','circuitMapInfo','circuitStatus',
  'circuitDiagram','circuitExecutionResult','circuitGateHelp','circuitConfiguration','customQubits','customDepth','customRotationGate',
  'customEntanglement','customEntangler','customReset',...Array.from({length:4},(_,i)=>`circuitX${i}`),
  ...Array.from({length:4},(_,i)=>`circuitX${i}Value`),
  ...Array.from({length:8},(_,i)=>`customAngle${i}`),...Array.from({length:8},(_,i)=>`customAngleValue${i}`),
  ...Array.from({length:8},(_,i)=>`customAngleWrap${i}`),...Array.from({length:8},(_,i)=>`customRotationQ${i}`)];
for(const id of ids){
  const element={id,value:'',innerHTML:'',textContent:'',hidden:false,disabled:false,checked:false,
    attributes:{},listeners:{},addEventListener(name,fn){this.listeners[name]=fn},dispatchEvent(event){this.listeners[event.type]?.({target:this})},scrollIntoView(){},setAttribute(name,value){this.attributes[name]=value},
    querySelectorAll(){return []}};
  elements.set(id,element);
}
for(let i=0;i<4;i++){elements.get(`circuitX${i}`).value=String([.4,1.1,.7,1.9][i]);}
elements.get('circuitMode').value='preset';elements.get('circuitFeatureMap').value='';
elements.get('customQubits').value='4';elements.get('customDepth').value='2';
elements.get('customRotationGate').value='RY';elements.get('customEntanglement').value='linear';elements.get('customEntangler').value='CZ';
for(let i=0;i<8;i++){elements.get(`customAngle${i}`).value=String([.4,1.1,.7,1.9,.3,1.5,.9,2.2][i]);elements.get(`customRotationQ${i}`).checked=i<4;}
const trigger=(id,name)=>{const fn=elements.get(id).listeners[name];assert.ok(fn,`${id} listens for ${name}`);fn({target:elements.get(id),key:'Enter',preventDefault(){}})};
const calls=[];
const presets=[
  {id:'ry_rz_ring',name:'RY-RZ ring',qubits:4,reps:1,entanglement:'CZ ring',depth:6,gate_counts:{RY:4,RZ:4,CZ:4}},
  {id:'reupload_2',name:'Two-block data re-uploading',qubits:4,reps:2,entanglement:'CX ring after each block',depth:12,gate_counts:{RY:8,RZ:8,CX:8}},
  {id:'zz_full_r1',name:'ZZFeatureMap, full, reps 1',qubits:4,reps:1,entanglement:'full pairwise ZZ',depth:17,gate_counts:{H:4,BARRIER:1,P:10,CX:12}},
  {id:'zz_linear_r1',name:'ZZFeatureMap, linear, reps 1',qubits:4,reps:1,entanglement:'linear chain ZZ',depth:11,gate_counts:{H:4,BARRIER:1,P:7,CX:6}},
  {id:'zz_full_r2',name:'ZZFeatureMap, full, reps 2',qubits:4,reps:2,entanglement:'full pairwise ZZ',depth:34,gate_counts:{H:8,BARRIER:3,P:20,CX:24}},
];
function presetResponse(body){
  const c=presets.find(x=>x.id===body.feature_map);const gates=[];
  for(const [gate,count] of Object.entries(c.gate_counts))for(let i=0;i<count;i++){
    const qs=gate==='BARRIER'?[0,1,2,3]:gate==='CX'||gate==='CZ'?[0,1]:[i%4];
    gates.push({gate,qubits:qs,label:gate==='RY'?String(body.features[qs[0]]):'',layer:`preset ${gate}`,moment:gates.length});
  }
  return {configuration:{...c,features:body.features},gates,execution:{available:true,backend:'ideal_cpu_statevector',method:'Exact statevector',qubits:4,shots:null,probabilities:Array.from({length:16},(_,i)=>({state:i.toString(2).padStart(4,'0'),probability:1/16})),expectation_z:[0,0,0,0],normalization:1,status:'Ideal CPU statevector simulation completed.'}};
}
function customResponse(body){
  const gates=[],levels=Array(body.qubits).fill(0),pairs=body.entanglement==='none'?[]:
    Array.from({length:body.qubits-1},(_,i)=>[i,i+1]);
  if(body.entanglement==='ring'&&body.qubits>2)pairs.push([body.qubits-1,0]);
  for(let layer=0;layer<body.depth;layer++){
    for(const q of body.rotation_qubits){const moment=levels[q]++;gates.push({gate:body.rotation_gate,qubits:[q],angle:body.angles[q],label:`${body.angles[q]} rad`,moment,layer:`Layer ${layer+1} rotation`})}
    for(const [a,b] of pairs){const moment=Math.max(levels[a],levels[b]);levels[a]=levels[b]=moment+1;gates.push({gate:body.entangler_gate,qubits:[a,b],angle:null,label:'',moment,layer:`Layer ${layer+1} entanglement`})}
  }
  const counts={};for(const g of gates)counts[g.gate]=(counts[g.gate]||0)+1;
  return {configuration:{id:'custom',name:'Custom Circuit Playground',custom:true,qubits:body.qubits,
    depth:Math.max(...levels),logical_layers:body.depth,rotation_gate:body.rotation_gate,rotation_qubits:body.rotation_qubits,
    entanglement:body.entanglement,entangler_gate:body.entangler_gate,gate_counts:counts,gate_count:gates.length,
    provenance:'Custom experimental configuration ? not a frozen research result'},gates,
    execution:{available:true,backend:'ideal_cpu_statevector',method:'Exact statevector',qubits:body.qubits,shots:null,probabilities:Array.from({length:2**body.qubits},(_,i)=>({state:i.toString(2).padStart(body.qubits,'0'),probability:1/(2**body.qubits)})),expectation_z:Array(body.qubits).fill(0),normalization:1,status:'Ideal CPU statevector simulation completed.'}};
}
const fetch=async(url,options={})=>{
  const method=options.method||'GET',body=options.body?JSON.parse(options.body):undefined;
  calls.push({url:String(url),method,body});
  if(String(url).endsWith('/configurations'))return {ok:true,status:200,json:async()=>({configurations:presets})};
  const result=body?.mode==='custom'?customResponse(body):presetResponse(body);
  return {ok:true,status:200,json:async()=>result};
};
const context={window:{OBSCURA_CONFIG:{apiBaseUrl:'https://api.example.test/api/quantum'}},
  location:{origin:'https://front.example.test',href:'https://front.example.test/#lab'},Event:class Event{constructor(type){this.type=type}},
  document:{getElementById:id=>elements.get(id)},fetch,URL,setTimeout,clearTimeout,console};
vm.runInNewContext(script,context);
const wait=()=>new Promise(resolve=>setTimeout(resolve,150));
const wireLabels=()=>[...elements.get('circuitDiagram').innerHTML.matchAll(/>q(\d+)<\/text>/g)].map(x=>Number(x[1]));
await wait();
assert.ok(elements.get('circuitDiagram').innerHTML.includes('<svg'));
trigger('goCustomCircuit','click');await new Promise(resolve=>setTimeout(resolve,220));
assert.equal(elements.get('circuitMode').value,'custom','custom navigation selects the independent playground');
trigger('goResearchCircuit','click');await new Promise(resolve=>setTimeout(resolve,220));
assert.equal(elements.get('circuitMode').value,'preset','research navigation selects the verified preset experience');
assert.ok(elements.get('circuitExecutionResult').innerHTML.includes('Exact CPU statevector results'));
assert.ok(elements.get('circuitStatus').textContent.includes('simulation completed'));
assert.deepEqual(wireLabels(),[0,1,2,3],'verified research preset has four real wires');
assert.ok(elements.get('circuitConfiguration').textContent.includes('ry_rz_ring'));
assert.ok(calls.some(x=>x.method==='POST'&&x.url==='https://api.example.test/api/circuit-studio/preview'));
assert.ok(calls.every(x=>!x.url.includes('/api/quantum/')),'API origin path is normalized');

// Each bounded custom size redraws a matching number of actual SVG wires.
elements.get('circuitMode').value='custom';trigger('circuitMode','change');await wait();
for(const n of [2,3,4,6,8]){
  elements.get('customQubits').value=String(n);trigger('customQubits','change');await wait();
  assert.deepEqual(wireLabels(),Array.from({length:n},(_,i)=>i),`${n}-qubit SVG has exactly ${n} wires`);
  const request=calls.filter(x=>x.body?.mode==='custom').at(-1);
  assert.equal(request.body.qubits,n);assert.equal(request.body.angles.length,n);
}
elements.get('customEntanglement').value='none';trigger('customEntanglement','change');await wait();
let noLinks=JSON.parse(elements.get('circuitConfiguration').textContent).configuration;
assert.equal(noLinks.entanglement,'none');assert.equal(noLinks.gate_counts.CZ,undefined);
assert.equal(elements.get('customEntangler').disabled,true,'unused entangler control is disabled when entanglement is off');
// Gate, layer, placement, angle and entanglement controls reach the backend and redraw.
elements.get('customDepth').value='3';trigger('customDepth','change');
elements.get('customRotationGate').value='RZ';trigger('customRotationGate','change');
elements.get('customEntanglement').value='ring';trigger('customEntanglement','change');
elements.get('customEntangler').value='CX';trigger('customEntangler','change');
elements.get('customAngle0').value='2.75';trigger('customAngle0','input');
elements.get('customRotationQ1').checked=false;trigger('customRotationQ1','change');
await wait();
let custom=calls.filter(x=>x.body?.mode==='custom').at(-1).body;
assert.equal(custom.depth,3);assert.equal(custom.rotation_gate,'RZ');assert.equal(custom.entanglement,'ring');assert.equal(custom.entangler_gate,'CX');
assert.equal(custom.angles[0],2.75);assert.ok(!custom.rotation_qubits.includes(1));
assert.equal(elements.get('customEntangler').disabled,false);
assert.ok(elements.get('circuitDiagram').innerHTML.includes('CX'));
assert.ok(elements.get('circuitMapInfo').textContent.includes('not a frozen research result'));
assert.ok(elements.get('circuitConfiguration').textContent.includes('"qubits": 8'));

// Reset restores the custom playground defaults without turning it into a research preset.
trigger('customReset','click');await wait();
custom=calls.filter(x=>x.body?.mode==='custom').at(-1).body;
assert.equal(custom.qubits,4);assert.equal(custom.depth,2);assert.equal(custom.rotation_gate,'RY');
assert.equal(custom.entanglement,'linear');assert.equal(custom.entangler_gate,'CZ');
assert.deepEqual(custom.rotation_qubits,[0,1,2,3]);assert.deepEqual(wireLabels(),[0,1,2,3]);
assert.ok(elements.get('customControls').hidden===false);

// Returning to a saved preset keeps its verified four-qubit configuration.
elements.get('circuitMode').value='preset';trigger('circuitMode','change');await wait();
elements.get('circuitFeatureMap').value='zz_full_r2';trigger('circuitFeatureMap','change');await wait();
assert.deepEqual(wireLabels(),[0,1,2,3]);
assert.ok(calls.some(x=>x.body?.feature_map==='zz_full_r2'&&!x.body?.mode));
console.log('Quantum Lab passed: five preset path, custom 2 to 8 qubit wires, depth, placement, gates, angles, entanglement and reset.');
