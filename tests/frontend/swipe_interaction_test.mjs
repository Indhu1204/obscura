import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';

const html = readFileSync('public/index.html', 'utf8');
const script = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)]
  .map(match => match[1])
  .find(source => source.includes('configuredApiBase'));
assert.ok(script, 'Swipe Lab script is present');

async function runInteraction(kind) {
  const elements = new Map();
  const values = {
    swipeAmount:'2200', swipeCurrency:'INR', swipeMerchant:'NOVA MARKET',
    swipeCategory:'groceries', swipeLocation:'Bengaluru',
    swipeDevice:'Recognised mobile device', swipeScenario:'normal',
    swipeModel:kind==='rf'?'rf_v2':'educational_simulation',
    rfTransTime:'2020-06-21T12:14', rfCardId:'2291163933867244', rfGender:'M', rfCategory:'personal_care',
    rfDob:'1968-03-19', rfCityPop:'333497', rfLat:'33.9659', rfLong:'-80.9355',
    rfMerchLat:'33.986391', rfMerchLong:'-81.200714',
  };
  const ids = [...Object.keys(values), 'rfStatus', 'rfModeNote', 'rfAdvanced',
    'velocityNote', 'swipeMessage', 'swipeResults', 'swipeHistory', 'demoCard',
    'submitSwipe', 'swipeTerminal', 'replaySwipe', 'resetSwipe'];
  for (const id of ids) elements.set(id, {
    id, value:values[id] ?? '', listeners:{},
    addEventListener(name, callback){this.listeners[name]=callback;},
    querySelector(){return {disabled:false,textContent:''};},
    checkValidity(){return true;}, reportValidity(){return true;}, focus(){},
    setAttribute(){}, removeAttribute(){}, querySelectorAll(){return [];},
    classList:{add(){},remove(){}},
  });
  const educational = {
    transaction_id:'demo_tx_'+'a'.repeat(32), source:'educational_simulation',
    transaction:{amount:2200,currency:'INR',merchant:'NOVA MARKET',location:'Bengaluru'},
    created_at:new Date().toISOString(), processing_time_ms:1,
    model:{name:'Educational Fraud Simulation'}, risk_score:{value:0,scale_max:10},
    decision:{outcome:'APPROVED',reason:'Educational demo result.',policy:'demo policy'},
    risk_signals:[], rule_set:{amount_reference_by_currency:{INR:5000},amount_ratio_points:{},
      profile_comparisons:{home_location:'Bengaluru',usual_category:'groceries',recognised_device:'Recognised mobile device'}},
    investigation:[{message:'Demo result generated.',timestamp:new Date().toISOString()}],
  };
  const rfResult = {
    transaction_id:'rfv2_tx_'+'b'.repeat(32), source:'rf_v2_model',
    model:{name:'RandomForest V2'}, prediction:'LEGIT',
    risk_score:{value:0.2,scale_max:1}, threshold:0.4462,
    explanation:'SHAP unavailable in test fixture.', limitations:['Synthetic benchmark only.'],
    processing_time_ms:2,
  };
  const calls=[];
  const fetch=async(url, options={})=>{
    const path=String(url);calls.push({url:path,method:options.method||'GET'});
    let body={transactions:[]};
    if(new URL(path).pathname.endsWith('/models'))body={models:[{id:'rf_v2',status:'available',threshold:0.4462,explanations:'SHAP unavailable'}]};
    if(path.endsWith('/simulate'))body=educational;
    if(path.endsWith('/rf-v2'))body=rfResult;
    const statusFailure=kind==='status_error'&&new URL(path).pathname.endsWith('/models');
    return {ok:!statusFailure,status:statusFailure?502:200,headers:{get:()=>statusFailure?'text/html':'application/json'},json:async()=>{if(statusFailure)throw new SyntaxError('not JSON');return body}};
  };
  const context={
    window:{OBSCURA_CONFIG:{apiBaseUrl:'https://api.example.test/api/quantum'}},
    location:{origin:'https://front.example.test',href:'https://front.example.test/#swipe'},
    document:{getElementById:id=>elements.get(id)},
    sessionStorage:{getItem:()=>null,setItem(){}},
    crypto:{randomUUID:()=> 'aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee'},
    fetch,AbortController,URL,setTimeout,clearTimeout,console,
  };
  vm.runInNewContext(script,context);
  await new Promise(resolve=>setImmediate(resolve));
  if(kind==='status_error'){
    assert.match(elements.get('rfStatus').textContent,/HTTP 502; text\/html/);
    assert.ok(elements.get('rfStatus').textContent.includes('Render service logs'));
    assert.ok(!calls.some(call=>call.method==='POST'));
    return;
  }
  if(kind==='card'||kind==='rf')await elements.get('demoCard').listeners.click({});
  if(kind==='button')await elements.get('submitSwipe').listeners.click({});
  if(kind==='drop'){
    let prevented=false;
    elements.get('swipeTerminal').listeners.drop({preventDefault(){prevented=true;},dataTransfer:{getData:()=> 'obscura-synthetic-card'}});
    await new Promise(resolve=>setImmediate(resolve));
    assert.equal(prevented,true,'drop prevents default browser navigation');
  }
  const suffix=kind==='rf'?'/api/transactions/rf-v2':'/api/transactions/simulate';
  const submission=calls.find(call=>call.url.endsWith(suffix));
  assert.ok(submission,`${kind} calls the expected transaction endpoint`);
  assert.equal(submission.method,'POST',`${kind} submits with POST`);
  assert.ok(submission.url.startsWith('https://api.example.test/'), 'configured backend origin is used');
  assert.ok(!submission.url.includes('/api/quantum/'), 'configured path is not prepended to the API route');
  const expectedId=kind==='rf'?'rfv2_tx_':'demo_tx_';
  assert.ok(elements.get('swipeResults').innerHTML.includes(expectedId),`${kind} renders the backend response`);
  assert.ok(!calls.some(call=>call.method==='GET'&&call.url.includes('/simulate')),
    `${kind} does not issue a native GET submission`);
  assert.ok(calls.some(call=>call.method==='GET'&&call.url.endsWith('/api/transactions/models?include_qsvc=false')),
    'RF availability checks skip the separate saved QSVC runtime status check');
}

for(const interaction of ['card','button','drop','rf','status_error'])await runInteraction(interaction);
console.log('Swipe model interactions passed: educational card/button/drop POST and RF V2 card POST render backend responses.');
