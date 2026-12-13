"""Statevector and training-kernel caches keyed by circuit, IDs and exact data."""
from __future__ import annotations
import hashlib,io,json,os,time
from pathlib import Path
import numpy as np
from qiskit import qpy
from obscura_quantum.aer_statevectors import AerFeatureStateEncoder,AerStatevectorKernel
from obscura_quantum.qsvc_model import build_qsvc
from evaluation.kernel_diagnostics import diagnose


def circuit_hash(circuit):
    b=io.BytesIO();qpy.dump(circuit,b);return hashlib.sha256(b.getvalue()).hexdigest()

def fingerprint(config,ids,x):
    h=hashlib.sha256();h.update(json.dumps(config,sort_keys=True,separators=(',',':')).encode())
    h.update(np.ascontiguousarray(ids.astype('U')).view(np.uint8));h.update(np.ascontiguousarray(x).view(np.uint8))
    return h.hexdigest()

class QuantumCache:
    def __init__(self,root): self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
    def encode(self,x,ids,circuit,circuit_config,*,batch_size=512,seed=20261212,label=''):
        x=np.asarray(x,dtype=np.float64);ids=np.asarray(ids).astype(str)
        cfg={**circuit_config,'qpy_sha256':circuit_hash(circuit),'simulator':'AerSimulator_statevector','fidelity':'exact'}
        key=fingerprint(cfg,ids,x);dest=self.root/f'states_{key}.npy';manifest=self.root/f'states_{key}.json'
        if dest.exists() and manifest.exists():
            m=json.loads(manifest.read_text(encoding='utf-8'))
            s=np.load(dest,mmap_mode='r',allow_pickle=False)
            if m.get('key')==key and s.shape==(len(x),2**circuit.num_qubits):return s,0.0,True,key
            raise ValueError('Quantum state cache manifest or dimensions do not match fingerprint')
        part=self.root/f'states_{key}.partial.npy';pm=self.root/f'states_{key}.partial.json';done=0
        if part.exists() and pm.exists():
            prog=json.loads(pm.read_text(encoding='utf-8'))
            if prog.get('key')!=key:raise ValueError('Partial cache fingerprint mismatch')
            done=int(prog['completed']);out=np.lib.format.open_memmap(part,mode='r+')
        else:
            out=np.lib.format.open_memmap(part,mode='w+',dtype=np.complex128,shape=(len(x),2**circuit.num_qubits))
        enc=AerFeatureStateEncoder(circuit,batch_size=batch_size,seed=seed);tick=time.perf_counter()
        for lo in range(done,len(x),max(batch_size,2048)):
            hi=min(lo+max(batch_size,2048),len(x));out[lo:hi]=enc.encode(x[lo:hi]);out.flush()
            pm.write_text(json.dumps({'key':key,'completed':hi,'total':len(x),'label':label}),encoding='utf-8')
        elapsed=time.perf_counter()-tick;out.flush();del out;os.replace(part,dest)
        manifest.write_text(json.dumps({'key':key,'rows':len(x),'shape':[len(x),2**circuit.num_qubits],
            'circuit':cfg,'id_fingerprint':hashlib.sha256('\n'.join(ids).encode()).hexdigest()},indent=2),encoding='utf-8')
        return np.load(dest,mmap_mode='r',allow_pickle=False),elapsed,False,key
    def kernel(self,states,ids,config):
        key=fingerprint({**config,'kind':'exact_fidelity_kernel'},ids,np.asarray(states))
        path=self.root/f'kernel_{key}.npy';meta=self.root/f'kernel_{key}.json'
        if path.exists() and meta.exists():
            m=json.loads(meta.read_text(encoding='utf-8'))
            k=np.load(path,allow_pickle=False)
            if m.get('key')!=key or k.shape!=(len(ids),len(ids)):raise ValueError('Kernel cache metadata mismatch')
            return k,0.0,True,key
        z=np.asarray(states);tick=time.perf_counter();k=np.abs(z.conj()@z.T)**2;elapsed=time.perf_counter()-tick
        temp=path.with_suffix('.tmp')
        with temp.open('wb') as f:np.save(f,k,allow_pickle=False)
        os.replace(temp,path);meta.write_text(json.dumps({'key':key,'rows':len(ids),'config':config},indent=2),encoding='utf-8')
        return k,elapsed,False,key


def run_qsvc_validation(x_train,y_train,ids_train,x_val,ids_val,y_val,circuit,cache,config):
    n=len(x_train);mem=n*n*8
    if mem>config.get('max_kernel_bytes',2**63-1):raise MemoryError(f'Training kernel requires {mem} bytes, budget exceeded')
    ts,t_enc,t_cached,t_key=cache.encode(x_train,ids_train,circuit,config,batch_size=config['aer_batch_size'],seed=config['seed'],label='train')
    vs,v_enc,v_cached,v_key=cache.encode(x_val,ids_val,circuit,config,batch_size=config['aer_batch_size'],seed=config['seed'],label='validation')
    k,k_time,k_cached,k_key=cache.kernel(ts,ids_train,{**config,'circuit_key':config['map_id']})
    kd=diagnose(k)
    if not kd['symmetric'] or not kd['finite']:raise ValueError('Invalid QSVC Gram matrix; no PSD repair applied')
    kernel=AerStatevectorKernel(circuit);kernel.register(x_train,ts)
    q=build_qsvc(kernel);import psutil
    process=psutil.Process();rss=process.memory_info().rss
    tick=time.perf_counter();q.fit(x_train,y_train);fit=time.perf_counter()-tick
    kernel.register(x_val,vs);scores=np.empty(len(x_val));predtime=0.0
    for lo in range(0,len(x_val),config['prediction_batch_rows']):
        hi=min(lo+config['prediction_batch_rows'],len(x_val));t=time.perf_counter();scores[lo:hi]=q.decision_function(x_val[lo:hi]);predtime+=time.perf_counter()-t
    return {'model':q,'validation_scores':scores,'kernel':k,'kernel_diagnostics':kd,
      'timing':{'state_encoding_seconds':t_enc+v_enc,'kernel_seconds':k_time,'fit_seconds':fit,'validation_prediction_seconds':predtime,
        'peak_memory_bytes':int(getattr(process.memory_info(),'peak_wset',process.memory_info().rss)),'rss_before_fit_bytes':rss},
      'cache':{'training_states_key':t_key,'validation_states_key':v_key,'kernel_key':k_key,
        'training_states_hit':t_cached,'validation_states_hit':v_cached,'kernel_hit':k_cached}}
