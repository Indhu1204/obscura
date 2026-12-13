"""Deterministic NumPy supervised and reconstruction/classification encoders."""
from __future__ import annotations
import time
import numpy as np

def _sig(x): return 1/(1+np.exp(-np.clip(x,-40,40)))

class FraudEncoder:
    """Input -> ReLU(hidden) -> tanh(latent) -> fraud head; optional decoder."""
    def __init__(self,input_dim=4,hidden_dim=16,latent_dim=4,*,hybrid=False,seed=20261212,
                 learning_rate=.005,l2=1e-4,reconstruction_weight=.5):
        if min(input_dim,hidden_dim,latent_dim)<1 or learning_rate<=0 or l2<0 or reconstruction_weight<0:
            raise ValueError('Invalid encoder dimensions/optimizer/loss weight')
        self.input_dim=input_dim; self.hidden_dim=hidden_dim; self.latent_dim=latent_dim
        self.hybrid=hybrid; self.learning_rate=learning_rate; self.l2=l2; self.reconstruction_weight=reconstruction_weight
        rng=np.random.default_rng(seed)
        def w(a,b):
            s=np.sqrt(6/(a+b)); return rng.uniform(-s,s,(a,b))
        self.p={'W1':w(input_dim,hidden_dim),'b1':np.zeros(hidden_dim),
            'W2':w(hidden_dim,latent_dim),'b2':np.zeros(latent_dim),
            'Wc':w(latent_dim,1),'bc':np.zeros(1)}
        if hybrid: self.p.update({'Wd':w(latent_dim,hidden_dim),'bd':np.zeros(hidden_dim),'Wo':w(hidden_dim,input_dim),'bo':np.zeros(input_dim)})
        self.m={k:np.zeros_like(v) for k,v in self.p.items()}; self.v={k:np.zeros_like(v) for k,v in self.p.items()}; self.step=0

    def _forward(self,x):
        hpre=x@self.p['W1']+self.p['b1']; h=np.maximum(hpre,0)
        zpre=h@self.p['W2']+self.p['b2']; z=np.tanh(zpre)
        logits=(z@self.p['Wc']+self.p['bc']).ravel()
        if not self.hybrid: return (hpre,h,zpre,z,logits,None,None,None)
        dpre=z@self.p['Wd']+self.p['bd']; dh=np.maximum(dpre,0)
        opre=dh@self.p['Wo']+self.p['bo']; rec=_sig(opre)
        return (hpre,h,zpre,z,logits,dpre,dh,rec,opre)

    def encode(self,x):
        x=np.asarray(x,dtype=np.float64)
        if x.ndim!=2 or x.shape[1]!=self.input_dim or not np.isfinite(x).all(): raise ValueError('Invalid encoder input shape/values')
        h=np.maximum(x@self.p['W1']+self.p['b1'],0)
        return np.tanh(h@self.p['W2']+self.p['b2'])

    def _loss(self,x,y,pos_weight):
        f=self._forward(x); z=f[3]; logits=f[4]
        weights=np.where(y>0.5,pos_weight,1.)
        bce=np.sum(weights*(np.logaddexp(0,logits)-y*logits))/max(weights.sum(),1)
        reg=self.l2*sum(float(np.square(v).sum()) for k,v in self.p.items() if k.startswith('W'))/2
        loss=bce+reg
        if self.hybrid: loss+=self.reconstruction_weight*np.mean(np.square(f[7]-x))
        return float(loss)

    def _grads(self,x,y,pos_weight):
        n,d=x.shape; p=self.p; f=self._forward(x)
        hpre,h,zpre,z,logits=f[:5]
        weights=np.where(y>0.5,pos_weight,1.); weights/=max(weights.sum(),1.)
        dl=( _sig(logits)-y)*weights
        g={}
        g['Wc']=z.T@dl[:,None]+self.l2*p['Wc']; g['bc']=np.array([dl.sum()])
        dz=dl[:,None]@p['Wc'].T
        if self.hybrid:
            dpre,dh,rec,opre=f[5],f[6],f[7],f[8]
            dopre=(2*self.reconstruction_weight/(n*d))*(rec-x)*rec*(1-rec)
            g['Wo']=dh.T@dopre+self.l2*p['Wo']; g['bo']=dopre.sum(axis=0)
            ddh=dopre@p['Wo'].T; ddpre=ddh*(dpre>0)
            g['Wd']=z.T@ddpre+self.l2*p['Wd']; g['bd']=ddpre.sum(axis=0)
            dz+=ddpre@p['Wd'].T
        dzpre=dz*(1-z*z)
        g['W2']=h.T@dzpre+self.l2*p['W2']; g['b2']=dzpre.sum(axis=0)
        dh=dzpre@p['W2'].T; dhpre=dh*(hpre>0)
        g['W1']=x.T@dhpre+self.l2*p['W1']; g['b1']=dhpre.sum(axis=0)
        return g

    def _update(self,g):
        self.step+=1; b1=.9;b2=.999;eps=1e-8
        for k,v in g.items():
            self.m[k]=b1*self.m[k]+(1-b1)*v; self.v[k]=b2*self.v[k]+(1-b2)*v*v
            mh=self.m[k]/(1-b1**self.step); vh=self.v[k]/(1-b2**self.step)
            self.p[k]-=self.learning_rate*mh/(np.sqrt(vh)+eps)

    def fit(self,x,y,x_holdout,y_holdout,*,epochs=80,batch_size=64,patience=8,seed=20261212,pos_weight=None):
        x=np.asarray(x,dtype=float); y=np.asarray(y,dtype=float).reshape(-1)
        xv=np.asarray(x_holdout,dtype=float); yv=np.asarray(y_holdout,dtype=float).reshape(-1)
        if len(x)!=len(y) or len(xv)!=len(yv) or len(np.unique(y))<2: raise ValueError('Invalid encoder train/holdout labels')
        if not np.isin(y,[0,1]).all() or not np.isin(yv,[0,1]).all(): raise ValueError('Encoder labels must be binary')
        if pos_weight is None: pos_weight=min((y==0).sum()/max((y==1).sum(),1),100.)
        rng=np.random.default_rng(seed); best=float('inf'); bestp=None; best_epoch=0; stale=0
        hist=[]; start=time.perf_counter()
        for ep in range(1,epochs+1):
            order=rng.permutation(len(x))
            for lo in range(0,len(x),batch_size):
                ix=order[lo:lo+batch_size]; grad=self._grads(x[ix],y[ix],pos_weight)
                if not all(np.isfinite(g).all() for g in grad.values()): raise FloatingPointError('Nonfinite encoder gradient')
                self._update(grad)
            val=self._loss(xv,yv,pos_weight); hist.append({'epoch':ep,'holdout_loss':val})
            if not np.isfinite(val): raise FloatingPointError('Nonfinite encoder holdout objective')
            if val<best-1e-7:
                best=val;best_epoch=ep;stale=0;bestp={k:v.copy() for k,v in self.p.items()}
            else:
                stale+=1
                if stale>=patience: break
        if bestp is None: raise RuntimeError('No valid encoder checkpoint')
        self.p=bestp
        return {'best_epoch':best_epoch,'epochs_run':len(hist),'best_holdout_loss':best,'training_seconds':time.perf_counter()-start,'history':hist,'positive_weight':float(pos_weight)}

    def save(self,path,**metadata):
        np.savez(path,**self.p,metadata_json=np.asarray(__import__('json').dumps(metadata,sort_keys=True)))
