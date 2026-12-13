import json
from pathlib import Path
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path('obscura_quantum/phase5');sb=json.loads((H/'results/stage_b_comparison.json').read_text());sc=json.loads((H/'results/stage_c_comparison.json').read_text());out=H/'plots'
# paired RBF/QSVC bars by representation
fig,ax=plt.subplots(figsize=(12,5),constrained_layout=True);runs=sb['runs'];reps=list(dict.fromkeys(x['representation'] for x in runs));xs=range(len(reps));w=.38
for j,model in enumerate(['rbf','qsvc']):
 vals=[]
 for rep in reps:
  z=next(x for x in runs if x['representation']==rep and x['experiment_id'].endswith(model.upper()));vals.append(z['validation_metrics']['average_precision'])
 ax.bar([i+(j-.5)*w for i in xs],vals,width=w,label=model.upper())
ax.set_xticks(list(xs),[r.replace('_','\n') for r in reps],rotation=20,ha='right');ax.set_ylabel('Phase 5 validation AP');ax.set_title('Representation sweep — matched validation split');ax.legend();fig.savefig(out/'representation_comparison.png',dpi=170);plt.close(fig)
# map bars
fig,ax=plt.subplots(figsize=(10,5),constrained_layout=True);unique=[x for x in sc['runs'] if x.get('status')=='completed'];labs=[x['representation'].replace('selected2_plus_supervised_latent2','selected2+latent2').replace('original_4','original4')+'\n'+x['feature_map'] for x in unique];aps=[x['validation_metrics']['average_precision'] for x in unique];ax.bar(range(len(unique)),aps);ax.set_xticks(range(len(unique)),labs,rotation=35,ha='right');ax.set_ylabel('Phase 5 validation AP');ax.set_title('Controlled quantum map sweep');fig.savefig(out/'quantum_map_comparison.png',dpi=170);plt.close(fig)
# stability line candidates
st=json.loads((H/'results/chronological_validation_stability.json').read_text());chosen={x['candidate_id'] for x in json.loads((H/'final_model_lock.json').read_text())['finalists']};fig,ax=plt.subplots(figsize=(9,5),constrained_layout=True)
for x in st['candidates']:
 if x['candidate_id'] in chosen:ax.plot(range(1,5),x['block_ap'],marker='o',label=x['candidate_id'].replace('P5_',''))
ax.set_xlabel('Chronological validation block (2,500 rows)');ax.set_ylabel('Average precision');ax.set_title('Frozen finalist block stability');ax.legend(fontsize=7);fig.savefig(out/'validation_block_stability.png',dpi=170);plt.close(fig)
