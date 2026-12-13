from pathlib import Path
import json,sys
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
f=Path('obscura_quantum/phase4/finalization');r=json.loads((f/'results/combined/CANDIDATE_SUPERVISED_D8_REUPLOAD2/result.json').read_text());fig,ax=plt.subplots(figsize=(7,5),constrained_layout=True);labels=['Combined QSVC','Matched RBF'];vals=[r['qsvc']['validation_metrics']['average_precision'],r['matched_rbf']['metrics']['average_precision']];ax.bar(labels,vals,color=['#70ad47','#ed7d31']);ax.axhline(.32275,color='black',ls='--',label='Historical original RBF test AP (not directly comparable)');ax.set_ylabel('Validation AP');ax.set_title('Phase 4.1 combined candidate — validation only');ax.legend();fig.savefig(f/'plots/validation_comparison.png',dpi=180);plt.close(fig)
