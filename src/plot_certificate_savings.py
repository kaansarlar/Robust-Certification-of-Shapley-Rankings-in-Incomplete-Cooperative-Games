"""Render paired acquisition savings from the committed benchmark CSV."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
df=pd.read_csv(root/'benchmarks'/'certificate_paired_differences.csv')
df=df[df.policy.eq('certificate')].copy()
families=['scalar','two_objective','quantized','planted']
labels=['Scalar','Two objective','Quantized','Planted']
rows=[]
for family,label in zip(families,labels):
    for layout in ['veto','nonveto']:
        z=df[df.family.eq(family)&df.layout.eq(layout)]
        assert len(z)==1
        z=z.iloc[0]
        rows.append((label+' / '+layout,-z.difference,-z.ci_high,-z.ci_low))
a=np.array([row[1:] for row in rows]); y=np.arange(len(rows))
plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'ps.fonttype':42})
fig,ax=plt.subplots(figsize=(7.3,3.8))
ax.errorbar(a[:,0],y,xerr=[a[:,0]-a[:,1],a[:,2]-a[:,0]],fmt='o',capsize=3,color='#204f74')
ax.set_yticks(y,[row[0] for row in rows]);ax.invert_yaxis();ax.set_xlim(0,17)
ax.set_xlabel('Mean additional revelations saved vs. random')
ax.grid(axis='x',alpha=.22);ax.spines[['top','right']].set_visible(False)
fig.tight_layout()
out=root/'src'/'results';out.mkdir(parents=True,exist_ok=True)
fig.savefig(out/'Fig1.pdf')
fig.savefig(out/'Fig1.png',dpi=300)
plt.close(fig)
print('Certificate savings figure generated.')
