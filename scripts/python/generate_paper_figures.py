"""Generate paper figures from saved case500 benchmark and independent audit CSVs.
Run with: python scripts/python/generate_paper_figures.py
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / 'figures'
FIG.mkdir(exist_ok=True)
AUDIT = ROOT / 'results/physics-audit'
DIAG = ROOT / 'results/benchmark/summary'
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=240, bbox_inches='tight')
    plt.close(fig)

# Cohort and classifier: exact threshold-0.5 counts and saved calibration bins.
cal = pd.read_csv(DIAG / 'gridsfm_feasibility_calibration.csv')
fig, ax = plt.subplots(1, 2, figsize=(7, 2.8))
summary = pd.read_csv(DIAG / 'gridsfm_benchmark_summary.csv').set_index('metric')['value']
cm = np.array([[summary['True negatives'], summary['False positives']],
               [summary['False negatives'], summary['True positives']]], dtype=int)
ax[0].imshow(cm, cmap='Blues')
for i in range(2):
    for j in range(2): ax[0].text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>400 else 'black')
ax[0].set(xticks=[0,1],yticks=[0,1],xticklabels=['Negative','Feasible'],yticklabels=['Negative','Feasible'],xlabel='GridSFM label',ylabel='Reference label',title='(a) Threshold = 0.5')
ax[1].plot([0,1],[0,1], '--', color='gray')
ax[1].scatter(cal.mean_predicted_probability,cal.observed_feasible_fraction,s=20+cal.n/10,color='#0072B2')
ax[1].set(xlim=(0,1.04),ylim=(0,1.04),xlabel='Mean predicted probability',ylabel='Observed feasible fraction',title='(b) Calibration (10 bins)')
save(fig,'classification_calibration.png')

joint = pd.read_csv(AUDIT / 'joint_feasible_case_differences.csv')
failed = pd.read_csv(AUDIT / 'pm_failed_gridsfm_caveats.csv')
fig, ax = plt.subplots(figsize=(3.5,2.6))
ax.hist(joint.objective_pct_error,bins=np.linspace(0,12,49),color='#0072B2')
ax.axvline(joint.objective_pct_error.mean(),color='#D55E00',label=f'Mean = {joint.objective_pct_error.mean():.3f}%')
ax.set(xlabel='Absolute objective error (%)',ylabel='Contingencies',title=f'Jointly classified feasible (n = {len(joint)})')
ax.legend(frameon=False)
save(fig,'objective_errors.png')

fig, ax = plt.subplots(1,2,figsize=(7,2.7))
for axis, quantity, unit in zip(ax,['p','q'],['MW','MVAr']):
    column=f'audit_gridsfm_{quantity}_balance_mae_{unit.lower()}'
    axis.boxplot([joint[column],failed[column]],tick_labels=[f'Joint feasible\n(n = {len(joint)})', f'Reference failure\n(n = {len(failed)})'],showfliers=False)
    axis.set(ylabel=f'Nodal {quantity.upper()} residual MAE ({unit})',title=f'{quantity.upper()} balance; outliers omitted')
save(fig,'independent_balance_audit.png')

counts=failed.pm_diagnosis.value_counts()
labels={'island_excess_mandatory_Pmin':'Excess island minimum P','load_island_without_generator':'Load island without generator','thermal_limits_implicated':'Thermal limits implicated','island_insufficient_Pmax':'Insufficient island maximum P','solver_outcome_unresolved':'Unresolved solver outcome'}
fig, ax=plt.subplots(figsize=(5.8,2.7))
ax.barh([labels[x] for x in counts.index],counts.values,color='#0072B2')
for i,v in enumerate(counts.values): ax.text(v+0.7,i,str(v),va='center')
ax.invert_yaxis(); ax.set(xlabel='Reference failures',xlim=(0,102))
save(fig,'reference_failure_diagnoses.png')

rt=pd.read_csv(DIAG/'gridsfm_benchmark_runtime_metrics.csv').set_index('metric')
fig,ax=plt.subplots(figsize=(3.5,2.6))
x=np.arange(2); width=.35
for offset,stat,color in [(-width/2,'median','#0072B2'),(width/2,'p95','#D55E00')]:
    vals=[rt.loc[k,stat] for k in ['pm_acopf_runtime_seconds','gridsfm_inference_seconds']]
    ax.bar(x+offset,vals,width,label='Median' if stat=='median' else '95th percentile',color=color)
ax.set(xticks=x,xticklabels=['PowerModels\nAC-OPF','GridSFM'],ylabel='Wall-clock time (s)')
ax.legend(frameon=False)
save(fig,'runtime.png')
print(f'Generated five figures in {FIG}')
