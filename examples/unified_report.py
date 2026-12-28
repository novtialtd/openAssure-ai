"""Produce real offline HTML and JSON outputs from a deterministic synthetic insurance-like model."""
from pathlib import Path
import numpy as np
import pandas as pd
from openassureai import (Attribution, DomainConstraints, assess, build_report,
                         optimize_counterfactuals, interaction_graph, unique_pairs)

class Model:
    classes=['low','high']
    def predict_proba(self, x):
        mileage=np.asarray(x['mileage'],dtype=float)
        safety=np.asarray(x['safety'],dtype=float)
        z=(mileage-10000)/4000 + (2-safety)/3
        p=1/(1+np.exp(-z))
        return np.column_stack((1-p,p))

model=Model()
x=pd.DataFrame([{'mileage':18000.,'safety':2.,'claims':3.}])
ref=pd.DataFrame([{'mileage':10000.,'safety':2.,'claims':3.}])
prediction=float(model.predict_proba(x)[0,1])
# Reference-based attribution for this demo: exact marginal effect for mileage only.
base=float(model.predict_proba(ref)[0,1])
att=Attribution('reference_difference','high',{'mileage':prediction-base,'safety':0.,'claims':0.},prediction,baseline=base)
assurance=assess(model,x,att,reference=ref,seed=42)
constraints=DomainConstraints(bounds={'mileage':(2000,25000),'safety':(0,5)},integer={'mileage','safety'},immutable={'claims'})
opt=optimize_counterfactuals(model,x,'high',constraints,n_alternatives=3,max_attempts=600,seed=13)
# The zero-valued interaction graph is intentionally marked as not computed.
r=build_report(report_id='insurance-synthetic-001',model_name='Synthetic insurance-like risk classifier',
               target='high',prediction=prediction,attribution=att,assurance=assurance,
               optimization=opt,narrative='Mileage increases this model output relative to the chosen reference. This is not a causal claim.',
               context={'dataset':'synthetic','model_version':'demo-1','reference':'mileage=10000, safety=2, claims=3'})
out=Path(__file__).resolve().parents[1]/'demo_reports'
out.mkdir(exist_ok=True)
print('HTML:',r.export_html(out/'insurance_report.html'))
print('JSON:',r.export_json(out/'insurance_report.json'))
print('Alternatives:',len(opt.alternatives),'Prediction:',round(prediction,4))
