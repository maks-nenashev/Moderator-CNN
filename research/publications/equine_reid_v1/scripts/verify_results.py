"""Compare regenerated tables with independently archived references."""
import sys,json
from pathlib import Path
import numpy as np,pandas as pd
ref=Path(sys.argv[1]);out=Path(sys.argv[2])
for n in ["verification.csv","retrieval.csv","score_distributions.csv","fusion_contributions.csv","shortlist_sweep.csv","query_outcomes.csv","mega_verified.csv"]:
    a,b=(pd.read_csv(x/n) for x in [ref,out])
    pd.testing.assert_frame_equal(a,b,check_exact=False,atol=2e-6,rtol=1e-8,check_dtype=False)
    print("PASS",n,len(a))
def same(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:same(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):same(x,y)
    elif isinstance(a,(float,int)):np.testing.assert_allclose(a,b,atol=1e-10,rtol=1e-10)
    else:assert a==b
for n in ['auc_bootstrap.json','mega_bootstrap.json']:
    same(json.loads((ref/n).read_text()),json.loads((out/n).read_text()));print('PASS',n)
