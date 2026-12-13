"""Write an ARFF file into data_cache/ in the format of the OpenML parquet fallback.

    python experiments/arff_cache.py heart-c.arff 49      # likewise hepatitis.arff 55, diabetes.arff 37

For machines without OpenML access: costtree.data.load_raw falls back to
data_cache/openml_<id>.pq + openml_<id>.json, so a local copy of the ARFF the
OpenML dataset was created from (Weka's heart-c / hepatitis / diabetes) is
enough.  Nominal attributes become pandas categoricals, '?' becomes NaN, the
last attribute is the target (as in OpenML's default_target_attribute).
"""
import json
import sys
import pandas as pd
from sklearn.externals import _arff

import os
src, data_id = sys.argv[1], int(sys.argv[2])
out_dir = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data_cache")
os.makedirs(out_dir, exist_ok=True)
with open(src) as f:
    d = _arff.load(f)
cols = [a[0] for a in d["attributes"]]
df = pd.DataFrame(d["data"], columns=cols)
for name, typ in d["attributes"]:
    if isinstance(typ, list):
        df[name] = pd.Categorical(df[name], categories=typ)
    else:
        df[name] = pd.to_numeric(df[name])
df.to_parquet(f"{out_dir}/openml_{data_id}.pq")
meta = {"id": data_id, "name": d["relation"], "default_target_attribute": cols[-1],
        "source": f"Weka ARFF ({src.rsplit('/',1)[-1]}), the file OpenML {data_id} was ingested from; "
                  "api.openml.org unreachable from the run environment"}
json.dump(meta, open(f"{out_dir}/openml_{data_id}.json", "w"))
print(data_id, df.shape, df.isna().sum().sum(), "missing;", df[cols[-1]].value_counts().to_dict())
