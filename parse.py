import json
import pandas as pd
import yaml


def parse_t(x):
    xyz_raw, pyr_raw = x.split(") (")
    xyz = [float(e) for e in xyz_raw.replace("(", "").split(",")]
    pyr = [float(e) for e in pyr_raw.replace(")", "").split(",")]
    return dict(xyz=xyz, pyr=pyr)


df = pd.read_csv("test.csv", delimiter="\t")
tests = []
for idx, row in df.iterrows():
    test_name = row.test_name
    start = row.start
    end = row.end
    end_cond = row.end_condition
    xyz_raw, pyr = start.split(") (")
    tests.append(
        dict(
            id=str(idx).zfill(3),
            description=test_name,
            start=parse_t(start),
            end=parse_t(end),
            goal_condition=end_cond,
        )
    )
print(json.dumps(dict(map="Town03", cases=tests)))
