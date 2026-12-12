"""Aggregate round-2 HF job logs into results/fold_table.csv + print the table.

Run from the repository root. Paths are relative so the script works from a
fresh checkout of this Space (or from the original artifacts directory).
"""
import glob
import json
import os

R = "results"
L = "logs"

def grab(path):
    t = open(path).read()
    if "RESULT_JSON_BEGIN" not in t:
        return None
    return json.loads(t.split("RESULT_JSON_BEGIN")[1].split("RESULT_JSON_END")[0])

files = {
    ("digits", "pt"): f"{L}/job_optdigits_pt_paperera_400.log",
    ("digits", "cart"): f"{L}/job_optdigits_cart_200.log",
    ("digits1797", "pt"): f"{L}/job_digits1797_pt_paperera_300.log",
    ("letter", "pt"): f"{L}/job_letter_pt_paperera_300.log",
    ("letter", "cart"): f"{L}/job_letter_cart_200_run2.log",
    ("digits", "pt_refined"): f"{L}/job_optdigits_pt_refined_300.log",
}
out = {}
for k, f in files.items():
    if os.path.exists(f):
        d = grab(f)
        if d:
            out["/".join(k)] = d
            print(f"{k[0]:10s} {k[1]:12s} {d['fold_logloss_mean']:.4f} +/- {d['fold_logloss_std']:.4f} "
                  f"trials={d['n_trials_complete']} mode={d['probability_mode']} folds={[round(x,4) for x in d['fold_loglosses']]}")
json.dump(out, open(f"{R}/round2_results.json", "w"), indent=2)
print("saved", list(out))
