"""Table 9: ADCD discrimination adjusted for box geometry.

Usage: python analysis/geometry_adjusted.py RESULTS_DIR [OUTPUT_DIR]

RESULTS_DIR is the notebook output folder (adcd_records_v2.json, adcd_*_v2.npy, per_tooth/).
Writes geometry_adjusted.csv with one row per backbone, technique and condition (mean over seeds):
  auroc      AUROC of the model at full coverage
  auroc_strat  AUROC within five quantile strata of the geometry score, weighted by stratum size
  increment  five-fold cross-validated AUROC (folds grouped by radiograph, averaged over folds) of a
             logistic regression on the geometry features plus the model's logit, minus the same
             regression on the geometry features alone
Only aggregate metrics are written.
"""
import csv, json, os, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEEDS = (42, 43, 44)
N_STRATA, N_FOLDS = 5, 5
CONDITIONS = ("Impacted", "Caries", "Periapical Lesion")      # columns 0, 1, 2 of the label array
RUNS = [("source_only", "B_{b}_source_only_n0_s{s}"), ("head_refit_256", "B_{b}_R1_head_n256_s{s}"),
        ("adapter", "C_{b}_adapter_s{s}"), ("full_trunk_rehearsal", "C_{b}_full_rehearsal_s{s}")]


def box_features(r):
    x, y, w, h = r["xywh"]; W, H = r["W"], r["H"]
    return [w / W, h / H, w / max(h, 1e-6), (w * h) / (W * H), (x + w / 2) / W, (y + h / 2) / H]


def train_test(groups, internal, seed):
    """Train and test parts of the 70/15/15 split by radiograph used in the notebook."""
    g = groups[internal]; ids = np.unique(g); np.random.RandomState(seed).shuffle(ids)
    k = int(len(ids) * 0.15)
    te, held = np.isin(g, ids[:k]), np.isin(g, ids[:2 * k])
    return internal[~held], internal[te]


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))


def cv_auroc(Z, y, g):
    return float(np.mean([roc_auc_score(y[b], model().fit(Z[a], y[a]).predict_proba(Z[b])[:, 1])
                          for a, b in GroupKFold(N_FOLDS).split(Z, y, g)]))


def stratified_auroc(y, p, score):
    rank = np.argsort(np.argsort(score, kind="stable"), kind="stable")
    stratum = (rank * N_STRATA) // len(rank); aucs, weights = [], []          # equal-sized strata
    for k in range(N_STRATA):
        m = stratum == k
        if len(np.unique(y[m])) == 2: aucs.append(roc_auc_score(y[m], p[m])); weights.append(m.sum())
    return float(np.average(aucs, weights=weights))


def main(res, out):
    load = lambda f: np.load(os.path.join(res, f))
    X = np.array([box_features(r) for r in json.load(open(os.path.join(res, "adcd_records_v2.json")))], np.float32)
    Y, groups = load("adcd_labels_v2.npy"), load("adcd_groups_v2.npy")
    internal = np.where(~load("adcd_external_v2.npy") & ~load("adcd_excluded_v2.npy"))[0]
    base = {}
    for s in SEEDS:
        tr, te = train_test(groups, internal, s)
        for j in range(3):
            y = Y[te, j]; score = model().fit(X[tr], Y[tr, j]).predict_proba(X[te])[:, 1]
            base[s, j] = (te, y, score, cv_auroc(X[te], y, groups[te]))
    rows = [{"backbone": "none", "technique": "geometry_only", "condition": c,
             "auroc": np.mean([roc_auc_score(base[s, j][1], base[s, j][2]) for s in SEEDS]),
             "auroc_strat": "", "increment": "", "cv_auroc": np.mean([base[s, j][3] for s in SEEDS])}
            for j, c in enumerate(CONDITIONS)]
    for b in ("dental_vitl", "dinov3"):
        for name, tag in RUNS:
            for j, c in enumerate(CONDITIONS):
                v = []
                for s in SEEDS:
                    te, y, score, geo = base[s, j]
                    d = np.load(os.path.join(res, "per_tooth", tag.format(b=b, s=s) + ".npz"))
                    assert np.array_equal(d["labels"][:, j], y) and np.array_equal(d["groups"], groups[te])
                    p = d["probs"][:, j].astype(float); q = np.clip(p, 1e-6, 1 - 1e-6)     # clipped for the logit only
                    cv = cv_auroc(np.column_stack([X[te], np.log(q / (1 - q))]), y, groups[te])
                    v.append((roc_auc_score(y, p), stratified_auroc(y, p, score), cv - geo, cv))
                m = np.mean(v, 0)
                rows.append({"backbone": b, "technique": name, "condition": c, "auroc": m[0], "auroc_strat": m[1],
                             "increment": m[2], "cv_auroc": m[3]})
    os.makedirs(out, exist_ok=True); path = os.path.join(out, "geometry_adjusted.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"{r['backbone']:12s} {r['technique']:21s} {r['condition']:18s} "
              + " ".join(f"{k} {r[k]:.3f}" for k in ("auroc", "auroc_strat", "increment", "cv_auroc") if r[k] != ""))
    print("saved", path)


if __name__ == "__main__":
    if len(sys.argv) < 2: sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else sys.argv[1])
