import json, numpy as np
from scipy.optimize import linear_sum_assignment
def match_theme_labels(beta, vocab, ref_path="theme_reference.json", min_sim=0.5):
    """Give each topic of a new LDA run the name of the most similar reference theme.
    Similarity = cosine of the two topics' word distributions (over the union of their top words).
    One-to-one assignment (Hungarian). Topics below min_sim get 'UNMATCHED k' for manual naming."""
    ref = json.load(open(ref_path)); vidx = {w: i for i, w in enumerate(vocab)}
    words = sorted(set(w for r in ref for w in r["words"]) | {vocab[i] for k in range(beta.shape[1]) for i in np.argsort(-beta[:, k])[:300]})
    R = np.array([[r["words"].get(w, 0.0) for w in words] for r in ref])
    N = np.array([[beta[vidx[w], k] if w in vidx else 0.0 for w in words] for k in range(beta.shape[1])])
    R /= np.linalg.norm(R, axis=1, keepdims=True); N /= np.linalg.norm(N, axis=1, keepdims=True)
    S = N @ R.T                                     # new topics x reference themes
    rows, cols = linear_sum_assignment(-S)
    labels, sims = {}, {}
    for k, j in zip(rows, cols):
        sims[int(k)] = float(S[k, j])
        labels[int(k)] = ref[j]["label"] if S[k, j] >= min_sim else f"UNMATCHED {k}"
    return labels, sims
