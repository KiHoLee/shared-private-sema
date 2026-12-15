"""E12c: independently labeled downstream task on the E12 corpus tuples
(Reviewer 2, second round).

E12 showed that at 20 dB the DR lowers the SER on unmodified corpus
embeddings while its scene and exact-sentence retrieval are worse than
those of LMMSE. Both retrieval metrics are defined by the embedding
geometry itself. This experiment adds a task whose ground truth is set
independently of the encoder: the human topic label of the AG-News article
each transmitted sentence comes from (World, Sports, Business, Sci/Tech),
recovered by code/extract_agnews_labels.py.

Protocol. The tuples, calibration set, affinity quantization, rank-one
coefficients, spectral basis and receivers are exactly those of
exp12_corpus.py (same seeds; noise seed 0 reproduces E12). Three topic
classifiers are fitted once on the clean embeddings of the 7,000-sentence
training partition, which shares no sentence with the evaluation tuples:
  LR        multinomial logistic regression (scikit-learn, C=1)
  centroid  nearest class mean by cosine
  10-NN     majority vote of the ten nearest training embeddings by cosine
Each receiver's recovered embedding, normalized, is classified and scored
against the label of the sentence that user transmitted. The clean
embeddings give the accuracy ceiling.

Run on u24 with NPY_DISABLE_CPU_FEATURES="X86_V3 X86_V4 AVX512_ICL
AVX512_SPR", as for E12b (data/environment.txt), so that build_tuples
reproduces the E12 tuples bit for bit; without it the nearest-neighbor
ranking differs in a few near-ties and the SERs move by up to 0.007.

SNR 10, 20, 30 dB; d_c in {32, 64, 128, 256}; five noise seeds per point.
Outputs: data/e12c_topic.csv (one row per SNR, d_c, seed, receiver),
         data/e12c_notes.txt (means, standard errors, paired DR-LMMSE gaps)
"""
import os
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from semantic_mac import (affinity_matrix, matched_filter, demux_sr,
                          demux_sc, demux_lmmse, demux_dr,
                          learn_structure_spectral, oma_observe,
                          demux_noma_genie, EmbeddingPool)
from exp6_sideinfo import demux_block_lmmse
from exp12_corpus import (build_tuples, rank_one_fit, POOL_PT, U, D,
                          N_CAL, N_EVAL, N_TRAIN_POOL, DC_GRID, NAMES)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
SNRS = [10, 20, 30]
SEEDS = range(5)
THRESH = 0.45


def main():
    rng = np.random.default_rng(17)
    obj = torch.load(POOL_PT, map_location="cpu", weights_only=False)
    X = obj.numpy() if torch.is_tensor(obj) else np.asarray(obj)
    Z = EmbeddingPool(X).X
    lab = np.load(os.path.join(DATA, "agnews_8000_labels.npy"))
    idx_train = np.arange(N_TRAIN_POOL)
    idx_eval = np.arange(N_TRAIN_POOL, len(Z))

    tup_cal, _ = build_tuples(Z, idx_train, N_CAL, rng)
    tup_ev, nbr_ev = build_tuples(Z, idx_eval, N_EVAL, rng)
    x_ev = Z[tup_ev]
    y_ev = lab[tup_ev]                                  # (N_EVAL, U)
    G_ev = np.einsum('nud,nvd->nuv', x_ev, x_ev)
    beta = G_ev[:, ~np.eye(U, dtype=bool)].reshape(N_EVAL, -1).mean(1)
    q = np.clip(np.round(beta / 0.05) * 0.05, 0.05, 0.95)

    # ---- classifiers on clean training embeddings ------------------------
    Ztr, ytr = Z[idx_train], lab[idx_train]
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(Ztr, ytr)
    cent = np.stack([Ztr[ytr == k].mean(0) for k in range(4)])
    cent /= np.linalg.norm(cent, axis=1, keepdims=True)

    def classify(E):
        p_lr = lr.predict(E)
        p_ce = (E @ cent.T).argmax(1)
        s = E @ Ztr.T
        nn = np.argpartition(-s, 10, axis=1)[:, :10]
        votes = ytr[nn]
        p_kn = np.array([np.bincount(v, minlength=4).argmax() for v in votes])
        return p_lr, p_ce, p_kn

    keep = np.zeros(N_EVAL, bool)
    for qb in np.unique(q):
        if (q == qb).sum() >= 20:
            keep |= q == qb
    yk = y_ev[keep].ravel()
    clean = classify(x_ev[keep].reshape(-1, D))
    notes = [f"pool {Z.shape}, tuples kept {keep.sum()} of {N_EVAL}, "
             f"embeddings {yk.size}",
             "label share in kept embeddings " + " ".join(
                 f"{k}:{(yk == k).mean():.3f}" for k in range(4)),
             "same-topic share among the U users of a tuple: "
             f"{(y_ev[keep] == y_ev[keep][:, :1]).mean():.3f}",
             "clean accuracy LR {:.4f} centroid {:.4f} 10-NN {:.4f}".format(
                 *[(p == yk).mean() for p in clean])]
    print("\n".join(notes))

    rows = []
    for snr in SNRS:
        rho = 10 ** (snr / 10)
        for d_c in DC_GRID:
            V_spec, _ = learn_structure_spectral(Z[tup_cal], d_c)
            for s in SEEDS:
                est_all = {n: [] for n in NAMES}
                truth_x, truth_y, scene_all, tup_all = [], [], [], []
                for qb in np.unique(q):
                    m = np.where(q == qb)[0]
                    if len(m) < 20:
                        continue
                    xb = x_ev[m]
                    Gb = np.einsum('nud,nvd->nuv', xb, xb).mean(0)
                    a_hat = rank_one_fit(Gb)
                    B = affinity_matrix(a_hat)
                    rng_b = np.random.default_rng(
                        4000 + int(qb * 100) + 100000 * s)
                    tilde, h = matched_filter(xb, B, rho, rng_b)
                    lm, _ = demux_lmmse(tilde, B, h, rho)
                    rng_c = np.random.default_rng(
                        97000 + int(qb * 100) + 100000 * s)
                    est = {
                        "OMA": oma_observe(xb, h, rho, rng_c),
                        "NOMA": demux_noma_genie(xb, h, rho, rng_c),
                        "SR": demux_sr(tilde, B, h),
                        "SC": demux_sc(tilde, h),
                        "LMMSE": lm,
                        "BLMMSE": demux_block_lmmse(tilde, B, h, rho,
                                                    a_hat, V_spec),
                        "DR": demux_dr(tilde, B, h, rho, a_hat, V_spec),
                    }
                    for n, e in est.items():
                        est_all[n].append(e)
                    truth_x.append(xb)
                    truth_y.append(y_ev[m])
                for n in NAMES:
                    E = np.concatenate(est_all[n]).reshape(-1, D)
                    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)
                    xt = np.concatenate(truth_x).reshape(-1, D)
                    yt = np.concatenate(truth_y).ravel()
                    cos = (E * xt).sum(1)
                    p = classify(E)
                    rows.append((snr, d_c, s, n, float((cos < THRESH).mean()),
                                 float(cos.mean()),
                                 *[float((pp == yt).mean()) for pp in p]))
                print(f"snr={snr} d_c={d_c} seed={s} " + " ".join(
                    f"{r[3]}:ser={r[4]:.3f}/lr={r[6]:.3f}"
                    for r in rows[-len(NAMES):]), flush=True)

    with open(os.path.join(DATA, "e12c_topic.csv"), "w") as f:
        f.write("snr_db,d_c,seed,receiver,ser,mean_cos,acc_lr,acc_centroid,"
                "acc_knn10\n")
        for r in rows:
            f.write(",".join(str(v) for v in r) + "\n")

    # ---- summaries: mean (SE over seeds), paired DR - LMMSE gap ----------
    R = {(r[0], r[1], r[2], r[3]): r for r in rows}
    for snr in SNRS:
        for d_c in DC_GRID:
            line = [f"[{snr} dB, d_c={d_c}]"]
            for n in NAMES:
                v = np.array([[R[(snr, d_c, s, n)][k] for k in (4, 6, 7, 8)]
                             for s in SEEDS])
                mu, se = v.mean(0), v.std(0, ddof=1) / np.sqrt(len(SEEDS))
                line.append(f"{n}: SER {mu[0]:.3f}({se[0]:.3f}) "
                            f"LR {mu[1]:.4f}({se[1]:.4f}) "
                            f"cent {mu[2]:.4f} 10NN {mu[3]:.4f}")
            for k, nm in ((6, "LR"), (7, "centroid"), (8, "10-NN")):
                g = np.array([R[(snr, d_c, s, "DR")][k]
                              - R[(snr, d_c, s, "LMMSE")][k] for s in SEEDS])
                line.append(f"DR-LMMSE {nm}: {g.mean():+.4f} "
                            f"(paired SE {g.std(ddof=1)/np.sqrt(len(g)):.4f})")
            notes.append("\n  ".join(line))
            print(notes[-1])
    with open(os.path.join(DATA, "e12c_notes.txt"), "w") as f:
        f.write("\n".join(notes) + "\n")
    print("E12c done.")


if __name__ == "__main__":
    main()
