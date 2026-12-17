"""
(C)MAXIMUM LIKEHOOD GAUSSIAN:
    •Εδω παρουσιαζω την συνδιακυμανση μερικων στοιχειων μεσω heatmap ομως επειδη εχουν πολλυ δαιφορετικες κλιμακες τα στοιχεια 
    χρησιμοποιω συμμετρικη λογαριθμικη κλιμακα χρωματων (SymLogNorm)
    Heatmap που πινακα συσχετισης R̂_k(p,q) = Σ̂(p,q) / sqrt(Σ̂(p,p) Σ̂(q,q))
    που λεει ποια ζευγη σχετιζονται γραμικα 
    Ελλειψεις με στοιχεια 2D βρισκοντας Mk Sk απο Train και μετα διαλεγουμε να σχηματισουμε αυτο το 
    την ελλειψη με βαση την μεγαλυτερη αποσταση ενος σημειο Mahalanobis απο τα mk sk που βρηκα 
    D_i² = (x_i − μ̂)^T Σ̂^{-1} (x_i − μ̂)   (απόσταση Mahalanobis²)
    c_k = max_i D_i² Πώς ζωγραφίζεται: αν Σ̂ = L L^T (Cholesky),
    τότε x(θ) = μ̂ + sqrt(c_k) L [cos θ, sin θ]^T, θ ∈ [0, 2π), είναι ακριβώς η έλλειψη.
    Με διακεκομμένη γραμμή δείχνουμε και την έλλειψη 95% (c = χ²_2(0.95) = 5.99),
    γιατί η «max» έλλειψη επηρεάζεται πολύ από  (outliers).
"""
import numpy as np 
import pandas as pd
import matplotlib.pyplot as okt
from matplotlib.colors import SymLogNorm
from scipy.stats import multivariate_normal,chi2

import common as C 
from models import gaussian_mle,gausssian_logpdf

SHORT = {"hour_float": "hour", "latitude": "lat", "longitude": "lon", "victim_age": "age",
         "temp_c": "temp", "humidity": "hum", "dist_precinct_km": "dist", "pop_density": "dens"}
#Ηere the function computes the total log_likehood of its input under a multidimentional gaussian 
def scripy_loglik(X,mu,Sigma):
    try:
        return float(multivariate_normal(mean=mu,cov=Sigma).logpdf(X).sum()), "direct"
    except np.linalg.LinAlgError:#se periptosh poy exoyn poly diafora klimakas opvws edw
        sp=np.sqrt(np.diag(Sigma))
        ll_z=multivariate_normal(mean=mu/sp,cov=Sigma/np.outer(sd,sd)).logpdf(X/sp)
        return float(ll_z.sum() - len(X) * np.log(sd).sum()), "rescaled"

def ellipse_points(mu, Sigma, c, n=200):
    """Σημεία της έλλειψης (x−μ)^T Σ^{-1} (x−μ) = c."""
    L = np.linalg.cholesky(Sigma)
    t = np.linspace(0, 2 * np.pi, n)
    return mu[:, None] + np.sqrt(c) * L @ np.vstack([np.cos(t), np.sin(t)])

def main():
    C.banner("Q2-Maximun LikeHood Gaussian per killer")
    data =C.load_data()
    X=C.X_cont(data)
    idx=data.train_lab
    Xtr,ytr=X[idx],data.y[idx]
    S,names=data.S,data.killer_names()
    feats=C.CONT_FEATURES
    short=[SHORT[f]for f in feats]
#Το X[idx] διαλέγει γραμμές από τον πίνακα X: κρατάει μόνο τις γραμμές που οι αριθμοί τους
#βρίσκονται στο idx, με αυτή τη σειρά. Στο numpy αυτό λέγεται fancy indexing: αντί για έναν αριθμό, δίνεις μέσα στις αγκύλες έναν πίνακα από αριθμούς γραμμών.
    params,rows={},[]
    for k in range(S):
        Xk=Xtr[ytr==k]
        mu,Sig=gaussian_mle(Xk)#dikh moy ypolpoihsh 
        params[k]=(mu,Sig)
        ll_ours=float(gausssian_logpdf(Xk,mu,Sig).sum())
        ll_lib,method=scripy_loglik(Xk,mu,Sig)
        same_mu = np.allclose(mu, Xk.mean(axis=0))
        same_cov = np.allclose(Sig, np.cov(Xk, rowvar=False, bias=True))
        rows.append({"killer": names[k], "N_k": len(Xk), "loglik_ours": ll_ours,
                            "loglik_scipy": ll_lib, "abs_diff": abs(ll_ours - ll_lib), "scipy_route": method,
                            "mu_matches_numpy": same_mu, "Sigma_matches_numpy": same_cov})
        #ομαδοποιω τα περισττικα καθε δολοφονο και βρισκω το μ σ για καθε στοιχειο 
    check = pd.DataFrame(rows).set_index("killer")
    print(check.to_string(float_format=lambda v: f"{v:.6g}"))
    ok = bool((check["abs_diff"] < 1e-6 * check["loglik_scipy"].abs().max()).all())
    print(f"\n  Log-likelihoods match scipy to numerical tolerance: {ok}")
    C.save_table(check[["N_k", "loglik_ours", "loglik_scipy", "abs_diff"]],
                "q2_loglik_check", "Log-likelihood of the MLE Gaussians: ours vs scipy",
                "{:.4g}")
    mu_tab = pd.DataFrame([params[k][0] for k in range(S)], index=names, columns=short)
    print("\n  Estimated means mu_k:\n" + mu_tab.to_string(float_format=lambda v: f"{v:.4g}"))
    C.save_table(mu_tab, "q2_means", "MLE means $\\hat\\mu_k$ per killer (TRAIN)", "{:.6g}")
    std_tab = pd.DataFrame([np.sqrt(np.diag(params[k][1])) for k in range(S)],
                        index=names, columns=short)
    C.save_table(std_tab, "q2_stds", "Standard deviations $\\sqrt{\\hat\\Sigma_k(p,p)}$", "{:.4g}")
    np.savez(C.MODEL_DIR / "q2_gaussians.npz", mu=np.array([params[k][0] for k in range(S)]),
            Sigma=np.array([params[k][1] for k in range(S)]), killer_ids=data.killer_ids)
    #--heatmap
    nc = 4
    nr = int(np.ceil(S / nc))
    allabs = np.concatenate([np.abs(params[k][1]).ravel() for k in range(S)])
    vmax = allabs.max()
    linthresh = max(np.percentile(allabs[allabs > 0], 10), 1e-12)
    norm = SymLogNorm(linthresh=linthresh, vmin=-vmax, vmax=vmax, base=10)
    for kind in ("covariance", "correlation"):
        fig, axes = plt.subplots(nr, nc, figsize=(3.3 * nc, 3.2 * nr + 0.4), squeeze=False)
        for k in range(nr * nc):
            ax = axes.ravel()[k]
            if k >= S:
                ax.axis("off")
                continue
            Sig = params[k][1]
            if kind == "covariance":
                M, kw = Sig, dict(norm=norm)
            else:
                sd = np.sqrt(np.diag(Sig))
                M, kw = Sig / np.outer(sd, sd), dict(vmin=-1, vmax=1)
            im = ax.imshow(M, cmap=C.DIVERGING, **kw)
            ax.grid(False)
            ax.set_xticks(range(len(feats)), short, rotation=90, fontsize=7)
            ax.set_yticks(range(len(feats)), short, fontsize=7)
            ax.set_title(f"{names[k]}  (N={int((ytr == k).sum())})")
            if kind == "correlation":
                for p in range(len(feats)):
                    for q in range(len(feats)):
                        if p != q and abs(M[p, q]) >= 0.3:   # γράφουμε μόνο τις «ισχυρές»
                            ax.text(q, p, f"{M[p, q]:.1f}", ha="center", va="center",
                                    fontsize=6, color="white" if abs(M[p, q]) > 0.6 else C.INK)
        cb = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02,
                        label="covariance (symmetric log scale)" if kind == "covariance"
                        else "correlation")
        if kind == "covariance":   # λιγότερες ετικέτες: μία ανά 3 τάξεις μεγέθους
            top = int(np.floor(np.log10(vmax)))
            low = int(np.ceil(np.log10(linthresh)))
            pos = [10.0 ** e for e in range(top, low - 1, -3)]
            cb.set_ticks(sorted([-p for p in pos] + [0.0] + pos))
        fig.suptitle(f"Q2 — per-killer {kind} matrices of the continuous features (TRAIN)",
                    color=C.INK)
        C.savefig(fig, f"q2_{kind}_heatmaps")
#Ellipse 
killers=range(S)
pairs = [("longitude", "latitude"), ("hour_float", "latitude")]   # (άξονας x, άξονας y)
fig, axes = plt.subplots(1, len(pairs), figsize=(13, 5.8))
c_rows = {k: {"N_k": int(np.sum(ytr == k)), "2 ln N_k": 2 * np.log(np.sum(ytr == k))}
            for k in killers}

for ax, (fx, fy) in zip(axes, pairs):
        j = [feats.index(fx), feats.index(fy)]      # θέσεις των 2 features μέσα στο x^(c)
        for k in killers:
            mu, Sig = params[k]
            mu2 = mu[j]                             # μ̂_k^(2)
            S2 = Sig[np.ix_(j, j)]                  # Σ̂_k^(2) = το 2x2 υπο-μπλοκ του Σ̂_k
            P2 = Xtr[ytr == k][:, j]                # τα TRAIN σημεία του killer k στο επίπεδο
            diff = P2 - mu2
            D2 = np.sum((diff @ np.linalg.inv(S2)) * diff, axis=1)   # D_i^2 για κάθε σημείο
            ck = D2.max()                                            # c_k = max_i D_i^2
            ex, ey = ellipse_points(mu2, S2, ck)
            ax.scatter(P2[:, 0], P2[:, 1], s=5, color=C.killer_color(k),
                    marker=C.killer_marker(k), alpha=0.35, linewidths=0)
            ax.plot(ex, ey, color=C.killer_color(k), lw=1.8, label=f"{k}")
            ax.plot(mu2[0], mu2[1], marker="+", color=C.killer_color(k), ms=10, mew=2)
            tag = f"{SHORT[fx]},{SHORT[fy]}"
            c_rows[k][f"c_k ({tag})"] = ck
            c_rows[k][f"chi2 mass ({tag})"] = chi2.cdf(ck, df=2)
        if fx == "hour_float":                      # τα όρια της μέρας
            for h in (0, 24):
                ax.axvline(h, color=C.INK_2, lw=1, ls="--")
        ax.set_xlabel(fx)
        ax.set_ylabel(fy)
        ax.set_title(f"{fy} vs {fx}")

axes[0].legend(title="killer", ncol=2, loc="lower left")
fig.suptitle("Q2 — Mahalanobis ellipses per killer (TRAIN)", color=C.INK)
fig.tight_layout()
C.savefig(fig, "q2_ellipses")

c_tab = pd.DataFrame(c_rows).T
c_tab.index = names
c_tab["N_k"] = c_tab["N_k"].astype(int)
print("\n  Ellipse constants c_k:\n" + c_tab.to_string(float_format=lambda v: f"{v:.4g}"))
C.save_table(c_tab, "q2_ellipse_c",
            "Ellipse constants $c_k=\\max_i D_i^2$ per killer and 2D projection", "{:.4g}")
    C.save_json("q2", {"loglik_check": check.reset_index().to_dict(orient="records"),
                       "all_match": ok, "means": mu_tab.to_dict(), "c_k": ell.to_dict()})
    print("\n  -> Στο report: γράψε την παραγωγή (a) από το docstring, δείξε τον πίνακα "
          "\n     ελέγχου log-likelihood και σχολίασε ποιοι δολοφόνοι έχουν ισχυρές συσχετίσεις "
          "\n     και πόσο επικαλύπτονται οι ελλείψεις τους.")


if __name__ == "__main__":
    main()
