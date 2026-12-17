#This file is for making the single gaussian distribution for the sample 
#And for the 3 Mixture 1d Gausian distribution i will use the EM ALGORITHM I WILL MAKE
#And then i will check it with the library sklearn

import numpy as np
import pandas as pd
import matplotlib as plt
from sklearn.mixture import GaussianMixture
import  common as C #FROM MY BUILD FUNCTIONS
from models import em_gam_1d,gmm_1d_pdf

def main():
    C.banner("Q1-Exploratory distributions")
    data=C.load_data()#i pick the data that  i want to use for the histogram and gaussian
    df=data.df
    idx = data.trainval                                   # TRAIN + VAL, χωρίς ετικέτες
    sub=df.iloc[idx]
    print(f" Using only Train+Val: n={len(sub)}" )
        # σημειώσεις ποιότητας δεδομένων από το common (clipping, σταθερά χαρακτηριστικά)
    notes = pd.DataFrame({"note": data.notes}, index=range(1, len(data.notes) + 1))
    C.save_table(notes, "q1_data_notes", "Data quality notes produced by \\texttt{load\\_data()}")
#--Histogram 
cols=["hours.float","victim_age","latitude","longtitude"]
xlabels={"hours_float":"hours_of_day","victim_age":"victim age(years)","latitude":"latitude(deg)","longitude":"longitube(deg)"}
fig,axes=plt.subplots(2,2,figsize=(10,7))#I make a subgraph empth and i put his size
for ax,c  in zip(axes.ravel(),cols):#here i connect its value with their box
    v=sub[c].to_numpy(float)
    bins=np.arange(0,24,0.5) if c== "hours_float" else 50
    ax.hist(v,bins=bins, color=C.KILLER_COLORS[0],edgecolor="white",linewidth=0.5)
    ax.set_title(f"{c}  (mean {v.mean():.3g}, sd {v.std():.3g})")
        ax.set_xlabel(xlabels[c])
        ax.set_ylabel("count")
        fig.suptitle("Q1 — one-dimensional distributions (TRAIN + VAL)", color=C.INK)
        fig.tight_layout()
        C.savefig(fig, "q1_histograms")
    
        stats = sub[cols].describe().T[["mean", "std", "min", "25%", "50%", "75%", "max"]]
        stats["skew"] = sub[cols].skew()
        print(stats.round(4).to_string())
        C.save_table(stats, "q1_summary_stats", "Summary statistics (TRAIN+VAL)", "{:.3f}")

#Single Gaussian 
h=sub["hour_float"].to_numpy(float)
N=len(h)
mu=h.sum()/N#mesh timh δεν ξερω με m s προσπασω να ατ βρω απο τα likehood gia kaue μ σ 
var=((h-mu) **2).sum/N#diaspora ln p(xᵢ) = −½·ln(2πσ²) − (xᵢ−μ)²/(2σ²) = −½·( ln(2πσ²) + (xᵢ−μ)²/σ² )
ll_single = float(np.sum(-0.5 * (np.log(2 * np.pi * var) + (h - mu) ** 2 / var)))
printf(f"\n (a)Single Gaussian : mu ={mu:.3f} h,sigma={np.sqrt(var):.3f} h",f"log-lik={li_single:.1f}")
#Mixed gaussian i use the function that i have build to 
#Expectation maximaization with Gausian mixture model 
#Because i dont know where i choose 3 random input as center i see where its value fits better and then i compute the nexts ones 
gm=em_gmm_1d(h,k=3,n_init=10,seed=c.RANDOM_SEED)
print("  (b) 3-component mixture (our EM):")
for j in range(3):
    print(f"      comp {j+1}: alpha = {gm['weights'][j]:.3f}, m = {gm['means'][j]:.2f} h, "
            f"s = {np.sqrt(gm['vars'][j]):.2f} h")
print(f"      log-lik = {gm['loglik']:.1f}  ({len(gm['history'])} EM iterations)")

#elenxos me thn build in bibliouhkh 
sk=GaussianMixture(3,n_init=10,seed=C.RANDOM_SEED).fit(h[:,None])#I HAVE TO CHANGE HOW THE TABLE IS BECAUSE SKLEARN TAKE ONLY 2 D ARRAYS 
ll_sk=float(sk.score(h[:,None])*N)
print(f"      sklearn GaussianMixture log-lik = {ll_sk:.1f} "
        f"(difference {gm['loglik'] - ll_sk:+.3f})")#gia thn single 2 noumera kai gia thn mix 3 m 3 s kai ola pou auroizoun se 1 opote ama jereis 2 bgazeis 3
k_single, k_mix = 2, 3 * 3 - 1
bic_single = -2 * ll_single + k_single * np.log(N)
bic_mix = -2 * gm["loglik"] + k_mix * np.log(N)
aic_single = -2 * ll_single + 2 * k_single
aic_mix = -2 * gm["loglik"] + 2 * k_mix#l polyplokotothta poso polu kanoyn fit ta dedomena sta stoixeia kai p posoi parametroi alazoun
print(f"      BIC single = {bic_single:.1f} | BIC mixture = {bic_mix:.1f} "
    f"-> {'mixture' if bic_mix < bic_single else 'single Gaussian'} preferred")

near_midnight=np.mean((h>=23)|(h<1))
print(f"      Fraction of incidents between 23:00 and 01:00: {near_midnight:.3f} "
f"({near_midnight / (2 / 24):.2f}x a uniform clock). A large value means activity "
f"wraps around midnight,\n      which a Gaussian on [0, 24) cannot capture.")
#i put with the panda library the output into a visual table 
comp_tab = pd.DataFrame({
    "model": ["single Gaussian", "3-GMM (EM)"],
    "params": [k_single, k_mix],
    "log_lik": [ll_single, gm["loglik"]],
    "AIC": [aic_single, aic_mix], "BIC": [bic_single, bic_mix]}).set_index("model")
C.save_table(comp_tab, "q1_hour_model_comparison",
                "hour\\_float: single Gaussian vs 3-component mixture", "{:.1f}")
mix_tab = pd.DataFrame({"alpha_j": gm["weights"], "m_j (h)": gm["means"],
                        "s_j (h)": np.sqrt(gm["vars"])},
                        index=[f"component {j+1}" for j in range(3)])
C.save_table(mix_tab, "q1_mixture_params", "EM estimates of the 3-component mixture")

#plot the fits of the two gaussian in the hours float histogram το πηρα απο llm 
grid = np.linspace(0, 24, 600)
single_pdf, _ = gmm_1d_pdf(grid, np.array([1.0]), np.array([mu]), np.array([var]))
mix_pdf, comps = gmm_1d_pdf(grid, gm["weights"], gm["means"], gm["vars"])

fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(h, bins=np.arange(0, 24.5, 0.5), density=True, color=C.KILLER_COLORS[0],
        alpha=0.45, edgecolor="white", linewidth=0.5, label="hour_float (TRAIN+VAL)")
ax.plot(grid, single_pdf, color=C.KILLER_COLORS[1], lw=2,
        label=f"single Gaussian (μ={mu:.2f}, σ={np.sqrt(var):.2f})")
ax.plot(grid, mix_pdf, color=C.INK, lw=2.5, label="3-GMM (EM)")
for j in range(len(gm["weights"])):
    ax.plot(grid, comps[:, j], "--", lw=1,
            color=C.KILLER_COLORS[(j + 2) % len(C.KILLER_COLORS)],
            label=f"component {j+1} (α={gm['weights'][j]:.2f}, m={gm['means'][j]:.2f} h)")
ax.set_xlim(0, 24)
ax.set_xticks(range(0, 25, 2))
ax.set_xlabel(xlabels["hour_float"])
ax.set_ylabel("density")
ax.legend(fontsize=8)
fig.suptitle("Q1 — hour_float: single Gaussian vs 3-component mixture (TRAIN + VAL)", color=C.INK)
fig.tight_layout()
C.savefig(fig, "q1_hour_gaussian_fits")
#εδς απλα προσπαθω να δειξω για καθε em iteration ποσο αυαξανεται το likehood
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot(np.arange(1, len(gm["history"]) + 1), gm["history"], color=C.KILLER_COLORS[0])
ax.set_xlabel("EM iteration")
ax.set_ylabel("log-likelihood")
ax.set_title("Q1 — EM convergence (best restart)")
C.savefig(fig, "q1_em_convergence")

#2D TRYING TO FIND SOME CORRELATION BETWEEN DATA NO LABELS
fig,axes=plt.subplots(1,2,figsize=(12,4.8))
for ax,c in zip(axes,["latitude","longtitude"]):
    hb=ax.hexbin(sub["hour_float"],sub[c],gridsize=45,cmap=C.SEQUENTIAL,mincnt=1,linewirdths=0.2)
    ax.set_xlabel("hours_float(h)")
    ax.set_ylabel(c)
    ax.set_xlim(0,24)
    ax.set_xtricks(range(0,25,3))
    ax.set_title(f"hour_float vs {c} (no labels)")
    fig.colorbar(hb, ax=ax, label="incidents per cell")
fig.suptitle("Q1 — two-dimensional structure (TRAIN + VAL)", color=C.INK)
fig.tight_layout()
C.savefig(fig, "q1_hour_vs_space")
#imake a graph that shows how the criminal move 
fig, ax = plt.subplots(figsize=(6.5, 5.5))
ax.scatter(sub["longitude"], sub["latitude"], s=5, alpha=0.35, color=C.INK2)
ax.set_xlabel("longitude")
ax.set_ylabel("latitude")
ax.set_title("Q1 — spatial distribution of incidents (no labels)")
C.savefig(fig, "q1_lat_lon_scatter")
#i save the results 
C.save_json("q1", {
    "n_train_val": N, "single": {"mu": mu, "sigma": float(np.sqrt(var)), "loglik": ll_single,
                                    "AIC": aic_single, "BIC": bic_single},
    "mixture": {"weights": gm["weights"], "means": gm["means"],
                "sigmas": np.sqrt(gm["vars"]), "loglik": gm["loglik"],
                "AIC": aic_mix, "BIC": bic_mix, "sklearn_loglik": ll_sk},
    "frac_23_to_01": float(near_midnight)})

print("\n  -> Για το report: σύγκρινε BIC, κοίτα αν η μία Gaussian 'γεμίζει' κενά που "
        "\n     δεν έχει το ιστόγραμμα, και περιέγραψε τις λωρίδες/κενά στο q1_hour_vs_space.png.")


if __name__ == "__main__":
    main ()