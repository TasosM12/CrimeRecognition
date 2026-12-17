from __future__ import annotations
import json 
import os
import sys
from dataclasses import dataclass,field
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")#σωζουμε τα γραφηματα σε αρχεια
import matplotlib.pyplot as ptl 
from matplotlib.colors import LinearSegmentedColormap,ListedColormap

BASE_DIR=Path(__file__).resolve().parent
OUT_DIR=BASE_DIR/"outputs"
FIG_DIR=BASE_DIR/"figures"
TAB_DIR = OUT_DIR / "tables"    # .tex πίνακες + .csv
MET_DIR = OUT_DIR / "metrics"   # .json με τα νούμερα κάθε ερωτήματος
PRED_DIR = OUT_DIR / "preds"    # πιθανότητες κάθε μοντέλου (για το submission)
MODEL_DIR = OUT_DIR / "models"  # εκπαιδευμένα μοντέλα (π.χ. το SVM για το Q7)

RANDOM_SEED = 42
PROXY_VAL_FRACTION = 0.20   # ποσοστό TRAIN που γίνεται VAL-proxy αν το VAL δεν έχει ετικέτες
USE_CYCLIC_HOUR = True      # sin/cos της ώρας στα Q4–Q6 (βλ. σχόλιο πάνω)
M_OVERRIDE = None           # βάλε π.χ. 4 για να ΕΠΙΒΑΛΕΙΣ το m της PCA (Q7/Q8)

# Συνεχή χαρακτηριστικά, με τη σειρά της εκφώνησης (dc = 8)
CONT_FEATURES = [
    "hour_float", "latitude", "longitude", "victim_age",
    "temp_c", "humidity", "dist_precinct_km", "pop_density",
]
# Κατηγορικά χαρακτηριστικά και οι δυνατές τιμές τους (C1=6, C2=4, C3=5, C4=2)
CAT_FEATURES = {
    "weapon_code": [0, 1, 2, 3, 4, 5],
    "scene_type": [0, 1, 2, 3],
    "weather": [0, 1, 2, 3, 4],
    "vic_gender": [0, 1],
}
CAT_VALUE_NAMES = {
    "weapon_code": {0: "knife", 1: "handgun9mm", 2: "revolver38", 3: "shotgun",
                    4: "blunt", 5: "unknown"},
    "scene_type": {0: "street", 1: "residence", 2: "business", 3: "other"},
    "weather": {0: "clear", 1: "rain", 2: "snow", 3: "fog", 4: "unknown"},
    "vic_gender": {0: "male", 1: "female"},
}

# Χρώματα για τους δολοφόνους (σταθερή σειρά, ελεγμένη για αχρωματοψία) και
# διαφορετικό σχήμα δείκτη ανά δολοφόνο, ώστε η ταυτότητα να μη στηρίζεται
# μόνο στο χρώμα (σημαντικό και για ασπρόμαυρη εκτύπωση του report).
KILLER_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600",
                 "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
KILLER_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
# Αποκλίνουσα κλίμακα: μπλε (αρνητικό) -> γκρι (0) -> κόκκινο (θετικό)
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#0e3d7e", "#257de0", "#efefef", "#ec4647", "#8f1d1e"])
# Διαδοχική κλίμακα: ένα χρώμα, ανοιχτό -> σκούρο
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
#Here because i will put the crimescvs near the other files i dont need itbut i use it in care someone else wants to run it
def data_path(path=None)->Path:
    if path is not None:
        return Path(path)
    if len(sys.argv) > 1 and sys.argv[1].lower().endswith(".csv"):
        return Path(sys.argv[1])
    if os.environ.get("CRIMES_CSV"):
        return Path(os.environ["CRIMES_CSV"])
    return BASE_DIR / "crimes.csv"
@dataclass
class Data:
    #Here is everything a queston may need 
    df:pd.DataFrame
    killer_ids:np.ndarray
    killer_ids: np.ndarray
    y: np.ndarray
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    train_lab: np.ndarray
    fit: np.ndarray
    ev: np.ndarray
    ev_name: str
    val_labeled: bool
    cont_mean: np.ndarray = field(repr=False, default=None)
    cont_std: np.ndarray = field(repr=False, default=None)
    path: Path = None
    test_labeled: bool = False
    proxy_val: bool = False
    notes: list = field(default_factory=list)

    @property
    def s(self) ->int:
        return len(self.killer_ids)
    @property
    def n(self) ->int:
     return len(self.df)

    def killer_names(self):
        return [f"K{int(k)}" for k in self.killer_ids]

    # ---- βολικά shortcuts --------------------------------------------------
    @property
    def trainval(self) -> np.ndarray:
        """TRAIN + VAL μαζί (π.χ. για τα ιστογράμματα του Q1)."""
        return np.concatenate([self.train, self.val])

    @property
    def incident_id(self) -> np.ndarray:
        """Τα incident_id όλων των περιστατικών (για το submission.csv)."""
        return self.df["incident_id"].to_numpy()

    @property
    def split(self) -> np.ndarray:
        """'TRAIN' / 'VAL' / 'TEST' για κάθε περιστατικό."""
        return self.df["split"].to_numpy()

    def majority_baseline(self):
        """Το πιο «χαζό» μοντέλο: προβλέπει ΠΑΝΤΑ τον δολοφόνο με τα περισσότερα
        περιστατικά στο fit. Επιστρέφει (όνομα, accuracy στο ev). Κάθε πραγματικό
        μοντέλο πρέπει να είναι αρκετά πάνω από αυτό το νούμερο."""
        maj = int(np.argmax(np.bincount(self.y[self.fit], minlength=self.S)))
        return self.killer_names()[maj], float(np.mean(self.y[self.ev] == maj))

    def summary(self) -> None:
        """Σύνοψη: μεγέθη, πού εκπαιδεύουμε/αξιολογούμε, πλήθος ανά δολοφόνο,
        majority baseline και όλες οι προειδοποιήσεις για τα δεδομένα."""
        print(f"  File   : {self.path}")
        print(f"  Rows   : N={self.N} | TRAIN={len(self.train)} (labelled {len(self.train_lab)}) "
            f"| VAL={len(self.val)} | TEST={len(self.test)} | S={self.S}")
        print(f"  Labels : TRAIN yes | VAL {'yes' if self.val_labeled else 'NO (hidden)'} "
            f"| TEST {'yes' if self.test_labeled else 'hidden'}")
        print(f"  Fit on : {len(self.fit)} rows | evaluate on: {self.ev_name} ({len(self.ev)} rows)")
        counts = np.bincount(self.y[self.train_lab], minlength=self.S)
        print("  TRAIN per killer: " + ", ".join(f"{n}:{c}" for n, c in
                                                zip(self.killer_names(), counts)))
        name, base = self.majority_baseline()
        print(f"  Majority baseline (always {name}) on {self.ev_name}: {base:.3f}")
        for note in self.notes:
            print(f"  ! {note}")

def _quality_notes(df: pd.DataFrame, train_lab: np.ndarray, y: np.ndarray,killer_ids: np.ndarray) -> list:
    """Παρατηρήσεις που επηρεάζουν τα μοντέλα:
      * «κομμένες» τιμές: >1% των γραμμών ακριβώς στο min ή στο max (clipping)
      * δολοφόνος με χαρακτηριστικό ΣΤΑΘΕΡΟ στο TRAIN -> ο Σ_k του είναι ιδιάζων
      * δολοφόνος με λιγότερα περιστατικά από χαρακτηριστικά -> επίσης ιδιάζων Σ_k"""
    notes = []
    X = df[CONT_FEATURES].to_numpy(float)
    for j, c in enumerate(CONT_FEATURES):
        for which, val in (("min", X[:, j].min()), ("max", X[:, j].max())):
            frac = float(np.mean(X[:, j] == val))
            if frac > 0.01:
                notes.append(f"{c}: {frac:.1%} of rows sit exactly at the {which} "
                            f"({val:g}) -> looks clipped.")
    for k, kid in enumerate(killer_ids):
        rows = train_lab[y[train_lab] == k]
        if len(rows) <= len(CONT_FEATURES):
            notes.append(f"K{kid}: only {len(rows)} TRAIN rows -> Sigma_K{kid} is singular.")
        if len(rows) == 0:
            continue
        sd = X[rows].std(axis=0)
        for j in np.flatnonzero(sd < 1e-12):
            notes.append(f"K{kid}: {CONT_FEATURES[j]} is constant on TRAIN "
                        f"(= {X[rows[0], j]:g}) -> Sigma_K{kid} is singular (regularised in Q2/Q3).")
    return notes


def load_data(verbose: bool = True) -> Data:
    """Διαβάζει το crimes.csv, κρύβει τις ετικέτες του TEST και φτιάχνει τους δείκτες
    TRAIN/VAL/TEST και fit/ev. Το αρχείο είναι ήδη καθαρό (χωρίς κενά, σωστά
    ονόματα στηλών και κωδικοί), οπότε δεν χρειάζεται βήμα καθαρισμού."""
    path = data_path()
    if not path.exists():
        sys.exit(f"[ERROR] Δεν βρέθηκε το {path}. Βάλε το crimes.csv δίπλα στα .py "
                 f"ή δώσε τη διαδρομή:  python {Path(sys.argv[0]).name} path/to/crimes.csv")
    df = pd.read_csv(path)
    notes = []

    split = df["split"].to_numpy()
    train, val, test = (np.flatnonzero(split == s) for s in SPLITS)

    # --- Ετικέτες: οι δολοφόνοι ορίζονται από το TRAIN· killer_id -> δείκτης 0..S-1 ---
    kid = df["killer_id"]
    killer_ids = np.sort(kid.iloc[train].dropna().unique()).astype(int)
    lookup = {k: j for j, k in enumerate(killer_ids)}
    y = np.array(kid.map(lookup).fillna(HIDDEN), dtype=int)     # κενό ή άγνωστο -> HIDDEN

    val_labeled = len(val) > 0 and bool(np.all(y[val] != HIDDEN))
    test_labeled = len(test) > 0 and bool(np.all(y[test] != HIDDEN))
    if HIDE_TEST_LABELS and test_labeled:
        notes.append("TEST labels exist in the file but are hidden (HIDE_TEST_LABELS=True).")
        y[test] = HIDDEN
        test_labeled = False

    train_lab = train[y[train] != HIDDEN]

    if FORCE_PROXY_VAL or not val_labeled:
        # Στρωματοποιημένη διάσπαση: κάθε δολοφόνος έχει το ίδιο ποσοστό στο proxy.
        fit, ev = stratified_split(train_lab, y, PROXY_VAL_FRACTION, RANDOM_SEED)
        ev_name = "VAL-proxy"
        notes.append(f"Evaluating on a stratified {PROXY_VAL_FRACTION:.0%} of TRAIN (VAL-proxy); "
                "final models are refit on all of TRAIN. Use score.py for the real VAL.")
    else:
        fit, ev, ev_name = train_lab, val, "VAL"

    notes += _quality_notes(df, train_lab, y, killer_ids)
    # τυποποίηση: mean/std ΜΟΝΟ από το TRAIN· σταθερή στήλη -> διαιρούμε με 1 (όχι 0/0)
    Xtr = df[CONT_FEATURES].to_numpy(float)[train]
    std = Xtr.std(axis=0)
    data = Data(df=df, killer_ids=killer_ids, y=y, train=train, val=val, test=test,
                train_lab=train_lab, fit=fit, ev=ev, ev_name=ev_name, val_labeled=val_labeled,
                cont_mean=Xtr.mean(axis=0), cont_std=np.where(std > 1e-12, std, 1.0),
                path=path, test_labeled=test_labeled, notes=notes)
    if verbose:
        data.summary()
    return data

def X_cont(data: Data) -> np.ndarray:
    """Τα 8 συνεχή χαρακτηριστικά σε ΑΡΧΙΚΕΣ μονάδες (N x 8). Για Q1–Q3."""
    return data.df[CONT_FEATURES].to_numpy(float)


def one_hot_block(data: Data):
    """One-hot κωδικοποίηση των 4 κατηγορικών (N x 17).
    Για κάθε μεταβλητή με C τιμές φτιάχνουμε C στήλες· η στήλη της τιμής που
    έχει το περιστατικό παίρνει 1, οι υπόλοιπες 0 (το e^(weapon)(w_i) της εκφώνησης)."""
    blocks, names = [], []
    for c, values in CAT_FEATURES.items():
        col = data.df[c].to_numpy()
        blocks.append((col[:, None] == np.array(values)[None, :]).astype(float))
        names += [f"{c}={CAT_VALUE_NAMES.get(c, {}).get(v, v)}" for v in values]
    return np.hstack(blocks), names


def X_full(data: Data, cyclic: bool = USE_CYCLIC_HOUR):
    """Πλήρες διάνυσμα x_i = [ τυποποιημένα συνεχή ; (sin,cos ώρας) ; one-hot ].

    Τυποποίηση (standardisation): z = (x - μ_TRAIN) / σ_TRAIN.  Χωρίς αυτή,
    το pop_density (χιλιάδες) θα «έπνιγε» το hour_float (0–24) σε κάθε μέθοδο
    που στηρίζεται σε αποστάσεις ή εσωτερικά γινόμενα (SVM, PCA, k-means, MLP).
    Τα μ, σ υπολογίζονται ΜΟΝΟ από το TRAIN (αλλιώς «διαρρέει» πληροφορία).

    Επιστρέφει: X (N x d), ονόματα στηλών, τύπο κάθε στήλης ('cont' ή 'cat')."""
    Xc = (X_cont(data) - data.cont_mean) / data.cont_std
    parts, names = [Xc], list(CONT_FEATURES)
    types = ["cont"] * len(CONT_FEATURES)
    if cyclic:
        h = data.df["hour_float"].to_numpy(float)
        parts.append(np.c_[np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)])
        names += ["hour_sin", "hour_cos"]
        types += ["cont", "cont"]
    oh, oh_names = one_hot_block(data)
    parts.append(oh)
    names += oh_names
    types += ["cat"] * len(oh_names)
    return np.hstack(parts), names, types


def X_pca_input(data: Data):
    """Ακριβώς όπως Q7(a): τυποποιημένα συνεχή + one-hot (d = 25), χωρίς sin/cos."""
    return X_full(data, cyclic=False)

def accuracy(y_true, y_pred) -> float:
    """Accuracy = (1/N) Σ δ(ĉ_i, K_i)  — ποσοστό σωστών προβλέψεων."""
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def confusion(y_true, y_pred, S: int) -> np.ndarray:
    """C[a, b] = πλήθος περιστατικών με αληθινό δολοφόνο a που προβλέφθηκαν ως b."""
    cm = np.zeros((S, S), dtype=int)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(proba: np.ndarray, y: np.ndarray) -> float:
    """Μέσο αρνητικό log-likelihood (cross-entropy) των σωστών κλάσεων."""
    return float(-np.mean(np.log(np.clip(proba[np.arange(len(y)), y], 1e-12, 1.0))))

#Μετατροπή «σκορ» (γραμμικό μοντέλο, SVM) σε πιθανότητες: P = softmax(s / T).
    Το T διαλέγεται ώστε να ελαχιστοποιεί το cross-entropy στο σύνολο
    αξιολόγησης (temperature scaling). Το argmax ΔΕΝ αλλάζει, άρα ούτε η accuracy·
    απλώς οι πιθανότητες γίνονται «ρεαλιστικές».
def fit_temperature(scores: np.ndarray, y: np.ndarray) -> float:
    from scipy.optimize import minimize_scalar
    res = minimize_scalar(lambda lt: nll(softmax(scores / np.exp(lt)), y),
                        bounds=(-7, 5), method="bounded")
    return float(np.exp(res.x))
#--Save of results 

def ensure_dirs():
    for d in (FIG_DIR, TAB_DIR, MET_DIR, PRED_DIR, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)


def banner(title: str):
    ensure_dirs()
    line = "=" * 78
    print(f"\n{line}\n {title}\n {GROUP_INFO}\n{line}")


def savefig(fig, name: str):
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  [fig]   {path.relative_to(BASE_DIR)}")


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return o


def save_json(name: str, obj: dict):
    path = MET_DIR / f"{name}.json"
    path.write_text(json.dumps(_jsonable(obj), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  [json]  {path.relative_to(BASE_DIR)}")


def load_json(name: str):
    path = MET_DIR / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def save_preds(name: str, data: Data, ev_proba: np.ndarray, all_proba: np.ndarray):
    """Αποθηκεύει, για το make_submission.py:
    ev_proba  : πιθανότητες στο σύνολο αξιολόγησης (μοντέλο εκπαιδευμένο στο fit)
    all_proba : πιθανότητες για ΟΛΑ τα N περιστατικά (τελικό μοντέλο)"""
    assert all_proba.shape == (data.N, data.S)
    np.savez(PRED_DIR / f"{name}.npz", ev_proba=ev_proba, all_proba=all_proba,
            ev_idx=data.ev, ev_acc=accuracy(data.y[data.ev], ev_proba.argmax(1)))
    print(f"  [preds] outputs/preds/{name}.npz")


def _tex(v) -> str:
    """Διαφυγή ειδικών χαρακτήρων του LaTeX (π.χ. το % ξεκινά σχόλιο!)."""
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_",
        "$": r"\$", "{": r"\{", "}": r"\}", "→": r"$\to$"}
    return "".join(rep.get(ch, ch) for ch in str(v))


def save_table(df: pd.DataFrame, name: str, caption: str, float_fmt: str = "{:.3f}"):
    """Σώζει πίνακα ως .csv και ως έτοιμο LaTeX πίνακα σε στυλ booktabs
    (\\toprule / \\midrule / \\bottomrule, όπως το template του report).
    Στο report:  \\input{outputs/tables/<name>.tex}"""
    df.to_csv(TAB_DIR / f"{name}.csv")
    cols = list(df.columns)
    numeric = [pd.api.types.is_numeric_dtype(df[c]) for c in cols]
    align = "l" + "".join("r" if n else "l" for n in numeric)
    lines = [r"\begin{table}[ht]", r"  \centering", f"  \\caption{{{caption}}}",
            f"  \\label{{tab:{name}}}", f"  \\begin{{tabular}}{{{align}}}", r"    \toprule",
            "    " + " & ".join([_tex(df.index.name or "")] + [_tex(c) for c in cols]) + r" \\",
            r"    \midrule"]
    for idx, row in zip(df.index, df.itertuples(index=False)):   # κρατά int ως int
        cells = [_tex(idx)]
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append("--" if np.isnan(v) else float_fmt.format(v))
            else:
                cells.append(_tex(v))
        lines.append("    " + " & ".join(cells) + r" \\")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
    (TAB_DIR / f"{name}.tex").write_text("\n".join(lines), encoding="utf-8")
    print(f"  [table] outputs/tables/{name}.tex (+ .csv)")

# 6. ΓΡΑΦΗΜΑΤΑ ΠΟΥ ΕΠΑΝΑΛΑΜΒΑΝΟΝΤΑΙ
# =============================================================================
def killer_color(k: int) -> str:
    if k < len(KILLER_COLORS):
        return KILLER_COLORS[k]
    return matplotlib.colormaps["tab20"](k % 20)  # μόνο αν S > 8


def killer_marker(k: int) -> str:
    return KILLER_MARKERS[k % len(KILLER_MARKERS)]


def scatter_by_killer(ax, Z2: np.ndarray, labels: np.ndarray, data: Data, s: float = 14,
                      alpha: float = 0.75, legend: bool = True):
    """Scatter 2D με χρώμα + σχήμα ανά δολοφόνο."""
    for k in range(data.S):
        m = labels == k
        if m.any():
            ax.scatter(Z2[m, 0], Z2[m, 1], s=s, alpha=alpha, c=killer_color(k),
                       marker=killer_marker(k), edgecolors="white", linewidths=0.3,
                       label=data.killer_names()[k])
    if legend:
        ax.legend(markerscale=1.6, fontsize=8, ncol=2, loc="best")


def plot_confusion(cm: np.ndarray, data: Data, title: str, name: str):
    """Confusion matrix: αριθμοί σε κάθε κελί, χρώμα = ποσοστό της γραμμής
    (δηλ. τι ποσοστό των περιστατικών του αληθινού δολοφόνου a πήγε στον b)."""
    S = data.S
    row = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(0.62 * S + 2.4, 0.62 * S + 1.6))
    im = ax.imshow(row, cmap=SEQUENTIAL, vmin=0, vmax=1)
    ax.grid(False)
    names = data.killer_names()
    ax.set_xticks(range(S), names)
    ax.set_yticks(range(S), names)
    ax.set_xlabel("Predicted killer")
    ax.set_ylabel("True killer")
    ax.set_title(title)
    for a in range(S):
        for b in range(S):
            ax.text(b, a, cm[a, b], ha="center", va="center", fontsize=8,
                    color="white" if row[a, b] > 0.55 else INK)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="row fraction")
    savefig(fig, name)


def save_confusion(cm: np.ndarray, data: Data, title: str, name: str):
    """Confusion matrix ως γράφημα + .tex/.csv πίνακας."""
    plot_confusion(cm, data, title, name)
    names = data.killer_names()
    df = pd.DataFrame(cm, index=[f"true {n}" for n in names], columns=names)
    save_table(df, name, title, float_fmt="{:.0f}")


def grid_for(Z2: np.ndarray, n: int = 300, pad: float = 0.05):
    """Πλέγμα σημείων που καλύπτει τα δεδομένα (για χρωματισμό περιοχών απόφασης)."""
    lo, hi = Z2.min(axis=0), Z2.max(axis=0)
    span = hi - lo
    xs = np.linspace(lo[0] - pad * span[0], hi[0] + pad * span[0], n)
    ys = np.linspace(lo[1] - pad * span[1], hi[1] + pad * span[1], n)
    gx, gy = np.meshgrid(xs, ys)
    return gx, gy, np.c_[gx.ravel(), gy.ravel()]


def draw_regions(ax, gx, gy, grid_labels: np.ndarray, S: int, alpha: float = 0.22):
    """Χρωματίζει κάθε σημείο του πλέγματος με το (ανοιχτό) χρώμα της κλάσης
    που προβλέπει ο ταξινομητής -> περιοχές απόφασης."""
    cmap = ListedColormap([killer_color(k) for k in range(S)])
    ax.contourf(gx, gy, grid_labels.reshape(gx.shape), levels=np.arange(-0.5, S),
                cmap=cmap, alpha=alpha, antialiased=True)


def draw_boundaries(ax, gx, gy, grid_labels: np.ndarray, S: int, color: str = INK,
                    lw: float = 1.0, ls: str = "-"):
    """Ζωγραφίζει μόνο τα ΣΥΝΟΡΑ των περιοχών: για κάθε κλάση k, η ισοϋψής 0.5
    της δείκτριας συνάρτησης 1[ĉ(x) = k] είναι ακριβώς το περίγραμμα της περιοχής της."""
    L = grid_labels.reshape(gx.shape)
    for k in range(S):
        ind = (L == k).astype(float)
        if 0 < ind.sum() < ind.size:
            ax.contour(gx, gy, ind, levels=[0.5], colors=color, linewidths=lw,
                       linestyles=ls)


# =============================================================================
# 7. ΚΟΙΝΗ 2D ΠΡΟΒΟΛΗ PCA (για τα γραφήματα των Q3c, Q4c, Q5c)
# =============================================================================
def pca_2d(data: Data):
    """PCA του Q7 (τυποποιημένα συνεχή + one-hot, fit ΜΟΝΟ στο TRAIN) και
    προβολή ΟΛΩΝ των περιστατικών στις 2 πρώτες κύριες συνιστώσες.
    Επιστρέφει (pca, Z) με Z σχήματος N x 2."""
    from models import PCA
    X, _, _ = X_pca_input(data)
    pca = PCA().fit(X[data.train])
    return pca, pca.transform(X, 2)


def cat_index(data: Data) -> np.ndarray:
    """Για κάθε κατηγορική μεταβλητή, η ΘΕΣΗ της τιμής στη λίστα CAT_FEATURES
    (N x 4 ακέραιοι) — χρήσιμο για πίνακες πιθανοτήτων P(cat = v | k)."""
    cols = []
    for c, values in CAT_FEATURES.items():
        pos = {v: j for j, v in enumerate(values)}
        cols.append(data.df[c].map(pos).to_numpy(int))
    return np.stack(cols, axis=1)


def cont_for_bayes(data: Data, cyclic: bool = USE_CYCLIC_HOUR) -> np.ndarray:
    """Συνεχή για τον 'Bayes+' : αν cyclic, η ώρα h αντικαθίσταται από
    (sin 2πh/24, cos 2πh/24) ώστε το 23:50 να είναι δίπλα στο 00:10."""
    X = X_cont(data)
    if not cyclic:
        return X
    h = X[:, 0]
    return np.c_[np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24), X[:, 1:]]


def choose_m(eigvals: np.ndarray, var_target: float = 0.80):
    """Επιλογή πλήθους κύριων συνιστωσών m.

    (1) «Αγκώνας» (elbow) του scree plot: φέρνουμε την ευθεία από το (1, λ_1)
        στο (D, λ_D) και βρίσκουμε το j με τη ΜΕΓΑΛΥΤΕΡΗ απόσταση κάτω από αυτήν —
        εκεί η καμπύλη «σπάει» από απότομη σε επίπεδη (μέθοδος kneedle).
    (2) Το μικρότερο m με αθροιστική εξηγούμενη διασπορά ≥ var_target (80%).
    Προεπιλογή: m = min(αγκώνας, m_80%), δηλ. το μικρότερο m που ικανοποιεί ένα
    από τα δύο κριτήρια (θέλουμε «μικρό» m που εξηγεί «το μεγαλύτερο μέρος»).
    Το M_OVERRIDE (πάνω στο αρχείο) υπερισχύει αν οριστεί.
    Επιστρέφει (m, info)."""
    lam = np.asarray(eigvals, float)
    D = len(lam)
    j = np.arange(1, D + 1)
    x = (j - 1) / (D - 1)
    yv = (lam - lam.min()) / (lam.max() - lam.min() + 1e-12)
    dist = (1 - x) - yv            # απόσταση (σε κανονικοποιημένες μονάδες) κάτω από τη χορδή
    m_elbow = int(j[np.argmax(dist)])
    cum = np.cumsum(lam) / lam.sum()
    m_var = int(np.searchsorted(cum, var_target) + 1)
    m = M_OVERRIDE if M_OVERRIDE is not None else max(2, min(m_elbow, m_var))
    return int(m), {"m_elbow": m_elbow, "m_var": m_var, "var_target": var_target,
                    "cum_at_m": float(cum[int(m) - 1]), "override": M_OVERRIDE is not None}