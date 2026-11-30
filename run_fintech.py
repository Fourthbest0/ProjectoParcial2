"""
Fases 2 y 3 - fintech_fraud
  Fase 2: caracterizacion de variables (figuras numeradas)
  Fase 3: Regresion Logistica, XGBoost y Red Neuronal + preguntas A1, A2, A3

Uso:
    python run_fintech.py                       # corrida completa
    python run_fintech.py --rapido              # prueba chica (1-2 min)
Requiere haber corrido antes etl_fintech.py (genera data/fintech_clean.parquet)
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, roc_curve
import xgboost as xgb

SEED = 42
CATS = ["moneda", "dispositivo", "segmento", "categoria_mcc", "pais"]
plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 100})


class Figuras:
    def __init__(self, carpeta, prefijo):
        self.n, self.carpeta, self.prefijo, self.lista = 0, carpeta, prefijo, []
        os.makedirs(carpeta, exist_ok=True)

    def guardar(self, fig, titulo):
        self.n += 1
        ruta = os.path.join(self.carpeta, f"{self.prefijo}_figura_{self.n:02d}.png")
        fig.savefig(ruta, dpi=150, bbox_inches="tight")
        plt.close(fig)
        self.lista.append({"figura": self.n, "archivo": ruta, "titulo": titulo})
        print(f"  Figura {self.n}: {titulo}")


def metricas_umbral(y, p, t):
    pred = p >= t
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    return {"umbral": float(t), "recall": tp / max(tp + fn, 1), "fpr": fp / max(fp + tn, 1),
            "precision": tp / max(tp + fp, 1), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def umbral_para_recall(y, p, rmin=0.80):
    """Umbral mas alto que todavia captura >= rmin del fraude (el que menos FPR genera)."""
    fpr, tpr, thr = roc_curve(y, p)
    i = int(np.argmax(tpr >= rmin))
    return float(thr[i])


def recall_max_con_fpr(y, p, fpr_max=0.015):
    fpr, tpr, thr = roc_curve(y, p)
    j = int(np.where(fpr <= fpr_max)[0].max())
    return float(tpr[j]), float(thr[j])


def epoca_sobreajuste(tr, va, k=3):
    """best = epoca con val_loss minima. divergencia = primera epoca desde la que val_loss
    sube k epocas seguidas mientras train_loss sigue bajando."""
    best = int(np.argmin(va)) + 1
    for e in range(len(va) - k):
        sube = all(va[e + i + 1] > va[e + i] for i in range(k))
        if sube and tr[e + k] < tr[e]:
            return best, e + 1
    return best, None


# ------------------------------------------------------------------ FASE 2
def fase2(df, F, out):
    print("FASE 2 - caracterizacion")
    desc = df.drop(columns=["tx_id", "timestamp", "split"]).describe(include="all").T
    desc.to_csv(os.path.join(out, "fintech_descriptivo.csv"))
    muestra = df.sample(min(len(df), 500_000), random_state=SEED)

    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    vc = df["is_fraud"].value_counts().sort_index()
    ax[0, 0].bar(["Legitima", "Fraude"], vc.values, color=["#4c72b0", "#c44e52"])
    for i, v in enumerate(vc.values):
        ax[0, 0].text(i, v, f"{v:,}\n({v / len(df):.1%})", ha="center", va="bottom")
    ax[0, 0].set_ylim(0, vc.max() * 1.18)
    ax[0, 0].set_title("(a) Balance de clases")
    h = df.groupby("hora")["is_fraud"].mean() * 100
    ax[0, 1].plot(h.index, h.values, marker="o", color="#c44e52")
    ax[0, 1].set_title("(b) % de fraude por hora"); ax[0, 1].set_xlabel("hora")
    for v, c, n in [(0, "#4c72b0", "Legitima"), (1, "#c44e52", "Fraude")]:
        ax[1, 0].hist(muestra.loc[muestra.is_fraud == v, "monto_log"], bins=50, alpha=0.6,
                      density=True, color=c, label=n)
    ax[1, 0].set_title("(c) Distribucion de log(1+monto)"); ax[1, 0].legend()
    m = (df.groupby("categoria_mcc")["is_fraud"].mean() * 100).sort_values()
    ax[1, 1].barh(m.index, m.values, color="#55a868")
    ax[1, 1].set_title("(d) % de fraude por categoria MCC")
    fig.tight_layout()
    F.guardar(fig, "Balance de clases, fraude por hora, distribucion del monto y fraude por MCC")

    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    for a, col, t in zip(ax.ravel(), ["dispositivo", "moneda", "intentos_pin", "segmento"],
                         ["(a) Dispositivo", "(b) Moneda", "(c) Intentos de PIN", "(d) Segmento"]):
        r = (df.groupby(col)["is_fraud"].mean() * 100)
        a.bar(r.index.astype(str), r.values, color="#8172b2")
        a.set_title(f"{t}: % de fraude"); a.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    F.guardar(fig, "Tasa de fraude por dispositivo, moneda, intentos de PIN y segmento")

    numc = ["monto", "monto_sobre_ingreso", "intentos_pin", "edad", "ingreso_anual", "score_buro",
            "antiguedad_meses", "riesgo_historico", "hora", "es_madrugada", "pais_extranjero", "is_fraud"]
    corr = muestra[numc].corr()
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(numc))); ax.set_xticklabels(numc, rotation=60, ha="right")
    ax.set_yticks(range(len(numc))); ax.set_yticklabels(numc); ax.grid(False)
    for i in range(len(numc)):
        for j in range(len(numc)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im); ax.set_title("Matriz de correlacion")
    fig.tight_layout()
    F.guardar(fig, "Matriz de correlacion de variables numericas")
    return {"corr_con_fraude": corr["is_fraud"].drop("is_fraud").round(4).to_dict()}



def celdas_a2(df, tr_m):
    """Monto alto (>= P90 de train) x madrugada real (1 a 5 h, donde se ve el salto en la Figura 1b)."""
    p90 = float(df.loc[tr_m, "monto"].quantile(0.90))
    d = df.assign(monto_alto=(df["monto"] >= p90).astype(int), madrugada=df["hora"].between(1, 5).astype(int))
    c = d.groupby(["monto_alto", "madrugada"])["is_fraud"].agg(["mean", "size"]).reset_index()
    c.columns = ["monto_alto", "madrugada", "tasa_fraude", "n"]
    amb = d[(d.monto_alto == 1) & (d.madrugada == 1)].groupby("categoria_mcc")["is_fraud"].agg(["mean", "size"]).reset_index()
    amb.columns = ["categoria_mcc", "tasa_fraude", "n"]
    return p90, c, amb


def figura_a2(imp, pares, df, tr_m, F, out):
    p90, celdas, amb = celdas_a2(df, tr_m)
    celdas.to_csv(os.path.join(out, "fintech_A2_celdas.csv"), index=False)
    amb.to_csv(os.path.join(out, "fintech_A2_mcc_en_ambos.csv"), index=False)
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.5))
    ax[0].barh(imp.index[::-1], imp.values[::-1], color="#55a868"); ax[0].set_title("(a) XGBoost: importancia (gain)")
    ax[1].barh([f"{a_} x {b_}" for a_, b_, _ in pares][::-1], [c_ for *_, c_ in pares][::-1], color="#dd8452")
    ax[1].set_title("(b) Top interacciones (SHAP interaction)")
    etiq = {(0, 0): "Ninguno", (1, 0): "Monto alto", (0, 1): "Madrugada\n(1-5 h)", (1, 1): "Monto alto\n+ madrugada"}
    orden = [(0, 0), (1, 0), (0, 1), (1, 1)]
    sel = lambda a_, b_: celdas[(celdas.monto_alto == a_) & (celdas.madrugada == b_)]
    tasas = [float(sel(a_, b_)["tasa_fraude"].iloc[0]) * 100 for a_, b_ in orden]
    ns = [int(sel(a_, b_)["n"].iloc[0]) for a_, b_ in orden]
    ax[2].bar(range(4), tasas, color=["#4c72b0", "#dd8452", "#dd8452", "#c44e52"])
    for i, (t, n) in enumerate(zip(tasas, ns)):
        ax[2].text(i, t, f"{t:.1f}%\n(n={n:,})", ha="center", va="bottom", fontsize=8)
    ax[2].set_xticks(range(4)); ax[2].set_xticklabels([etiq[k] for k in orden])
    ax[2].set_ylim(0, max(tasas) * 1.25); ax[2].set_ylabel("% de fraude")
    ax[2].set_title("(c) Fraude por combinacion de monto y horario")
    fig.tight_layout()
    F.guardar(fig, "Importancia de variables, interacciones principales y fraude por combinacion de monto y horario")
    return {"p90_monto": p90, "tabla": celdas.to_dict("records"), "mcc_en_monto_alto_y_madrugada": amb.to_dict("records")}

# ------------------------------------------------------------------ FASE 3
def fase3(df, F, out, a):
    print("FASE 3 - modelos")
    res = {}
    tr_m, va_m, te_m = (df["split"] == s for s in ["train", "val", "test"])
    y = df["is_fraud"].values
    X = pd.get_dummies(df.drop(columns=["tx_id", "timestamp", "split", "is_fraud"]),
                       columns=CATS, dtype=np.float32).astype(np.float32)
    cols = list(X.columns)
    Xtr, Xva, Xte = X[tr_m], X[va_m], X[te_m]
    ytr, yva, yte = y[tr_m], y[va_m], y[te_m]
    sc = StandardScaler().fit(Xtr)
    Str, Sva, Ste = (sc.transform(m).astype(np.float32) for m in (Xtr, Xva, Xte))
    res["filas"] = {"train": int(len(ytr)), "val": int(len(yva)), "test": int(len(yte)), "features": len(cols)}
    prob_val, prob_te = {}, {}

    # ---- Regresion logistica
    t0 = time.time()
    lr = LogisticRegression(max_iter=a.max_iter, solver="lbfgs", random_state=SEED)
    lr.fit(Str, ytr)
    res["lr"] = {"max_iter": a.max_iter, "iteraciones_usadas": int(lr.n_iter_[0]),
                 "convergio": bool(lr.n_iter_[0] < a.max_iter), "seg": round(time.time() - t0, 1)}
    prob_val["Regresion Logistica"] = lr.predict_proba(Sva)[:, 1]
    prob_te["Regresion Logistica"] = lr.predict_proba(Ste)[:, 1]
    print("  LR lista", res["lr"])

    # ---- XGBoost
    t0 = time.time()
    clf = xgb.XGBClassifier(n_estimators=a.n_est, learning_rate=0.05, max_depth=6, subsample=0.8,
                            colsample_bytree=0.8, tree_method="hist", eval_metric="aucpr",
                            early_stopping_rounds=50, n_jobs=-1, random_state=SEED)
    clf.fit(Xtr, ytr, eval_set=[(Xtr, ytr), (Xva, yva)], verbose=False)
    best_it = int(clf.best_iteration) + 1
    res["xgb"] = {"techo_arboles": a.n_est, "learning_rate": 0.05, "arboles_optimos": best_it,
                  "seg": round(time.time() - t0, 1)}
    prob_val["XGBoost"] = clf.predict_proba(Xva)[:, 1]
    prob_te["XGBoost"] = clf.predict_proba(Xte)[:, 1]
    print("  XGB listo", res["xgb"])
    ev = clf.evals_result()

    # ---- Red neuronal (backpropagation)
    import tensorflow as tf
    tf.random.set_seed(SEED)
    rng = np.random.RandomState(SEED)
    idx = np.arange(len(ytr))
    if len(idx) > a.nn_muestra:
        idx = rng.choice(idx, a.nn_muestra, replace=False)
    Sn, yn = Str[idx], ytr[idx]
    model = tf.keras.Sequential([
        tf.keras.layers.Input((Sn.shape[1],)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid")])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
                  metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc")])

    class Mejor(tf.keras.callbacks.Callback):
        b, w = np.inf, None
        def on_epoch_end(self, epoch, logs=None):
            if logs["val_loss"] < self.b:
                self.b, self.w = logs["val_loss"], self.model.get_weights()

    mejor = Mejor()
    t0 = time.time()
    h = model.fit(Sn, yn, validation_data=(Sva, yva), epochs=a.epocas, batch_size=1024, verbose=2,
                  callbacks=[mejor, tf.keras.callbacks.CSVLogger(os.path.join(out, "fintech_nn_historial.csv"))])
    tl, vl = h.history["loss"], h.history["val_loss"]
    best_ep, diverge_ep = epoca_sobreajuste(tl, vl)
    model.set_weights(mejor.w)
    res["nn"] = {"epocas_entrenadas": a.epocas, "filas_train_usadas": int(len(yn)),
                 "epoca_val_loss_minima": best_ep, "epoca_divergencia_sostenida": diverge_ep,
                 "train_loss_en_mejor": float(tl[best_ep - 1]), "val_loss_en_mejor": float(vl[best_ep - 1]),
                 "train_loss_final": float(tl[-1]), "val_loss_final": float(vl[-1]),
                 "seg": round(time.time() - t0, 1)}
    prob_val["Red Neuronal"] = model.predict(Sva, batch_size=8192, verbose=0).ravel()
    prob_te["Red Neuronal"] = model.predict(Ste, batch_size=8192, verbose=0).ravel()
    print("  NN lista", res["nn"])

    # ---- Metricas globales
    nombres = list(prob_te)
    res["metricas_test"] = {n: {"pr_auc": float(average_precision_score(yte, prob_te[n])),
                                "roc_auc": float(roc_auc_score(yte, prob_te[n]))} for n in nombres}
    base = res["metricas_test"]["Regresion Logistica"]["pr_auc"]
    for n in nombres:
        res["metricas_test"][n]["mejora_pr_auc_vs_lr"] = res["metricas_test"][n]["pr_auc"] - base
    res["tasa_fraude_test"] = float(yte.mean())

    # ---- A1: umbral operativo (se elige en VAL y se evalua en TEST)
    a1 = {}
    for n in nombres:
        t = umbral_para_recall(yva, prob_val[n], 0.80)
        en_val = metricas_umbral(yva, prob_val[n], t)
        en_test = metricas_umbral(yte, prob_te[n], t)
        rm, tm = recall_max_con_fpr(yte, prob_te[n], 0.015)
        a1[n] = {"umbral_elegido_en_val": t, "val": en_val, "test": en_test,
                 "cumple_en_test": bool(en_test["recall"] >= 0.80 and en_test["fpr"] < 0.015),
                 "recall_maximo_en_test_con_fpr_menor_1.5%": rm, "umbral_para_eso": tm,
                 "en_0.65": metricas_umbral(yte, prob_te[n], 0.65),
                 "en_0.82": metricas_umbral(yte, prob_te[n], 0.82)}
    res["A1_umbral"] = a1
    pd.DataFrame([{"modelo": n, "umbral": v["umbral_elegido_en_val"], "recall_test": v["test"]["recall"],
                   "fpr_test": v["test"]["fpr"], "precision_test": v["test"]["precision"],
                   "cumple": v["cumple_en_test"], "recall_max_fpr_1.5": v["recall_maximo_en_test_con_fpr_menor_1.5%"]}
                  for n, v in a1.items()]).to_csv(os.path.join(out, "fintech_A1_umbrales.csv"), index=False)

    colores = {"Regresion Logistica": "#4c72b0", "XGBoost": "#55a868", "Red Neuronal": "#c44e52"}
    # Figura: PR + ROC zoom
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for n in nombres:
        p, r, _ = precision_recall_curve(yte, prob_te[n])
        ax[0].plot(r, p, color=colores[n], label=f"{n} (PR-AUC={res['metricas_test'][n]['pr_auc']:.3f})")
        f, t_, _ = roc_curve(yte, prob_te[n])
        ax[1].plot(f * 100, t_ * 100, color=colores[n], label=n)
    ax[0].axhline(yte.mean(), ls="--", color="gray", label="Azar"); ax[0].legend()
    ax[0].set_xlabel("Recall"); ax[0].set_ylabel("Precision"); ax[0].set_title("(a) Curvas Precision-Recall (test)")
    ax[1].axvline(1.5, color="k", ls="--"); ax[1].axhline(80, color="k", ls="--")
    ax[1].fill_between([0, 1.5], 80, 100, alpha=0.15, color="green", label="Zona objetivo")
    ax[1].set_xlim(0, 10); ax[1].set_xlabel("FPR (%)"); ax[1].set_ylabel("Recall (%)")
    ax[1].set_title("(b) Recall vs FPR (zoom)"); ax[1].legend()
    fig.tight_layout()
    F.guardar(fig, "Curvas Precision-Recall y Recall vs FPR de los tres modelos")

    # Figura: aprendizaje NN + XGB
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ep = np.arange(1, len(tl) + 1)
    ax[0].plot(ep, tl, label="train_loss"); ax[0].plot(ep, vl, label="val_loss")
    ax[0].axvline(best_ep, color="green", ls="--", label=f"val_loss minima (epoca {best_ep})")
    if diverge_ep:
        ax[0].axvline(diverge_ep, color="red", ls=":", label=f"divergencia sostenida (epoca {diverge_ep})")
    ax[0].set_xlabel("Epoca"); ax[0].set_ylabel("Binary crossentropy"); ax[0].legend()
    ax[0].set_title("(a) Red Neuronal: train_loss vs val_loss")
    k0 = list(ev)[0]; k1 = list(ev)[1]
    ax[1].plot(ev[k0]["aucpr"], label="train"); ax[1].plot(ev[k1]["aucpr"], label="val")
    ax[1].axvline(best_it - 1, color="green", ls="--", label=f"optimo ({best_it} arboles)")
    ax[1].set_xlabel("Arboles"); ax[1].set_ylabel("PR-AUC"); ax[1].legend()
    ax[1].set_title("(b) XGBoost: PR-AUC por arbol")
    fig.tight_layout()
    F.guardar(fig, "Convergencia de la Red Neuronal por epoca y de XGBoost por arbol")

    # ---- A2: interacciones
    booster = clf.get_booster()
    Xs = Xte.sample(min(2000, len(Xte)), random_state=SEED)
    inter = booster.predict(xgb.DMatrix(Xs), pred_interactions=True, iteration_range=(0, best_it))
    M = np.abs(inter[:, :-1, :-1]).mean(axis=0)
    pares = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            pares.append((cols[i], cols[j], float(M[i, j] + M[j, i])))
    pares = sorted(pares, key=lambda t: -t[2])[:10]
    imp = pd.Series(booster.get_score(importance_type="gain")).sort_values(ascending=False).head(15)
    res["A2_top_interacciones"] = [{"var1": a_, "var2": b_, "fuerza": c_} for a_, b_, c_ in pares]
    res["A2_importancia_gain"] = imp.to_dict()

    res["A2_celdas"] = figura_a2(imp, pares, df, tr_m, F, out)

    # ---- guardar modelos y salidas
    clf.save_model(os.path.join(out, "fintech_xgb.json"))
    model.save(os.path.join(out, "fintech_nn.keras"))
    return res


def main(a):
    out = a.out
    os.makedirs(out, exist_ok=True)
    df = pd.read_parquet(a.data)
    if a.rapido:
        df = df.sample(60_000, random_state=SEED).sort_values("timestamp").reset_index(drop=True)
        a.epocas, a.n_est, a.nn_muestra = 4, 60, 40_000
    F = Figuras(os.path.join(out, "figuras"), "fintech")
    res = {"fase2": fase2(df, F, out)}
    res["fase3"] = fase3(df, F, out, a)
    res["figuras"] = F.lista
    with open(os.path.join(out, "fintech_resultados.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False, default=float)
    print("\nListo. Resultados en", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/fintech_clean.parquet")
    p.add_argument("--out", default="resultados/fintech")
    p.add_argument("--epocas", type=int, default=60)
    p.add_argument("--n-est", type=int, default=1000)
    p.add_argument("--max-iter", type=int, default=300)
    p.add_argument("--nn-muestra", type=int, default=1_000_000)
    p.add_argument("--rapido", action="store_true")
    main(p.parse_args())