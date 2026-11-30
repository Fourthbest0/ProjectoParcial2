"""
Fases 2 y 3 - ecommerce_churn_ltv
  Fase 2: caracterizacion de variables (figuras numeradas)
  Fase 3: Regresion Logistica, XGBoost y Red Neuronal (3 clases) + preguntas B1, B2, B3

Uso:
    python run_ecommerce.py            # corrida completa
    python run_ecommerce.py --rapido   # prueba chica
Requiere haber corrido antes etl_ecommerce.py (genera data/ecommerce_clean.parquet)
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, f1_score, log_loss, accuracy_score,
                             recall_score, precision_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

SEED = 42
NOMBRES = {0: "Bajo", 1: "Medio", 2: "Alto"}
VAR_USO = ["edad", "n_sesiones", "duracion_promedio_sesion", "duracion_max_sesion", "paginas_promedio",
           "tasa_rebote", "pct_sesiones_movil", "n_ordenes", "gasto_total", "ticket_promedio", "dias_envio",
           "dias_envio_max", "tasa_devoluciones", "calificacion_promedio", "pct_calif_baja", "suscripcion_prime"]
LOGS = ["n_sesiones", "n_ordenes", "gasto_total", "ticket_promedio", "duracion_max_sesion"]
plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3})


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


def epoca_sobreajuste(tr, va, k=3):
    best = int(np.argmin(va)) + 1
    for e in range(len(va) - k):
        if all(va[e + i + 1] > va[e + i] for i in range(k)) and tr[e + k] < tr[e]:
            return best, e + 1
    return best, None


def resumen(y, pred, prob=None):
    r = {"macro_f1": float(f1_score(y, pred, average="macro")), "accuracy": float(accuracy_score(y, pred)),
         "recall_por_clase": {NOMBRES[i]: float(v) for i, v in enumerate(recall_score(y, pred, average=None))},
         "precision_por_clase": {NOMBRES[i]: float(v) for i, v in enumerate(precision_score(y, pred, average=None, zero_division=0))}}
    if prob is not None:
        r["log_loss"] = float(log_loss(y, prob, labels=[0, 1, 2]))
    return r


def matriz_pca(d):
    m = d[VAR_USO].copy()
    for c in LOGS:
        m[c] = np.log1p(m[c].clip(lower=0))
    return m


# ------------------------------------------------------------------ FASE 2
def fase2(df, F, out):
    print("FASE 2 - caracterizacion")
    df.drop(columns=["user_id", "split"]).describe(include="all").T.to_csv(os.path.join(out, "ecommerce_descriptivo.csv"))
    cl = sorted(df["riesgo_abandono"].unique())
    col = ["#55a868", "#dd8452", "#c44e52"]

    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    vc = df["riesgo_abandono"].value_counts().sort_index()
    ax[0, 0].bar([NOMBRES[i] for i in vc.index], vc.values, color=col)
    for i, v in enumerate(vc.values):
        ax[0, 0].text(i, v, f"{v / len(df):.1%}", ha="center", va="bottom")
    ax[0, 0].set_title("(a) Distribucion de riesgo de abandono")
    ct = pd.crosstab(df["canal_adquisicion"], df["riesgo_abandono"], normalize="index") * 100
    ct.columns = [NOMBRES[c] for c in ct.columns]
    ct.plot(kind="bar", stacked=True, ax=ax[0, 1], color=col, legend=True)
    ax[0, 1].set_title("(b) Riesgo por canal de adquisicion (%)"); ax[0, 1].tick_params(axis="x", rotation=30)
    ax[1, 0].boxplot([df.loc[df.riesgo_abandono == c, "tasa_rebote"] for c in cl], showfliers=False)
    ax[1, 0].set_xticklabels([NOMBRES[c] for c in cl])
    ax[1, 0].set_title("(c) tasa_rebote por clase")
    ax[1, 1].boxplot([df.loc[df.riesgo_abandono == c, "duracion_promedio_sesion"] for c in cl], showfliers=False)
    ax[1, 1].set_xticklabels([NOMBRES[c] for c in cl])
    ax[1, 1].set_title("(d) duracion_promedio_sesion (seg) por clase")
    fig.tight_layout()
    F.guardar(fig, "Distribucion del riesgo, riesgo por canal, tasa de rebote y duracion de sesion por clase")

    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    for a, v, t in zip(ax.ravel(), ["dias_envio", "tasa_devoluciones", "calificacion_promedio", "n_ordenes"],
                       ["(a) dias_envio", "(b) tasa_devoluciones", "(c) calificacion_promedio", "(d) n_ordenes"]):
        m = df.groupby("riesgo_abandono")[v].mean()
        a.bar([NOMBRES[i] for i in m.index], m.values, color=col)
        a.set_title(f"{t}: promedio por clase")
    fig.tight_layout()
    F.guardar(fig, "Logistica y compras: promedios por clase de riesgo")

    c = pd.concat([matriz_pca(df), df["riesgo_abandono"]], axis=1).corr()
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(c, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(c))); ax.set_xticklabels(c.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(c))); ax.set_yticklabels(c.columns, fontsize=8); ax.grid(False)
    for i in range(len(c)):
        for j in range(len(c)):
            ax.text(j, i, f"{c.iloc[i, j]:.1f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im); ax.set_title("Matriz de correlacion")
    fig.tight_layout()
    F.guardar(fig, "Matriz de correlacion de variables agregadas por usuario")
    return {"corr_con_riesgo": c["riesgo_abandono"].drop("riesgo_abandono").round(4).to_dict()}



def fig_b1(tb, gain, auc12, F):
    t10 = tb.sort_values("separacion_Medio_vs_Alto", ascending=False).head(10).iloc[::-1]
    y = np.arange(len(t10)); h = 0.38
    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    ax[0].barh(y + h / 2, t10["separacion_Medio_vs_Alto"], h, color="#c44e52", label="Medio vs Alto")
    ax[0].barh(y - h / 2, t10["separacion_Bajo_vs_Medio"], h, color="#4c72b0", label="Bajo vs Medio")
    ax[0].set_yticks(y); ax[0].set_yticklabels(t10["variable"])
    ax[0].set_title("(a) Poder de separacion univariado (|AUC-0.5| x 2)"); ax[0].legend(loc="lower right")
    g = gain.head(10).iloc[::-1]
    ax[1].barh(g.index, g.values, color="#55a868")
    ax[1].set_title(f"(b) XGBoost Medio vs Alto: importancia (AUC test={auc12:.3f})")
    fig.tight_layout()
    F.guardar(fig, "Variables que discriminan al riesgo Medio frente a Alto y Bajo")


def fig_b2(ev_r, f_lr, f_xg, f_lr5, f_xg5, F):
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].bar(range(1, 6), np.array(ev_r) * 100, color="#4c72b0", label="Individual")
    ax[0].plot(range(1, 6), np.cumsum(ev_r) * 100, marker="o", color="#c44e52", label="Acumulada")
    ax[0].set_xlabel("Componente"); ax[0].set_ylabel("% de varianza"); ax[0].legend(loc="center right")
    ax[0].set_title("(a) Varianza explicada por PCA")
    ancho = 0.35; x = np.arange(2)
    b1 = ax[1].bar(x - ancho / 2, [f_lr, f_xg], ancho, label="Variables completas", color="#55a868")
    b2 = ax[1].bar(x + ancho / 2, [f_lr5, f_xg5], ancho, label="Solo 5 PC", color="#dd8452")
    for b in list(b1) + list(b2):
        ax[1].text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=9)
    ax[1].set_xticks(x); ax[1].set_xticklabels(["Reg. Logistica", "XGBoost"]); ax[1].set_ylabel("Macro-F1")
    ax[1].set_ylim(0, 1.15); ax[1].legend(loc="upper right"); ax[1].set_title("(b) Macro-F1: completo vs 5 componentes")
    fig.tight_layout()
    F.guardar(fig, "Varianza explicada por PCA y Macro-F1 con variables completas vs 5 componentes")

# ------------------------------------------------------------------ FASE 3
def fase3(df, F, out, a):
    print("FASE 3 - modelos")
    res = {}
    tr_m, va_m, te_m = (df["split"] == s for s in ["train", "val", "test"])
    y = df["riesgo_abandono"].values
    X = pd.get_dummies(df.drop(columns=["user_id", "split", "riesgo_abandono"]),
                       columns=["canal_adquisicion"], dtype=np.float32).astype(np.float32)
    cols = list(X.columns)
    Xtr, Xva, Xte = X[tr_m], X[va_m], X[te_m]
    ytr, yva, yte = y[tr_m], y[va_m], y[te_m]
    sc = StandardScaler().fit(Xtr)
    Str, Sva, Ste = (sc.transform(m).astype(np.float32) for m in (Xtr, Xva, Xte))
    canal_te = df.loc[te_m, "canal_adquisicion"].values
    res["filas"] = {"train": int(len(ytr)), "val": int(len(yva)), "test": int(len(yte)), "features": len(cols)}
    preds, probs, met = {}, {}, {}

    # ---- Regresion logistica
    t0 = time.time()
    lr = LogisticRegression(max_iter=a.max_iter, solver="lbfgs", random_state=SEED).fit(Str, ytr)
    probs["Regresion Logistica"] = lr.predict_proba(Ste)
    res["lr"] = {"max_iter": a.max_iter, "iteraciones_usadas": int(lr.n_iter_[0]),
                 "convergio": bool(lr.n_iter_[0] < a.max_iter), "seg": round(time.time() - t0, 1)}
    print("  LR lista", res["lr"])

    # ---- XGBoost
    t0 = time.time()
    clf = xgb.XGBClassifier(n_estimators=a.n_est, learning_rate=0.05, max_depth=6, subsample=0.8,
                            colsample_bytree=0.8, tree_method="hist", eval_metric="mlogloss",
                            early_stopping_rounds=50, n_jobs=-1, random_state=SEED)
    clf.fit(Xtr, ytr, eval_set=[(Xtr, ytr), (Xva, yva)], verbose=False)
    best_it = int(clf.best_iteration) + 1
    probs["XGBoost"] = clf.predict_proba(Xte)
    res["xgb"] = {"techo_arboles": a.n_est, "learning_rate": 0.05, "arboles_optimos": best_it,
                  "seg": round(time.time() - t0, 1)}
    ev = clf.evals_result()
    print("  XGB listo", res["xgb"])

    # ---- Red neuronal
    import tensorflow as tf
    tf.random.set_seed(SEED)
    idx = np.arange(len(ytr))
    if len(idx) > a.nn_muestra:
        idx = np.random.RandomState(SEED).choice(idx, a.nn_muestra, replace=False)
    model = tf.keras.Sequential([
        tf.keras.layers.Input((Str.shape[1],)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(3, activation="softmax")])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])

    class Mejor(tf.keras.callbacks.Callback):
        b, w = np.inf, None
        def on_epoch_end(self, epoch, logs=None):
            if logs["val_loss"] < self.b:
                self.b, self.w = logs["val_loss"], self.model.get_weights()

    mejor = Mejor()
    t0 = time.time()
    h = model.fit(Str[idx], ytr[idx], validation_data=(Sva, yva), epochs=a.epocas, batch_size=512, verbose=2,
                  callbacks=[mejor, tf.keras.callbacks.CSVLogger(os.path.join(out, "ecommerce_nn_historial.csv"))])
    tl, vl = h.history["loss"], h.history["val_loss"]
    best_ep, div_ep = epoca_sobreajuste(tl, vl)
    model.set_weights(mejor.w)
    probs["Red Neuronal"] = model.predict(Ste, batch_size=8192, verbose=0)
    res["nn"] = {"epocas_entrenadas": a.epocas, "epoca_val_loss_minima": best_ep,
                 "epoca_divergencia_sostenida": div_ep, "seg": round(time.time() - t0, 1)}
    print("  NN lista", res["nn"])

    # ---- metricas
    nombres = list(probs)
    for n in nombres:
        preds[n] = probs[n].argmax(axis=1)
        met[n] = resumen(yte, preds[n], probs[n])
    res["metricas_test"] = met

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    for a_, n in zip(ax, nombres):
        cm = confusion_matrix(yte, preds[n], normalize="true") * 100
        a_.imshow(cm, cmap="Blues", vmin=0, vmax=100); a_.grid(False)
        for i in range(3):
            for j in range(3):
                a_.text(j, i, f"{cm[i, j]:.0f}%", ha="center", va="center", color="black")
        a_.set_xticks(range(3)); a_.set_yticks(range(3))
        a_.set_xticklabels(NOMBRES.values()); a_.set_yticklabels(NOMBRES.values())
        a_.set_xlabel("Predicho"); a_.set_ylabel("Real")
        a_.set_title(f"{n}\nMacro-F1={met[n]['macro_f1']:.3f}")
    fig.tight_layout()
    F.guardar(fig, "Matrices de confusion normalizadas por clase real (test)")

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ep = np.arange(1, len(tl) + 1)
    ax[0].plot(ep, tl, label="train_loss"); ax[0].plot(ep, vl, label="val_loss")
    ax[0].axvline(best_ep, color="green", ls="--", label=f"val_loss minima (epoca {best_ep})")
    if div_ep:
        ax[0].axvline(div_ep, color="red", ls=":", label=f"divergencia sostenida (epoca {div_ep})")
    ax[0].legend(); ax[0].set_xlabel("Epoca"); ax[0].set_title("(a) Red Neuronal: train_loss vs val_loss")
    k0, k1 = list(ev)[0], list(ev)[1]
    ax[1].plot(ev[k0]["mlogloss"], label="train"); ax[1].plot(ev[k1]["mlogloss"], label="val")
    ax[1].axvline(best_it - 1, color="green", ls="--", label=f"optimo ({best_it} arboles)")
    ax[1].legend(); ax[1].set_xlabel("Arboles"); ax[1].set_title("(b) XGBoost: mlogloss por arbol")
    fig.tight_layout()
    F.guardar(fig, "Convergencia de la Red Neuronal por epoca y de XGBoost por arbol")

    # ---- B1: variables que discriminan Medio vs Alto (y Bajo vs Medio)
    Dtr = df.loc[tr_m, VAR_USO].copy()
    ytr_s = pd.Series(ytr, index=Dtr.index)
    filas = []
    for v in VAR_USO:
        r = {"variable": v}
        for a_, b_, nom in [(0, 1, "auc_Bajo_vs_Medio"), (1, 2, "auc_Medio_vs_Alto")]:
            m = ytr_s.isin([a_, b_])
            r[nom] = float(roc_auc_score((ytr_s[m] == b_).astype(int), Dtr.loc[m, v]))
        r["media_Bajo"] = float(Dtr.loc[ytr_s == 0, v].mean()); r["media_Medio"] = float(Dtr.loc[ytr_s == 1, v].mean())
        r["media_Alto"] = float(Dtr.loc[ytr_s == 2, v].mean())
        r["separacion_Medio_vs_Alto"] = abs(r["auc_Medio_vs_Alto"] - 0.5) * 2
        r["separacion_Bajo_vs_Medio"] = abs(r["auc_Bajo_vs_Medio"] - 0.5) * 2
        filas.append(r)
    tb = pd.DataFrame(filas).sort_values("separacion_Medio_vs_Alto", ascending=False)
    tb.to_csv(os.path.join(out, "ecommerce_B1_variables.csv"), index=False)
    # XGB binario Medio vs Alto
    m_tr = np.isin(ytr, [1, 2]); m_te = np.isin(yte, [1, 2])
    b12 = xgb.XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, tree_method="hist",
                            n_jobs=-1, random_state=SEED).fit(Xtr[m_tr], (ytr[m_tr] == 2).astype(int))
    auc12 = float(roc_auc_score((yte[m_te] == 2).astype(int), b12.predict_proba(Xte[m_te])[:, 1]))
    gain = pd.Series(b12.get_booster().get_score(importance_type="gain")).sort_values(ascending=False)
    res["B1"] = {"tabla_top": tb.head(8)[["variable", "auc_Bajo_vs_Medio", "auc_Medio_vs_Alto",
                                           "media_Bajo", "media_Medio", "media_Alto"]].to_dict("records"),
                 "xgb_Medio_vs_Alto_auc_test": auc12, "xgb_Medio_vs_Alto_gain_top": gain.head(8).to_dict(),
                 "las_4_pedidas": tb[tb.variable.isin(["tasa_rebote", "duracion_promedio_sesion", "dias_envio", "tasa_devoluciones"])]
                                  [["variable", "auc_Bajo_vs_Medio", "auc_Medio_vs_Alto"]].to_dict("records")}
    fig_b1(tb, gain, auc12, F)

    # ---- B2: PCA (5 componentes) y degradacion de Macro-F1
    Mtr, Mva, Mte = (matriz_pca(df[m]) for m in (tr_m, va_m, te_m))
    s2 = StandardScaler().fit(Mtr)
    pca = PCA(n_components=5, random_state=SEED).fit(s2.transform(Mtr))
    Ptr, Pte = pca.transform(s2.transform(Mtr)), pca.transform(s2.transform(Mte))
    ev_r = pca.explained_variance_ratio_
    pd.DataFrame(pca.components_.T, index=VAR_USO, columns=[f"PC{i + 1}" for i in range(5)]).to_csv(
        os.path.join(out, "ecommerce_B2_loadings.csv"))
    lr5 = LogisticRegression(max_iter=a.max_iter, solver="lbfgs", random_state=SEED).fit(Ptr, ytr)
    xg5 = xgb.XGBClassifier(n_estimators=a.n_est, learning_rate=0.05, max_depth=6, tree_method="hist",
                            eval_metric="mlogloss", early_stopping_rounds=50, n_jobs=-1, random_state=SEED)
    xg5.fit(Ptr, ytr, eval_set=[(pca.transform(s2.transform(Mva)), yva)], verbose=False)
    f_lr5 = float(f1_score(yte, lr5.predict(Pte), average="macro"))
    f_xg5 = float(f1_score(yte, xg5.predict(Pte), average="macro"))
    f_lr, f_xg = met["Regresion Logistica"]["macro_f1"], met["XGBoost"]["macro_f1"]
    res["B2"] = {"varianza_por_componente": ev_r.tolist(), "varianza_acumulada_5": float(ev_r.sum()),
                 "macro_f1": {"LR_completo": f_lr, "XGB_completo": f_xg, "LR_5PC": f_lr5, "XGB_5PC": f_xg5},
                 "degradacion_LR": f_lr - f_lr5, "degradacion_XGB": f_xg - f_xg5,
                 "brecha_LR_vs_XGB_completo": f_xg - f_lr, "brecha_LR_vs_XGB_5PC": f_xg5 - f_lr5}
    fig_b2(ev_r, f_lr, f_xg, f_lr5, f_xg5, F)

    # ---- B3: falsos negativos de la clase Alto por canal
    filas = []
    for n in nombres:
        for canal in sorted(set(canal_te)):
            m = (canal_te == canal) & (yte == 2)
            filas.append({"modelo": n, "canal": canal, "reales_alto": int(m.sum()),
                          "falsos_negativos": int((preds[n][m] != 2).sum()),
                          "tasa_fn": float((preds[n][m] != 2).mean()) if m.sum() else np.nan})
    fn = pd.DataFrame(filas)
    fn.to_csv(os.path.join(out, "ecommerce_B3_falsos_negativos.csv"), index=False)
    res["B3"] = fn.to_dict("records")
    fig, ax = plt.subplots(figsize=(11, 5))
    p = fn.pivot(index="canal", columns="modelo", values="tasa_fn") * 100
    p.plot(kind="bar", ax=ax, color=["#4c72b0", "#c44e52", "#55a868"])
    ax.set_ylabel("% de falsos negativos"); ax.tick_params(axis="x", rotation=25)
    ax.set_title("Tasa de falsos negativos en riesgo Alto por canal de adquisicion")
    fig.tight_layout()
    F.guardar(fig, "Tasa de falsos negativos de la clase Riesgo Alto por canal y modelo")

    clf.save_model(os.path.join(out, "ecommerce_xgb.json"))
    model.save(os.path.join(out, "ecommerce_nn.keras"))
    return res


def main(a):
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_parquet(a.data)
    if a.rapido:
        df = df.sample(30_000, random_state=SEED).reset_index(drop=True)
        a.epocas, a.n_est, a.nn_muestra = 4, 60, 30_000
    F = Figuras(os.path.join(a.out, "figuras"), "ecommerce")
    res = {"fase2": fase2(df, F, a.out)}
    res["fase3"] = fase3(df, F, a.out, a)
    res["figuras"] = F.lista
    with open(os.path.join(a.out, "ecommerce_resultados.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False, default=float)
    print("\nListo. Resultados en", a.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/ecommerce_clean.parquet")
    p.add_argument("--out", default="resultados/ecommerce")
    p.add_argument("--epocas", type=int, default=60)
    p.add_argument("--n-est", type=int, default=1000)
    p.add_argument("--max-iter", type=int, default=300)
    p.add_argument("--nn-muestra", type=int, default=1_000_000)
    p.add_argument("--rapido", action="store_true")
    main(p.parse_args())