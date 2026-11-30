"""
Fases 2 y 3 - smart_grid_energy
  Fase 2: caracterizacion de variables (figuras numeradas)
  Fase 3: Regresion Logistica, XGBoost y Red Neuronal (3 clases) + preguntas C1, C2, C3

Uso:
    python run_smartgrid.py            # corrida completa
    python run_smartgrid.py --rapido   # prueba chica
Requiere haber corrido antes etl_smartgrid.py (genera data/smartgrid_clean.parquet)
"""
import argparse, json, math, os, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score, recall_score, precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

SEED = 42
NOMBRES = {0: "Nominal", 1: "Elevada", 2: "Critica"}
FISICAS = ["voltaje_v", "corriente_a", "factor_potencia", "temperatura_c"]
# consumo_kwh define la clase: NO entra como variable de entrada
EXCLUIR = ["lectura_id", "substation_id", "hora_idx", "split", "clase", "consumo_kwh", "antes_2005"]
plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3})
COL = ["#55a868", "#dd8452", "#c44e52"]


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


def resumen(y, pred):
    return {"macro_f1": float(f1_score(y, pred, average="macro")), "accuracy": float(accuracy_score(y, pred)),
            "recall_por_clase": {NOMBRES[i]: float(v) for i, v in enumerate(recall_score(y, pred, average=None, labels=[0, 1, 2], zero_division=0))},
            "precision_por_clase": {NOMBRES[i]: float(v) for i, v in enumerate(precision_score(y, pred, average=None, labels=[0, 1, 2], zero_division=0))}}


def z_dos_proporciones(x1, n1, x2, n2):
    p1, p2, p = x1 / n1, x2 / n2, (x1 + x2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    z = (p1 - p2) / se if se > 0 else 0.0
    return float(z), float(math.erfc(abs(z) / math.sqrt(2)))


# ------------------------------------------------------------------ FASE 2
def fase2(df, F, out):
    print("FASE 2 - caracterizacion")
    df.drop(columns=["lectura_id", "substation_id", "split"]).describe(include="all").T.to_csv(
        os.path.join(out, "smartgrid_descriptivo.csv"))
    m = df.sample(min(len(df), 400_000), random_state=SEED)
    umb = df.groupby("clase")["consumo_kwh"].min()

    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    vc = df["clase"].value_counts().sort_index()
    ax[0, 0].bar([NOMBRES[i] for i in vc.index], vc.values, color=COL)
    for i, v in enumerate(vc.values):
        ax[0, 0].text(i, v * 1.01, f"{v / len(df):.1%}", ha="center")
    ax[0, 0].set_ylim(0, vc.max() * 1.15); ax[0, 0].set_title("(a) Distribucion de clases derivadas")
    ax[0, 1].hist(m["consumo_kwh"], bins=80, color="#4c72b0")
    for k in (1, 2):
        ax[0, 1].axvline(umb[k], color="red", ls="--")
    ax[0, 1].set_title("(b) consumo_kwh (lineas = P70 y P95 de train)")
    h = df.groupby("hora_dia")["clase"].apply(lambda s: (s == 2).mean() * 100)
    ax[1, 0].plot(h.index, h.values, marker="o", color="#c44e52")
    ax[1, 0].set_title("(c) % de eventos criticos por hora del dia"); ax[1, 0].set_xlabel("hora")
    bins = pd.cut(df["temperatura_c"], [-30, 10, 15, 20, 25, 30, 35, 60])
    t = df.groupby(bins, observed=True)["clase"].apply(lambda s: (s == 2).mean() * 100)
    ax[1, 1].bar([str(i) for i in t.index], t.values, color="#dd8452")
    ax[1, 1].tick_params(axis="x", rotation=30); ax[1, 1].set_title("(d) % de criticos por rango de temperatura")
    fig.tight_layout()
    F.guardar(fig, "Distribucion de clases, consumo, criticos por hora y por temperatura")

    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    z = df.groupby("zona")["clase"].apply(lambda s: (s == 2).mean() * 100).sort_values()
    ax[0, 0].barh(z.index, z.values, color="#8172b2"); ax[0, 0].set_title("(a) % de criticos por zona")
    a2 = df.groupby("antes_2005")["clase"].apply(lambda s: (s == 2).mean() * 100)
    ax[0, 1].bar(["Desde 2005", "Antes de 2005"], [a2.get(0, np.nan), a2.get(1, np.nan)], color="#8172b2")
    ax[0, 1].set_title("(b) % de criticos segun anio de instalacion")
    for a_, v, t_ in [(ax[1, 0], "corriente_a", "(c) corriente_a por clase"), (ax[1, 1], "factor_potencia", "(d) factor_potencia por clase")]:
        a_.boxplot([m.loc[m.clase == c, v] for c in (0, 1, 2)], showfliers=False)
        a_.set_xticklabels(NOMBRES.values()); a_.set_title(t_)
    fig.tight_layout()
    F.guardar(fig, "Criticos por zona y antiguedad, corriente y factor de potencia por clase")

    cc = ["voltaje_v", "corriente_a", "factor_potencia", "temperatura_c", "humedad_pct", "velocidad_viento",
          "p_kw", "capacidad_mw", "anio_instalacion", "consumo_kwh", "clase"]
    c = m[cc].corr()
    fig, ax = plt.subplots(figsize=(9.5, 8))
    im = ax.imshow(c, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cc))); ax.set_xticklabels(cc, rotation=60, ha="right")
    ax.set_yticks(range(len(cc))); ax.set_yticklabels(cc); ax.grid(False)
    for i in range(len(cc)):
        for j in range(len(cc)):
            ax.text(j, i, f"{c.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im); ax.set_title("Matriz de correlacion (el consumo se muestra solo para caracterizar)")
    fig.tight_layout()
    F.guardar(fig, "Matriz de correlacion de variables fisicas, climaticas y de infraestructura")
    return {"corr_con_clase": c["clase"].drop("clase").round(4).to_dict(),
            "pct_critico_antes_2005": float(a2.get(1, np.nan)), "pct_critico_desde_2005": float(a2.get(0, np.nan))}


# ------------------------------------------------------------------ FASE 3
def fase3(df, F, out, a):
    print("FASE 3 - modelos")
    res = {}
    tr_m, va_m, te_m = (df["split"] == s for s in ["train", "val", "test"])
    y = df["clase"].values
    X = pd.get_dummies(df.drop(columns=EXCLUIR), columns=["zona"], dtype=np.float32).astype(np.float32)
    cols = list(X.columns)
    Xtr, Xva, Xte = X[tr_m], X[va_m], X[te_m]
    ytr, yva, yte = y[tr_m], y[va_m], y[te_m]
    sc = StandardScaler().fit(Xtr)
    Str, Sva, Ste = (sc.transform(m).astype(np.float32) for m in (Xtr, Xva, Xte))
    dte = df[te_m].reset_index(drop=True)
    res["filas"] = {"train": int(len(ytr)), "val": int(len(yva)), "test": int(len(yte)), "features": len(cols)}
    preds, met = {}, {}

    t0 = time.time()
    lr = LogisticRegression(max_iter=a.max_iter, solver="lbfgs", random_state=SEED).fit(Str, ytr)
    preds["Regresion Logistica"] = lr.predict(Ste)
    res["lr"] = {"max_iter": a.max_iter, "iteraciones_usadas": int(lr.n_iter_[0]),
                 "convergio": bool(lr.n_iter_[0] < a.max_iter), "seg": round(time.time() - t0, 1)}
    print("  LR lista", res["lr"])

    t0 = time.time()
    clf = xgb.XGBClassifier(n_estimators=a.n_est, learning_rate=0.05, max_depth=6, subsample=0.8,
                            colsample_bytree=0.8, tree_method="hist", eval_metric="mlogloss",
                            early_stopping_rounds=50, n_jobs=-1, random_state=SEED)
    clf.fit(Xtr, ytr, eval_set=[(Xtr, ytr), (Xva, yva)], verbose=False)
    best_it = int(clf.best_iteration) + 1
    preds["XGBoost"] = clf.predict(Xte)
    ev = clf.evals_result()
    res["xgb"] = {"techo_arboles": a.n_est, "learning_rate": 0.05, "arboles_optimos": best_it, "seg": round(time.time() - t0, 1)}
    print("  XGB listo", res["xgb"])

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
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    class Mejor(tf.keras.callbacks.Callback):
        b, w = np.inf, None
        def on_epoch_end(self, epoch, logs=None):
            if logs["val_loss"] < self.b:
                self.b, self.w = logs["val_loss"], self.model.get_weights()

    mejor = Mejor()
    t0 = time.time()
    h = model.fit(Str[idx], ytr[idx], validation_data=(Sva, yva), epochs=a.epocas, batch_size=1024, verbose=2,
                  callbacks=[mejor, tf.keras.callbacks.CSVLogger(os.path.join(out, "smartgrid_nn_historial.csv"))])
    tl, vl = h.history["loss"], h.history["val_loss"]
    best_ep, div_ep = epoca_sobreajuste(tl, vl)
    model.set_weights(mejor.w)
    preds["Red Neuronal"] = model.predict(Ste, batch_size=8192, verbose=0).argmax(axis=1)
    res["nn"] = {"epocas_entrenadas": a.epocas, "filas_train_usadas": int(len(idx)), "epoca_val_loss_minima": best_ep,
                 "epoca_divergencia_sostenida": div_ep, "seg": round(time.time() - t0, 1)}
    print("  NN lista", res["nn"])

    nombres = list(preds)
    for n in nombres:
        met[n] = resumen(yte, preds[n])
    res["metricas_test"] = met

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    for a_, n in zip(ax, nombres):
        cm = confusion_matrix(yte, preds[n], labels=[0, 1, 2], normalize="true") * 100
        a_.imshow(cm, cmap="Blues", vmin=0, vmax=100); a_.grid(False)
        for i in range(3):
            for j in range(3):
                a_.text(j, i, f"{cm[i, j]:.0f}%", ha="center", va="center")
        a_.set_xticks(range(3)); a_.set_yticks(range(3))
        a_.set_xticklabels(NOMBRES.values()); a_.set_yticklabels(NOMBRES.values())
        a_.set_xlabel("Predicho"); a_.set_ylabel("Real"); a_.set_title(f"{n}\nMacro-F1={met[n]['macro_f1']:.3f}")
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

    # ---- C1: sobrecarga critica con temperatura > 30 C en zonas industriales (test, sin temperatura imputada)
    real_t = (dte["nulo_temperatura_c"] == 0)
    escenarios = {"Todo el test": np.ones(len(dte), bool),
                  "Temp > 30 C (cualquier zona)": ((dte["temperatura_c"] > 30) & real_t).values,
                  "Zonas industriales (cualquier temp)": (dte["es_industrial"] == 1).values,
                  "Industriales y temp > 30 C": ((dte["temperatura_c"] > 30) & real_t & (dte["es_industrial"] == 1)).values}
    c1 = []
    for esc, m in escenarios.items():
        for n in nombres:
            yy, pp = yte[m], preds[n][m]
            tp = int(((pp == 2) & (yy == 2)).sum()); fp = int(((pp == 2) & (yy != 2)).sum()); fn = int(((pp != 2) & (yy == 2)).sum())
            c1.append({"escenario": esc, "modelo": n, "filas": int(m.sum()), "criticos_reales": int((yy == 2).sum()),
                       "tp": tp, "fp": fp, "fn": fn, "recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1)})
    pd.DataFrame(c1).to_csv(os.path.join(out, "smartgrid_C1_critica.csv"), index=False)
    res["C1"] = c1
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    d1 = pd.DataFrame(c1)
    for a_, met_, t_ in [(ax[0], "recall", "(a) Recall de Sobrecarga Critica"), (ax[1], "precision", "(b) Precision de Sobrecarga Critica")]:
        p = d1.pivot(index="escenario", columns="modelo", values=met_).loc[list(escenarios)] * 100
        p.plot(kind="bar", ax=a_, color=["#4c72b0", "#c44e52", "#55a868"]); a_.set_title(t_); a_.set_ylabel("%")
        a_.tick_params(axis="x", rotation=20); a_.set_xlabel("")
    fig.tight_layout()
    F.guardar(fig, "Recall y precision de la clase Sobrecarga Critica por escenario y modelo")

    # ---- C2: PCA fisico
    ok = (df[[f"nulo_{c}" for c in FISICAS]].sum(axis=1) == 0)
    Ptr = df.loc[tr_m & ok, FISICAS]; Pte = df.loc[te_m & ok, FISICAS]; yp = df.loc[te_m & ok, "clase"].values
    s2 = StandardScaler().fit(Ptr)
    pca = PCA(n_components=4, random_state=SEED).fit(s2.transform(Ptr))
    sco = pca.transform(s2.transform(Pte))
    load = pd.DataFrame(pca.components_.T, index=FISICAS, columns=[f"PC{i + 1}" for i in range(4)])
    load.to_csv(os.path.join(out, "smartgrid_C2_loadings.csv"))
    aucs = {}
    for i in range(4):
        m01 = np.isin(yp, [0, 1]); m02 = np.isin(yp, [0, 2])
        aucs[f"PC{i + 1}"] = {"auc_Nominal_vs_Elevada": float(roc_auc_score(yp[m01] == 1, sco[m01, i])),
                              "auc_Nominal_vs_Critica": float(roc_auc_score(yp[m02] == 2, sco[m02, i]))}
    res["C2"] = {"varianza_por_componente": pca.explained_variance_ratio_.tolist(),
                 "loadings": load.round(4).to_dict(), "auc_por_componente": aucs}
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    load[["PC1", "PC2"]].plot(kind="bar", ax=ax[0], color=["#4c72b0", "#dd8452"]); ax[0].set_title("(a) Cargas (loadings) de PC1 y PC2")
    ax[0].tick_params(axis="x", rotation=20)
    ax[1].bar(range(1, 5), pca.explained_variance_ratio_ * 100, color="#8172b2"); ax[1].set_xticks(range(1, 5))
    ax[1].set_xlabel("Componente"); ax[1].set_ylabel("% varianza"); ax[1].set_title("(b) Varianza explicada")
    rs = np.random.RandomState(SEED).choice(len(sco), min(6000, len(sco)), replace=False)
    for c in (0, 1, 2):
        mm = yp[rs] == c
        ax[2].scatter(sco[rs][mm, 0], sco[rs][mm, 1], s=4, alpha=0.4, color=COL[c], label=NOMBRES[c])
    ax[2].legend(markerscale=3); ax[2].set_xlabel("PC1"); ax[2].set_ylabel("PC2"); ax[2].set_title("(c) Espacio PC1-PC2 por clase")
    fig.tight_layout()
    F.guardar(fig, "PCA fisico: cargas, varianza explicada y proyeccion por clase")

    # ---- C3: infraestructura antes de 2005
    c3 = {"eventos_criticos_total": {}, "error_clasificacion_test": {}}
    for nom, v in [("Antes de 2005", 1), ("Desde 2005", 0)]:
        mt = df["antes_2005"] == v
        c3["eventos_criticos_total"][nom] = {"n": int(mt.sum()), "criticos": int((df.loc[mt, "clase"] == 2).sum()),
                                            "tasa": float((df.loc[mt, "clase"] == 2).mean())}
        mte = (dte["antes_2005"] == v).values
        c3["error_clasificacion_test"][nom] = {"n": int(mte.sum())}
        for n in nombres:
            err = int((preds[n][mte] != yte[mte]).sum())
            c3["error_clasificacion_test"][nom][n] = {"errores": err, "tasa_error": err / max(mte.sum(), 1)}
    a_, b_ = c3["eventos_criticos_total"]["Antes de 2005"], c3["eventos_criticos_total"]["Desde 2005"]
    c3["z_criticos"], c3["p_criticos"] = z_dos_proporciones(a_["criticos"], a_["n"], b_["criticos"], b_["n"])
    c3["z_error"], c3["p_error"] = {}, {}
    for n in nombres:
        ea, eb = c3["error_clasificacion_test"]["Antes de 2005"], c3["error_clasificacion_test"]["Desde 2005"]
        c3["z_error"][n], c3["p_error"][n] = z_dos_proporciones(ea[n]["errores"], ea["n"], eb[n]["errores"], eb["n"])
    res["C3"] = c3
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].bar(["Antes de 2005", "Desde 2005"], [a_["tasa"] * 100, b_["tasa"] * 100], color=["#c44e52", "#4c72b0"])
    ax[0].set_ylabel("% de lecturas criticas"); ax[0].set_title("(a) Frecuencia de eventos criticos")
    pe = pd.DataFrame({k: {n: v[n]["tasa_error"] * 100 for n in nombres} for k, v in c3["error_clasificacion_test"].items()})
    pe.T.plot(kind="bar", ax=ax[1], color=["#4c72b0", "#c44e52", "#55a868"]); ax[1].tick_params(axis="x", rotation=0)
    ax[1].set_ylabel("% de error de clasificacion"); ax[1].set_title("(b) Error de clasificacion en test")
    fig.tight_layout()
    F.guardar(fig, "Eventos criticos y error de clasificacion segun antiguedad de la subestacion")

    clf.save_model(os.path.join(out, "smartgrid_xgb.json"))
    model.save(os.path.join(out, "smartgrid_nn.keras"))
    return res


def main(a):
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_parquet(a.data)
    if a.rapido:
        df = df.sample(60_000, random_state=SEED).reset_index(drop=True)
        a.epocas, a.n_est, a.nn_muestra = 4, 60, 40_000
    F = Figuras(os.path.join(a.out, "figuras"), "smartgrid")
    res = {"fase2": fase2(df, F, a.out)}
    res["fase3"] = fase3(df, F, a.out, a)
    res["figuras"] = F.lista
    with open(os.path.join(a.out, "smartgrid_resultados.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False, default=float)
    print("\nListo. Resultados en", a.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/smartgrid_clean.parquet")
    p.add_argument("--out", default="resultados/smartgrid")
    p.add_argument("--epocas", type=int, default=60)
    p.add_argument("--n-est", type=int, default=1000)
    p.add_argument("--max-iter", type=int, default=300)
    p.add_argument("--nn-muestra", type=int, default=1_000_000)
    p.add_argument("--rapido", action="store_true")
    main(p.parse_args())