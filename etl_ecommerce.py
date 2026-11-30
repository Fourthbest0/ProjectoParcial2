"""
Fase 1 (ETL) - ecommerce_churn_ltv.db
Limpia usuarios / sesiones / ordenes, agrega por usuario y deja un parquet listo para modelar.

Uso:
    python etl_ecommerce.py --db ecommerce_churn_ltv.db --out data --bucket 1
    (--bucket 1 = TODA la base; --bucket 8 = ~1/8 de los usuarios, consistente en las 3 tablas)
"""
import argparse, json, os, sqlite3
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SENTINELS = [-999, -999.0, 999999.9]


def conectar(path):
    return sqlite3.connect(f"file:{os.path.abspath(path)}?mode=ro&immutable=1", uri=True)


def sentinelas_a_nan(df, cols, rep, nombre):
    for c in cols:
        m = df[c].isin(SENTINELS)
        rep[f"{nombre}.{c}.centinelas"] = int(m.sum())
        df.loc[m, c] = np.nan
    return df


def invalidos_a_nan(df, col, cond, rep, nombre, etiqueta):
    m = cond(df[col]) & df[col].notna()
    rep[f"{nombre}.{col}.{etiqueta}"] = int(m.sum())
    df.loc[m, col] = np.nan
    return df


def normalizar_cat(serie, rep, clave):
    s = serie.astype("string").str.strip()
    k = s.str.lower()
    canon = (pd.DataFrame({"k": k, "s": s}).dropna()
             .groupby(["k", "s"]).size().reset_index(name="n")
             .sort_values("n", ascending=False).drop_duplicates("k").set_index("k")["s"].to_dict())
    rep[f"{clave}.mapeo"] = canon
    return k.map(canon)


def quitar_duplicados(df, llave, rep, nombre):
    n0 = len(df)
    dup = df.duplicated(llave, keep=False)
    exactos = df.duplicated(keep=False).sum()
    df = df.assign(_n=df.isna().sum(axis=1)).sort_values([llave, "_n"])
    df = df.drop_duplicates(llave, keep="first").drop(columns="_n")
    rep[f"{nombre}.filas_antes"] = int(n0)
    rep[f"{nombre}.filas_en_grupos_duplicados"] = int(dup.sum())
    rep[f"{nombre}.filas_exactamente_iguales_en_dup"] = int(exactos)
    rep[f"{nombre}.filas_despues"] = int(len(df))
    return df


def main(a):
    os.makedirs(a.out, exist_ok=True)
    rep = {}
    con = conectar(a.db)
    w = f"WHERE user_id % {a.bucket} = 0" if a.bucket > 1 else ""
    us = pd.read_sql(f"SELECT * FROM usuarios {w}", con)
    se = pd.read_sql(f"SELECT * FROM sesiones_web {w}", con)
    od = pd.read_sql(f"SELECT * FROM ordenes_compra {w}", con)
    rep["filas_cargadas"] = {"usuarios": len(us), "sesiones": len(se), "ordenes": len(od)}

    # ---------- centinelas e invalidos ----------
    us = sentinelas_a_nan(us, ["edad"], rep, "us")
    us = invalidos_a_nan(us, "edad", lambda s: (s < 14) | (s > 100), rep, "us", "fuera_de_14_100")
    se = sentinelas_a_nan(se, ["duracion_seg", "paginas_vistas", "rebote"], rep, "se")
    se = invalidos_a_nan(se, "duracion_seg", lambda s: s < 0, rep, "se", "negativos")
    se = invalidos_a_nan(se, "paginas_vistas", lambda s: s < 0, rep, "se", "negativos")
    od = sentinelas_a_nan(od, ["total_pagado", "dias_envio", "calificacion_estrellas"], rep, "od")
    od = invalidos_a_nan(od, "total_pagado", lambda s: s <= 0, rep, "od", "cero_o_negativo")
    od = invalidos_a_nan(od, "calificacion_estrellas", lambda s: (s < 1) | (s > 5), rep, "od", "fuera_de_1_5")
    od = invalidos_a_nan(od, "dias_envio", lambda s: s < 0, rep, "od", "negativos")

    # ---------- categoricas ----------
    us["canal_adquisicion"] = normalizar_cat(us["canal_adquisicion"], rep, "canal_adquisicion")
    se["dispositivo_os"] = normalizar_cat(se["dispositivo_os"], rep, "dispositivo_os")

    # ---------- duplicados ----------
    us = quitar_duplicados(us, "user_id", rep, "usuarios")
    se = quitar_duplicados(se, "session_id", rep, "sesiones")
    od = quitar_duplicados(od, "order_id", rep, "ordenes")

    rep["sesiones.huerfanas"] = int((~se["user_id"].isin(us["user_id"])).sum())
    rep["ordenes.huerfanas"] = int((~od["user_id"].isin(us["user_id"])).sum())
    rep["target_nulos"] = int(us["riesgo_abandono"].isna().sum())
    us = us.dropna(subset=["riesgo_abandono"])
    us["riesgo_abandono"] = us["riesgo_abandono"].astype(int)

    # ---------- agregacion por usuario ----------
    se["es_movil"] = se["dispositivo_os"].isin(["Android", "iOS"]).astype(float)
    se.loc[se["dispositivo_os"].isna(), "es_movil"] = np.nan
    ag_s = se.groupby("user_id").agg(
        n_sesiones=("session_id", "size"),
        duracion_promedio_sesion=("duracion_seg", "mean"),
        duracion_max_sesion=("duracion_seg", "max"),
        paginas_promedio=("paginas_vistas", "mean"),
        tasa_rebote=("rebote", "mean"),
        pct_sesiones_movil=("es_movil", "mean")).reset_index()
    od["calif_baja"] = (od["calificacion_estrellas"] <= 2).astype(float)
    od.loc[od["calificacion_estrellas"].isna(), "calif_baja"] = np.nan
    ag_o = od.groupby("user_id").agg(
        n_ordenes=("order_id", "size"),
        gasto_total=("total_pagado", "sum"),
        ticket_promedio=("total_pagado", "mean"),
        dias_envio=("dias_envio", "mean"),
        dias_envio_max=("dias_envio", "max"),
        tasa_devoluciones=("devuelto", "mean"),
        calificacion_promedio=("calificacion_estrellas", "mean"),
        pct_calif_baja=("calif_baja", "mean")).reset_index()

    df = us.merge(ag_s, on="user_id", how="left").merge(ag_o, on="user_id", how="left")
    df["sin_sesiones"] = df["n_sesiones"].isna().astype(int)
    df["sin_ordenes"] = df["n_ordenes"].isna().astype(int)
    rep["usuarios_sin_sesiones"] = int(df["sin_sesiones"].sum())
    rep["usuarios_sin_ordenes"] = int(df["sin_ordenes"].sum())
    for c in ["n_sesiones", "n_ordenes"]:
        df[c] = df[c].fillna(0)
    df["gasto_total"] = df["gasto_total"].fillna(0)
    df["canal_adquisicion"] = df["canal_adquisicion"].fillna("Desconocido")
    df["suscripcion_prime"] = df["suscripcion_prime"].fillna(0).astype(int)

    # ---------- split estratificado 70/15/15 (no hay fecha en esta base) ----------
    idx = np.arange(len(df))
    i_tr, i_tmp = train_test_split(idx, test_size=0.30, stratify=df["riesgo_abandono"], random_state=42)
    i_va, i_te = train_test_split(i_tmp, test_size=0.50, stratify=df["riesgo_abandono"].iloc[i_tmp], random_state=42)
    df["split"] = "train"
    df.iloc[i_va, df.columns.get_loc("split")] = "val"
    df.iloc[i_te, df.columns.get_loc("split")] = "test"
    rep["split.filas"] = df["split"].value_counts().to_dict()
    rep["clases_por_split"] = df.groupby("split")["riesgo_abandono"].value_counts(normalize=True).round(4).unstack().to_dict()

    # ---------- indicadores de nulo + imputacion (medianas SOLO de train) ----------
    num = ["edad", "duracion_promedio_sesion", "duracion_max_sesion", "paginas_promedio", "tasa_rebote",
           "pct_sesiones_movil", "ticket_promedio", "dias_envio", "dias_envio_max", "tasa_devoluciones",
           "calificacion_promedio", "pct_calif_baja"]
    rep["nulos_antes_de_imputar"] = {c: int(df[c].isna().sum()) for c in num}
    for c in num:
        df[f"nulo_{c}"] = df[c].isna().astype(int)
    tr = df["split"] == "train"
    meds = {c: float(df.loc[tr, c].median()) for c in num}
    for c in num:
        df[c] = df[c].fillna(meds[c])
    rep["medianas_train"] = meds
    rep["distribucion_target"] = df["riesgo_abandono"].value_counts(normalize=True).round(4).to_dict()

    df.to_parquet(os.path.join(a.out, "ecommerce_clean.parquet"), index=False)
    with open(os.path.join(a.out, "ecommerce_etl_reporte.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False, default=str)
    print(json.dumps(rep, indent=2, ensure_ascii=False, default=str))
    print("Filas finales:", len(df), "| columnas:", df.shape[1])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--db", default="bases/ecommerce_churn_ltv.db")
    p.add_argument("--out", default="data")
    p.add_argument("--bucket", type=int, default=1)
    main(p.parse_args())