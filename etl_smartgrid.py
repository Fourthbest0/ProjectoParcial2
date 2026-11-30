"""
Fase 1 (ETL) - smart_grid_energy.db
Limpia lecturas y clima, une por zona+hora, deriva la clase de carga y deja un parquet listo.

Clase (no existe en la base, se deriva del consumo_kwh con cuantiles calculados SOLO en train):
    0 Nominal   : consumo <= P70
    1 Elevada   : P70 < consumo <= P95
    2 Critica   : consumo > P95   (Sobrecarga Critica)
El consumo_kwh NO se usa como variable de entrada en los modelos (evita fuga del target).

Uso:
    python etl_smartgrid.py --db smart_grid_energy.db --out data --bucket 1
    (--bucket 1 = TODA la base; --bucket 8 = ~1/8 por lectura_id)
"""
import argparse, json, os, sqlite3
import numpy as np
import pandas as pd

SENTINELS = [-999, -999.0, 999999.9]
INDUSTRIALES = ["Norte_Industrial", "Bajio_Manufactura"]
Q_ELEVADA, Q_CRITICA = 0.70, 0.95


def conectar(path):
    return sqlite3.connect(f"file:{os.path.abspath(path)}?mode=ro&immutable=1", uri=True)


def normalizar_cat(serie, rep, clave):
    s = serie.astype("string").str.strip()
    k = s.str.lower()
    canon = (pd.DataFrame({"k": k, "s": s}).dropna()
             .groupby(["k", "s"]).size().reset_index(name="n")
             .sort_values("n", ascending=False).drop_duplicates("k").set_index("k")["s"].to_dict())
    rep[f"{clave}.mapeo"] = canon
    return k.map(canon)


def invalidar(df, col, cond, rep, nombre, etiqueta):
    m = cond(df[col]) & df[col].notna()
    rep[f"{nombre}.{col}.{etiqueta}"] = int(m.sum())
    df.loc[m, col] = np.nan


def quitar_duplicados(df, llave, rep, nombre):
    n0 = len(df)
    dup = df.duplicated(llave, keep=False).sum()
    exactos = df.duplicated(keep=False).sum()
    df = df.assign(_n=df.isna().sum(axis=1)).sort_values([llave, "_n"])
    df = df.drop_duplicates(llave, keep="first").drop(columns="_n")
    rep[f"{nombre}.filas_antes"] = int(n0)
    rep[f"{nombre}.filas_en_grupos_duplicados"] = int(dup)
    rep[f"{nombre}.filas_exactamente_iguales_en_dup"] = int(exactos)
    rep[f"{nombre}.filas_despues"] = int(len(df))
    return df


def main(a):
    os.makedirs(a.out, exist_ok=True)
    rep = {}
    con = conectar(a.db)
    sub = pd.read_sql("SELECT * FROM subestaciones", con)
    w = f"WHERE lectura_id % {a.bucket} = 0" if a.bucket > 1 else ""
    lec = pd.read_sql(f"SELECT * FROM lecturas_medidores {w}", con)
    cli = pd.read_sql("SELECT * FROM telemetria_clima", con)
    rep["filas_cargadas"] = {"lecturas": len(lec), "clima": len(cli), "subestaciones": len(sub)}

    # ---------- lecturas ----------
    v = pd.to_numeric(lec["voltaje_v"], errors="coerce")
    rep["lecturas.voltaje_v.texto_no_numerico"] = int((lec["voltaje_v"].notna() & v.isna()).sum())
    lec["voltaje_v"] = v
    for c in ["voltaje_v", "corriente_a", "factor_potencia", "consumo_kwh"]:
        m = lec[c].isin(SENTINELS)
        rep[f"lecturas.{c}.centinelas"] = int(m.sum())
        lec.loc[m, c] = np.nan
    for c in ["voltaje_v", "corriente_a", "factor_potencia", "consumo_kwh"]:
        invalidar(lec, c, lambda s: s <= 0, rep, "lecturas", "cero_o_negativo")
    invalidar(lec, "factor_potencia", lambda s: s > 1, rep, "lecturas", "mayor_a_1")
    q1, q3 = lec["consumo_kwh"].quantile([0.25, 0.75])
    fence = float(q3 + 5 * (q3 - q1))
    rep["lecturas.consumo_kwh.valla_5IQR"] = fence
    invalidar(lec, "consumo_kwh", lambda s: s > fence, rep, "lecturas", "outlier_extremo")
    lec = quitar_duplicados(lec, "lectura_id", rep, "lecturas")
    lec = lec.drop(columns="zona")  # la zona verdadera es la de la subestacion
    rep["lecturas.sin_subestacion"] = int((~lec["substation_id"].isin(sub["substation_id"])).sum())
    lec = lec.merge(sub, on="substation_id", how="inner")
    rep["lecturas.sin_consumo_valido_descartadas"] = int(lec["consumo_kwh"].isna().sum())
    lec = lec.dropna(subset=["consumo_kwh"])

    # ---------- clima ----------
    for c in ["temperatura_c", "humedad_pct", "velocidad_viento"]:
        m = cli[c].isin(SENTINELS)
        rep[f"clima.{c}.centinelas"] = int(m.sum())
        cli.loc[m, c] = np.nan
    invalidar(cli, "temperatura_c", lambda s: (s < -30) | (s > 60), rep, "clima", "fuera_de_-30_60")
    invalidar(cli, "humedad_pct", lambda s: (s < 0) | (s > 100), rep, "clima", "fuera_de_0_100")
    invalidar(cli, "velocidad_viento", lambda s: s < 0, rep, "clima", "negativos")
    cli["zona"] = normalizar_cat(cli["zona"], rep, "clima.zona")
    rep["clima.zona_nula_descartadas"] = int(cli["zona"].isna().sum())
    cli = cli.dropna(subset=["zona"])
    cli = quitar_duplicados(cli, "clima_id", rep, "clima")
    rep["clima.zonas_fuera_de_subestaciones"] = sorted(set(cli["zona"]) - set(sub["zona"]))
    ag = cli.groupby(["zona", "hora_idx"], as_index=False).agg(
        temperatura_c=("temperatura_c", "mean"), humedad_pct=("humedad_pct", "mean"),
        velocidad_viento=("velocidad_viento", "mean"))
    df = lec.merge(ag, on=["zona", "hora_idx"], how="left")
    rep["lecturas.sin_clima_en_esa_hora"] = int(df["temperatura_c"].isna().sum())

    # ---------- split temporal 70/15/15 por hora_idx ----------
    h70, h85 = df["hora_idx"].quantile([0.70, 0.85])
    df["split"] = np.where(df["hora_idx"] <= h70, "train", np.where(df["hora_idx"] <= h85, "val", "test"))
    rep["split.corte_hora_idx"] = {"train_hasta": float(h70), "val_hasta": float(h85)}
    tr = df["split"] == "train"

    # ---------- clase derivada (cuantiles de TRAIN) ----------
    p70, p95 = df.loc[tr, "consumo_kwh"].quantile([Q_ELEVADA, Q_CRITICA])
    df["clase"] = np.where(df["consumo_kwh"] <= p70, 0, np.where(df["consumo_kwh"] <= p95, 1, 2))
    rep["clase.umbrales_kwh"] = {"P70_nominal_hasta": float(p70), "P95_elevada_hasta": float(p95)}
    rep["clase.distribucion_total"] = df["clase"].value_counts(normalize=True).sort_index().round(4).to_dict()
    rep["clase.por_split"] = df.groupby("split")["clase"].value_counts(normalize=True).round(4).unstack().to_dict()

    # ---------- features ----------
    df["hora_dia"] = df["hora_idx"] % 24
    df["dia_semana"] = (df["hora_idx"] // 24) % 7
    df["dia_anio"] = (df["hora_idx"] // 24) % 365
    df["hora_sin"] = np.sin(2 * np.pi * df["hora_dia"] / 24)
    df["hora_cos"] = np.cos(2 * np.pi * df["hora_dia"] / 24)
    df["anio_sin"] = np.sin(2 * np.pi * df["dia_anio"] / 365)
    df["anio_cos"] = np.cos(2 * np.pi * df["dia_anio"] / 365)
    df["antes_2005"] = (df["anio_instalacion"] < 2005).astype(int)
    df["es_industrial"] = df["zona"].isin(INDUSTRIALES).astype(int)

    # ---------- nulos: indicador + imputacion (medianas de train) ----------
    glob = ["voltaje_v", "corriente_a", "factor_potencia"]
    porzona = ["temperatura_c", "humedad_pct", "velocidad_viento"]
    rep["nulos_antes_de_imputar"] = {c: int(df[c].isna().sum()) for c in glob + porzona}
    for c in glob + porzona:
        df[f"nulo_{c}"] = df[c].isna().astype(int)
    meds = {}
    for c in glob:
        meds[c] = float(df.loc[tr, c].median())
        df[c] = df[c].fillna(meds[c])
    for c in porzona:
        mz = df.loc[tr].groupby("zona")[c].median()
        meds[c] = mz.to_dict()
        df[c] = df[c].fillna(df["zona"].map(mz)).fillna(float(df.loc[tr, c].median()))
    rep["medianas_train"] = meds
    df["p_kw"] = df["voltaje_v"] * df["corriente_a"] * df["factor_potencia"] / 1000

    keep = ["lectura_id", "substation_id", "zona", "hora_idx", "split", "clase", "consumo_kwh",
            "anio_instalacion", "antes_2005", "capacidad_mw", "es_industrial"] + glob + ["p_kw"] + porzona + [
            "hora_dia", "dia_semana", "dia_anio", "hora_sin", "hora_cos", "anio_sin", "anio_cos"] + [
            f"nulo_{c}" for c in glob + porzona]
    df = df[keep]
    df.to_parquet(os.path.join(a.out, "smartgrid_clean.parquet"), index=False)
    with open(os.path.join(a.out, "smartgrid_etl_reporte.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False, default=str)
    print(json.dumps(rep, indent=2, ensure_ascii=False, default=str))
    print("Filas finales:", len(df), "| columnas:", df.shape[1])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--db", default="bases/smart_grid_energy.db")
    p.add_argument("--out", default="data")
    p.add_argument("--bucket", type=int, default=1)
    main(p.parse_args())