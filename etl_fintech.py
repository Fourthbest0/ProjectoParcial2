"""
Fase 1 (ETL) - fintech_fraud.db
Limpia, deduplica, une tablas, crea features y deja un parquet listo para modelar.

Uso:
    python etl_fintech.py --db fintech_fraud.db --out data --bucket 8
    (--bucket 1 usa TODA la base; --bucket 8 usa ~1/8 por tx_id)
"""
import argparse, json, os, sqlite3
import numpy as np
import pandas as pd

SENTINELS = [-999, -999.0, 999999.9]


def conectar(path):
    return sqlite3.connect(f"file:{os.path.abspath(path)}?mode=ro&immutable=1", uri=True)


def sentinelas_a_nan(df, cols, rep, nombre):
    for c in cols:
        n = df[c].isin(SENTINELS).sum()
        rep[f"{nombre}.{c}.centinelas"] = int(n)
        df.loc[df[c].isin(SENTINELS), c] = np.nan
    return df


def normalizar_cat(serie, rep, clave):
    """strip + lower para agrupar; la forma canonica es la variante (sin espacios) mas frecuente.
    Asi no se rompen iOS, POS_Fisico, Banca_Privada, etc."""
    s = serie.astype("string").str.strip()
    k = s.str.lower()
    canon = (pd.DataFrame({"k": k, "s": s}).dropna()
             .groupby(["k", "s"]).size().reset_index(name="n")
             .sort_values("n", ascending=False).drop_duplicates("k").set_index("k")["s"].to_dict())
    rep[f"{clave}.mapeo"] = canon
    return k.map(canon)


def quitar_duplicados(df, llave, rep, nombre):
    n0 = len(df)
    dup_mask = df.duplicated(llave, keep=False)
    # duplicados exactos vs con valores distintos
    exactos = df.duplicated(keep=False).sum()
    df = df.assign(_nulos=df.isna().sum(axis=1)).sort_values([llave, "_nulos"])
    df = df.drop_duplicates(llave, keep="first").drop(columns="_nulos")
    rep[f"{nombre}.filas_antes"] = int(n0)
    rep[f"{nombre}.filas_en_grupos_duplicados"] = int(dup_mask.sum())
    rep[f"{nombre}.filas_exactamente_iguales_en_dup"] = int(exactos)
    rep[f"{nombre}.filas_despues"] = int(len(df))
    return df


def main(a):
    os.makedirs(a.out, exist_ok=True)
    rep = {}
    con = conectar(a.db)

    where = f"WHERE tx_id % {a.bucket} = 0" if a.bucket > 1 else ""
    tx = pd.read_sql(f"SELECT * FROM transacciones {where}", con)
    cl = pd.read_sql("SELECT * FROM clientes", con)
    co = pd.read_sql("SELECT * FROM comercios", con)
    rep["transacciones.filas_cargadas"] = int(len(tx))

    # ---------- centinelas ----------
    tx = sentinelas_a_nan(tx, ["monto", "intentos_pin"], rep, "tx")
    cl = sentinelas_a_nan(cl, ["edad", "ingreso_anual", "score_buro", "antiguedad_meses"], rep, "cl")
    co = sentinelas_a_nan(co, ["riesgo_historico"], rep, "co")

    # monto <= 0 despues de quitar centinelas: no es un monto valido de compra
    inval = (tx["monto"] <= 0)
    rep["tx.monto_cero_o_negativo_real"] = int(inval.sum())
    tx.loc[inval, "monto"] = np.nan

    # ---------- categoricas ----------
    tx["moneda"] = normalizar_cat(tx["moneda"], rep, "moneda")
    tx["dispositivo"] = normalizar_cat(tx["dispositivo"], rep, "dispositivo")
    cl["segmento"] = normalizar_cat(cl["segmento"], rep, "segmento")
    co["categoria_mcc"] = normalizar_cat(co["categoria_mcc"], rep, "categoria_mcc")
    co["pais"] = normalizar_cat(co["pais"], rep, "pais")

    # ---------- duplicados ----------
    tx = quitar_duplicados(tx, "tx_id", rep, "transacciones")
    cl = quitar_duplicados(cl, "client_id", rep, "clientes")
    co = quitar_duplicados(co, "merchant_id", rep, "comercios")

    # ---------- timestamp ----------
    tx["timestamp"] = pd.to_datetime(tx["timestamp"], errors="coerce")
    rep["tx.timestamp_invalido"] = int(tx["timestamp"].isna().sum())
    tx = tx.dropna(subset=["timestamp", "is_fraud"])
    tx["is_fraud"] = tx["is_fraud"].astype(int)

    # ---------- huerfanos y join ----------
    rep["tx.huerfanos_cliente"] = int((~tx["client_id"].isin(cl["client_id"])).sum())
    rep["tx.huerfanos_comercio"] = int((~tx["merchant_id"].isin(co["merchant_id"])).sum())
    df = (tx.merge(cl, on="client_id", how="left")
            .merge(co, on="merchant_id", how="left", suffixes=("", "_comercio")))

    # ---------- features ----------
    ts = df["timestamp"]
    df["hora"] = ts.dt.hour
    df["dia_semana"] = ts.dt.dayofweek
    df["mes"] = ts.dt.month
    df["es_madrugada"] = df["hora"].between(0, 5).astype(int)
    df["es_fin_semana"] = (df["dia_semana"] >= 5).astype(int)
    df["hora_sin"] = np.sin(2 * np.pi * df["hora"] / 24)
    df["hora_cos"] = np.cos(2 * np.pi * df["hora"] / 24)
    df["monto_log"] = np.log1p(df["monto"])
    df["pais_extranjero"] = ((df["pais"].notna()) & (df["pais"] != "MX")).astype(int)
    df["monto_sobre_ingreso"] = df["monto"] / (df["ingreso_anual"] / 12)

    # ---------- split temporal 70/15/15 (por fecha, no aleatorio) ----------
    q70, q85 = df["timestamp"].quantile([0.70, 0.85])
    df["split"] = np.where(df["timestamp"] <= q70, "train",
                   np.where(df["timestamp"] <= q85, "val", "test"))
    rep["split.corte_train"] = str(q70)
    rep["split.corte_val"] = str(q85)
    rep["split.fraude_por_split"] = df.groupby("split")["is_fraud"].mean().round(4).to_dict()
    rep["split.filas_por_split"] = df["split"].value_counts().to_dict()

    # ---------- indicadores de nulo + imputacion (medianas SOLO de train) ----------
    num = ["monto", "monto_log", "monto_sobre_ingreso", "intentos_pin", "edad", "ingreso_anual",
           "score_buro", "antiguedad_meses", "riesgo_historico"]
    cat = ["moneda", "dispositivo", "segmento", "categoria_mcc", "pais"]
    rep["nulos_antes_de_imputar"] = {c: int(df[c].isna().sum()) for c in num + cat}
    for c in num + cat:
        df[f"nulo_{c}"] = df[c].isna().astype(int)
    tr = df["split"] == "train"
    meds = {}
    for c in num:
        meds[c] = float(df.loc[tr, c].median())
        df[c] = df[c].fillna(meds[c])
    for c in cat:
        df[c] = df[c].fillna("Desconocido")
    rep["medianas_train"] = meds

    # fraude real vs nulos (por si los nulos son informativos)
    rep["tasa_fraude_global"] = float(df["is_fraud"].mean())

    keep = ["tx_id", "timestamp", "split", "is_fraud"] + num + cat + [
        "hora", "dia_semana", "mes", "es_madrugada", "es_fin_semana",
        "hora_sin", "hora_cos", "pais_extranjero"] + [f"nulo_{c}" for c in num + cat]
    df = df[keep]
    df.to_parquet(os.path.join(a.out, "fintech_clean.parquet"), index=False)
    with open(os.path.join(a.out, "fintech_etl_reporte.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False, default=str)
    print(json.dumps(rep, indent=2, ensure_ascii=False, default=str))
    print("Filas finales:", len(df), "| columnas:", df.shape[1])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--db", default="bases/fintech_fraud.db")
    p.add_argument("--out", default="data")
    p.add_argument("--bucket", type=int, default=1)
    main(p.parse_args())