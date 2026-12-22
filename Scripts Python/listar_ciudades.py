import pandas as pd

ARCHIVO_NODOS = "Datos/procesados/nodos.csv"
ARCHIVO_SALIDA = "Datos/procesados/ciudades_nodos.csv"

df = pd.read_csv(ARCHIVO_NODOS)

columnas = {"country", "city"}
if not columnas.issubset(df.columns):
    raise ValueError(f"Faltan columnas en nodos.csv: {columnas - set(df.columns)}")

df = df.dropna(subset=["country", "city"]).copy()
df["country"] = df["country"].astype(str).str.strip()
df["city"] = df["city"].astype(str).str.strip()

ciudades = (
    df.groupby(["country", "city"])
    .size()
    .reset_index(name="frecuencia")
)

ciudades["_pais"] = ciudades["country"].str.casefold()
ciudades["_ciudad"] = ciudades["city"].str.casefold()

ciudades = (
    ciudades.sort_values(["_pais", "_ciudad"])
    .drop(columns=["_pais", "_ciudad"])
)

ciudades.to_csv(ARCHIVO_SALIDA, index=False, encoding="utf-8-sig")

print(f"CSV generado correctamente: {ARCHIVO_SALIDA}")
print(f"Combinaciones país-ciudad: {len(ciudades)}")