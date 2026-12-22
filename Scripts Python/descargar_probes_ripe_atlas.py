#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Descarga de la API de RIPE Atlas los metadatos (país y coordenadas) de las sondas usadas
y los guarda en probes.json dentro de ./ripe_atlas_piloto/.

Une la lista de IDs de abajo con los prb_id que encuentre en los JSON de medición.
Los IDs son los mismos utilizados para realizar las medidas diarias de la primera semana.
Sin dependencias externas. Requiere conexión a internet.
"""
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

IDS = [
    51130, 10982, 31228, 2062, 3450, 32120, 16785, 55748, 14294, 31879,
    10727, 51301, 60144, 55343, 17441, 11059, 13610, 26143, 52501, 13428,
    12199, 11173, 64863, 30485, 7492, 7171, 1011076, 1008427, 1016512, 1015270,
    1016623, 1004488, 1013793, 1016998, 1010647, 1014670, 1005041, 1006892, 1012579, 1012992,
    1011890, 1009456, 1012438, 1015217, 1010067, 1012215, 1010986, 1008022, 1013928, 1008487,
]

API = "https://atlas.ripe.net/api/v2/probes/"
CHUNK = 50

folder = Path(__file__).resolve().parent / "ripe_atlas_piloto"
folder = folder.resolve()
out_path = folder / "probes.json"


def ids_from_measurements():
    found = set()
    for p in folder.glob("RIPE-Atlas-measurement-*.json"):
        txt = p.read_text(encoding="utf-8").strip()
        if not txt:
            continue
        try:
            data = json.loads(txt)
            recs = data if isinstance(data, list) else [data]
        except json.JSONDecodeError:
            recs = [json.loads(l) for l in txt.splitlines() if l.strip()]
        found.update(int(r["prb_id"]) for r in recs if "prb_id" in r)
    return found


def fetch(url):
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "tfm-landmarks/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)


def main():
    if not folder.is_dir():
        sys.exit(f"No existe la carpeta: {folder}")
    ids = sorted(set(IDS) | ids_from_measurements())
    print(f"{len(ids)} sondas a consultar")

    results = []
    for i in range(0, len(ids), CHUNK):
        chunk = ids[i:i + CHUNK]
        url = f"{API}?id__in={','.join(map(str, chunk))}&page_size=100"
        while url:
            try:
                page = fetch(url)
            except urllib.error.URLError as e:
                sys.exit(f"Error consultando la API: {e}")
            results.extend(page.get("results", []))
            url = page.get("next")

    out_path.write_text(json.dumps({"results": results}, indent=1, ensure_ascii=False), encoding="utf-8")

    got = {r["id"] for r in results}
    no_geo = [r["id"] for r in results if not (r.get("geometry") or {}).get("coordinates")]
    print(f"Guardado {out_path} con {len(results)} sondas")
    if set(ids) - got:
        print("Sin respuesta de la API:", sorted(set(ids) - got))
    if no_geo:
        print("Sin coordenadas (se ignorarán en el test geográfico):", sorted(no_geo))


if __name__ == "__main__":
    main()