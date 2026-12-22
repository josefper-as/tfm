#!/usr/bin/env python3
"""
Busca mediciones ping de RIPE Atlas y probes con resultados válidos.

Filtros de mediciones:
- Familia IP (IPv4 o IPv6)
- type=ping
- status=4 (stopped)
- start_time__gte convertido desde una fecha introducida por el usuario
- ordenadas por stop_time descendente

Para cada medición candidata, consulta resultados y conserva los probes que
tengan al menos un resultado con RTT válido. La búsqueda se limita a entre
3 y 10 mediciones candidatas, configurable por el usuario.

Requisito:
    python -m pip install requests
"""

from __future__ import annotations

from datetime import datetime, date, time, timedelta, timezone
from typing import Any
import sys
import requests

BASE_URL = "https://atlas.ripe.net/api/v2"
TIMEOUT = 30
PAGE_SIZE = 100


def date_to_unix_utc(date_text: str) -> int:
    """Convierte YYYY-MM-DD a Unix timestamp a las 00:00:00 UTC."""
    try:
        parsed = date.fromisoformat(date_text)
    except ValueError as exc:
        raise ValueError("La fecha debe tener formato YYYY-MM-DD, por ejemplo 2026-01-01.") from exc
    dt = datetime.combine(parsed, time.min, tzinfo=timezone.utc)
    return int(dt.timestamp())


def get_json(session: requests.Session, url: str, params: dict | None = None) -> Any:
    response = session.get(url, params=params, timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


def valid_rtt_result(result: dict) -> bool:
    """True si el registro contiene al menos una respuesta ICMP válida."""
    try:
        if int(result.get("rcvd", 0)) <= 0:
            return False
    except (TypeError, ValueError):
        return False

    avg = result.get("avg")
    try:
        if avg is not None and float(avg) >= 0:
            return True
    except (TypeError, ValueError):
        pass

    # Algunos registros podrían no incluir avg, pero sí RTT individuales.
    for item in result.get("result", []) or []:
        try:
            if item.get("rtt") is not None and float(item["rtt"]) >= 0:
                return True
        except (AttributeError, TypeError, ValueError):
            continue
    return False


def fetch_measurement_results(
    session: requests.Session,
    measurement_id: int,
    af: int,
    start_unix: int,
) -> tuple[list[dict], set[int]]:
    """
    Descarga resultados de la medición, filtra por familia y fecha, y devuelve
    registros válidos y los IDs de probes que los produjeron.
    """
    url = f"{BASE_URL}/measurements/{measurement_id}/results/"
    params = {"page_size": 500}
    data = get_json(session, url, params=params)

    # La API suele devolver una lista JSON para el endpoint de resultados.
    # Se admiten también respuestas paginadas si la forma de la respuesta cambia.
    if isinstance(data, list):
        records = data
    elif isinstance(data, dict):
        records = data.get("results", [])
    else:
        records = []

    valid_records: list[dict] = []
    probe_ids: set[int] = set()

    for row in records:
        try:
            row_af = int(row.get("af", af))
            timestamp = int(row.get("timestamp", 0))
            probe_id = int(row.get("prb_id"))
        except (TypeError, ValueError):
            continue

        if row_af != af or timestamp < start_unix:
            continue
        if not valid_rtt_result(row):
            continue

        valid_records.append(row)
        probe_ids.add(probe_id)

    return valid_records, probe_ids


def main() -> int:
    print("Buscador de mediciones y probes de RIPE Atlas\n")

    af_text = input("Familia IP (4 para IPv4, 6 para IPv6) [4]: ").strip() or "4"
    if af_text not in {"4", "6"}:
        print("Error: la familia IP debe ser 4 o 6.")
        return 2
    af = int(af_text)

    date_text = (date.today() - timedelta(days=3)).isoformat()
    try:
        start_unix = date_to_unix_utc(date_text)
    except ValueError as exc:
        print(f"Error: {exc}")
        return 2

    count_text = input("Número de mediciones a devolver (entre 3 y 10) [3]: ").strip() or "3"
    try:
        wanted = int(count_text)
    except ValueError:
        print("Error: introduce un número entero entre 3 y 10.")
        return 2
    if not 3 <= wanted <= 10:
        print("Error: el número debe estar entre 3 y 10.")
        return 2

    print(f"\nFecha convertida a Unix UTC: {start_unix}")
    print(f"Buscando hasta {wanted} mediciones IPv{af}...\n")

    session = requests.Session()
    session.headers.update({"User-Agent": "ripe-atlas-pilot-selector/1.0"})

    query_params = {
        "af": af,
        "type": "ping",
        "status": 4,
        "start_time__gte": start_unix,
        # "sort": "-stop_time",
        "sort": "probes_requested",
        "page_size": PAGE_SIZE,
    }

    try:
        data = get_json(session, f"{BASE_URL}/measurements/", query_params)
    except requests.RequestException as exc:
        print(f"No se pudo consultar la API de RIPE Atlas: {exc}")
        return 1

    candidates = data.get("results", []) if isinstance(data, dict) else data
    if not candidates:
        print("La API no devolvió mediciones con esos filtros.")
        print("Pruebe una fecha anterior o revisa los filtros en RIPE Atlas.")
        return 0

    selected = []
    seen_ids = set()

    for measurement in candidates:
        if len(selected) >= wanted:
            break
        try:
            measurement_id = int(measurement["id"])
        except (KeyError, TypeError, ValueError):
            continue
        if measurement_id in seen_ids:
            continue
        seen_ids.add(measurement_id)

        try:
            rows, probes = fetch_measurement_results(
                session, measurement_id, af, start_unix
            )
        except requests.RequestException as exc:
            print(f"Aviso: no se pudieron leer resultados de {measurement_id}: {exc}")
            continue

        # No considerar válida una medición que no tenga resultados recientes
        # y con RTT válido, aunque aparezca en la lista de metadatos.
        if not rows or not probes:
            continue

        selected.append({
            "id": measurement_id,
            "target": measurement.get("target") or measurement.get("target_ip") or "",
            "start_time": measurement.get("start_time"),
            "stop_time": measurement.get("stop_time"),
            "participant_count": measurement.get("participant_count"),
            "valid_rows": len(rows),
            "probe_ids": sorted(probes),
        })

    if not selected:
        print("Se encontraron mediciones candidatas, pero ninguna produjo resultados")
        print("con RTT válido dentro del intervalo solicitado.")
        print("Prueba una fecha más antigua o una familia IP distinta.")
        return 0

    print(f"Mediciones válidas encontradas: {len(selected)}\n")
    all_probe_ids: set[int] = set()

    for index, item in enumerate(selected, start=1):
        all_probe_ids.update(item["probe_ids"])
        start_str = unix_to_text(item["start_time"])
        stop_str = unix_to_text(item["stop_time"])
        print(f"{index}. ID de medición: {item['id']}")
        print(f"   Destino: {item['target'] or '(no indicado)'}")
        print(f"   Inicio: {start_str}")
        print(f"   Fin:    {stop_str}")
        print(f"   Filas con RTT válido desde la fecha elegida: {item['valid_rows']}")
        print(f"   Probes ({len(item['probe_ids'])}): {', '.join(map(str, item['probe_ids']))}")
        print()

    print("IDs de medición para copiar al script:")
    print(", ".join(str(item["id"]) for item in selected))
    print("\nIDs de probes distintos encontrados en esas mediciones:")
    print(", ".join(map(str, sorted(all_probe_ids))))
    print(
        "\nNota: el límite 3-10 se aplica al número de mediciones devueltas. "
        "El número de probes puede ser mayor; se listan todos los que tienen "
        "al menos un RTT válido en los resultados examinados."
    )
    print(
        "La fecha se aplica a start_time__gte al buscar mediciones y también "
        "al timestamp de los resultados para evitar seleccionar mediciones "
        "sin resultados dentro del periodo."
    )
    return 0


def unix_to_text(value: Any) -> str:
    try:
        return datetime.fromtimestamp(int(value), tz=timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        )
    except (TypeError, ValueError, OSError, OverflowError):
        return "desconocido"

if __name__ == "__main__":
    main()
