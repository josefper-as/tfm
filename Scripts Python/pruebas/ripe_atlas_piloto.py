#!/usr/bin/env python3
"""
RIPE Atlas: piloto reducido para validar la extracción de datos de geolocalización.

Requisitos:
    python -m pip install requests

Antes de ejecutarlo:
1. Introduzca un ID de medición de ping IPv4 y otro de ping IPv6 en MEASUREMENT_IDS.
2. Introduzca las fechas del periodo.
3. Opcional pero recomendado: añade IDs de probes en PROBE_IDS_BY_AF para limitar
   las consultas y mantener pequeña la muestra.

La API pública de RIPE Atlas no requiere una clave para estas consultas.
"""

from __future__ import annotations

import csv
import time
from datetime import date, datetime, time as dt_time, timedelta, timezone
from pathlib import Path
from typing import Any

import requests


# ---------------------------------------------------------------------------
# CONFIGURACIÓN
# ---------------------------------------------------------------------------

API_BASE = "https://atlas.ripe.net/api/v2"

# IDs de las mediciones que identificadas.
# Deben ser mediciones públicas de tipo ping, una IPv4 (af=4) y otra IPv6 (af=6).
MEASUREMENT_IDS = {
    4: 224477546,
    6: 224539454,
}

# Periodo en UTC, con fecha final incluida. Fechas ISO: AAAA-MM-DD.
# Por defecto, los últimos 3 días completos (no incluye el día de hoy).
# DATE_START = (date.today() - timedelta(days=3)).isoformat()
# DATE_END = (date.today() - timedelta(days=1)).isoformat()

DATE_START = "2025-12-31"
DATE_END = "2026-12-31"

# IDs de probes participantes que se quieren consultar, por familia IP.
# Recomendación: añadir entre 3 y 10 IDs por familia, tomados de resultados
# previos o de la lista de participantes de esas mediciones.
#
# Si una lista está vacía, el script consulta todos los resultados de esa
# medición dentro del periodo y después limita las filas guardadas. Esto puede
# descargar más datos de los deseados, especialmente para mediciones continuas.
PROBE_IDS_BY_AF = {
    4: [12944, 28296, 1002271, 1005334, 1006062, 1010161, 1014884, 1015674, 1016391, 1016717, 1016739, 1017197],
    6: [7305, 7696, 20970, 28143, 32047, 34495, 51995, 55241, 65620, 1000440, 1000555, 1003039, 1006502, 1008687, 1010762, 1013117, 1015929],
}

MAX_ROWS_PER_FAMILY = 100
REQUEST_TIMEOUT = 30
OUTPUT_DIR = Path("ripe_atlas_piloto")
USER_AGENT = "TFM-IP-Geolocation-Pilot/0.1"


# ---------------------------------------------------------------------------
# FUNCIONES AUXILIARES
# ---------------------------------------------------------------------------

session = requests.Session()
session.headers.update({"User-Agent": USER_AGENT})


def get_json(url: str, params: dict[str, Any] | None = None) -> Any:
    """Realiza una petición GET y devuelve el JSON, mostrando errores claros."""
    response = session.get(url, params=params, timeout=REQUEST_TIMEOUT)
    if not response.ok:
        raise RuntimeError(
            f"Error HTTP {response.status_code} al consultar {response.url}\n"
            f"Respuesta: {response.text[:500]}"
        )
    try:
        return response.json()
    except ValueError as exc:
        raise RuntimeError(f"La respuesta no es JSON válido: {response.url}") from exc


def date_to_epoch_start(value: str) -> int:
    """Convierte una fecha YYYY-MM-DD a las 00:00:00 UTC."""
    parsed = date.fromisoformat(value)
    return int(datetime.combine(parsed, dt_time.min, tzinfo=timezone.utc).timestamp())


def date_to_epoch_end_inclusive(value: str) -> int:
    """Convierte la fecha final a las 23:59:59 UTC."""
    parsed = date.fromisoformat(value)
    end = datetime.combine(parsed + timedelta(days=1), dt_time.min, tzinfo=timezone.utc)
    return int(end.timestamp()) - 1


def iso_utc(epoch: Any) -> str:
    try:
        return datetime.fromtimestamp(int(epoch), tz=timezone.utc).isoformat()
    except (TypeError, ValueError, OSError):
        return ""


def get_measurement(measurement_id: int) -> dict[str, Any]:
    url = f"{API_BASE}/measurements/{measurement_id}/"
    data = get_json(url)
    if not isinstance(data, dict):
        raise RuntimeError(f"Formato inesperado para la medición {measurement_id}")
    return data


def get_results(
    measurement_id: int,
    start_epoch: int,
    stop_epoch: int,
    probe_ids: list[int],
) -> list[dict[str, Any]]:
    url = f"{API_BASE}/measurements/{measurement_id}/results/"
    params: dict[str, Any] = {"start": start_epoch, "stop": stop_epoch}
    if probe_ids:
        params["probe_ids"] = ",".join(str(probe_id) for probe_id in probe_ids)

    data = get_json(url, params=params)

    # El endpoint de resultados suele devolver una lista, pero se contempla
    # también una respuesta con clave "results".
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict):
        results = data.get("results", [])
        if isinstance(results, list):
            return [item for item in results if isinstance(item, dict)]
    raise RuntimeError(
        f"Formato inesperado en resultados de la medición {measurement_id}: "
        f"{type(data).__name__}"
    )


def get_probe(probe_id: int, cache: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """Obtiene la metadata de una probe y reutiliza respuestas ya consultadas."""
    if probe_id in cache:
        return cache[probe_id]

    url = f"{API_BASE}/probes/{probe_id}/"
    try:
        data = get_json(url)
        if not isinstance(data, dict):
            data = {}
    except Exception as exc:
        print(f"  Aviso: no se pudo obtener la probe {probe_id}: {exc}")
        data = {}

    cache[probe_id] = data
    # Evita hacer muchas peticiones consecutivas demasiado rápido.
    time.sleep(0.1)
    return data


def probe_fields(probe: dict[str, Any]) -> dict[str, Any]:
    geometry = probe.get("geometry") or {}
    coords = geometry.get("coordinates") or []
    longitude = coords[0] if len(coords) >= 2 else ""
    latitude = coords[1] if len(coords) >= 2 else ""

    status = probe.get("status") or {}
    return {
        "probe_latitude": latitude,
        "probe_longitude": longitude,
        "probe_country_code": probe.get("country_code", ""),
        "probe_address_v4": probe.get("address_v4", ""),
        "probe_address_v6": probe.get("address_v6", ""),
        "probe_asn_v4": probe.get("asn_v4", ""),
        "probe_asn_v6": probe.get("asn_v6", ""),
        "probe_status": status.get("name", "") if isinstance(status, dict) else "",
        "probe_is_anchor": probe.get("is_anchor", ""),
        "probe_is_public": probe.get("is_public", ""),
        "probe_first_connected": iso_utc(probe.get("first_connected")),
        "probe_last_connected": iso_utc(probe.get("last_connected")),
    }


def normalize_result(
    result: dict[str, Any],
    measurement: dict[str, Any],
    probe: dict[str, Any],
    expected_af: int,
) -> dict[str, Any]:
    """Combina resultado, metadata de medición y metadata geográfica de la probe."""
    probe_id = result.get("prb_id", "")
    timestamp = result.get("timestamp")
    received = result.get("rcvd")
    sent = result.get("sent")
    avg = result.get("avg")

    # En RIPE Atlas, avg=-1 suele indicar que no hay RTT válido.
    try:
        avg_value = float(avg)
        avg_rtt_ms = avg_value if avg_value >= 0 else ""
    except (TypeError, ValueError):
        avg_rtt_ms = ""

    try:
        sent_n = int(sent)
    except (TypeError, ValueError):
        sent_n = 0

    try:
        received_n = int(received)
    except (TypeError, ValueError):
        received_n = 0

    packet_loss_pct = ""
    if sent_n > 0:
        packet_loss_pct = round(100 * (sent_n - received_n) / sent_n, 2)

    probe_info = probe_fields(probe)
    return {
        "measurement_id": measurement.get("id", ""),
        "measurement_type": measurement.get("type", ""),
        "measurement_af": measurement.get("af", expected_af),
        "measurement_target": measurement.get("target", ""),
        "measurement_target_ip": measurement.get("target_ip", ""),
        "measurement_start_utc": iso_utc(measurement.get("start_time")),
        "measurement_stop_utc": iso_utc(measurement.get("stop_time")),
        "probe_id": probe_id,
        "timestamp_epoch": timestamp if timestamp is not None else "",
        "timestamp_utc": iso_utc(timestamp),
        "af": result.get("af", expected_af),
        "src_addr": result.get("src_addr", ""),
        "dst_addr": result.get("dst_addr", ""),
        "dst_name": result.get("dst_name", ""),
        "rtt_avg_ms": avg_rtt_ms,
        "rtt_min_ms": result.get("min", "") if result.get("min", -1) != -1 else "",
        "rtt_max_ms": result.get("max", "") if result.get("max", -1) != -1 else "",
        "packets_sent": sent_n,
        "packets_received": received_n,
        "packet_loss_pct": packet_loss_pct,
        "result_type": result.get("type", ""),
        "protocol": result.get("proto", ""),
        "packet_size_bytes": result.get("size", ""),
        "ttl": result.get("ttl", ""),
        "probe_latitude": probe_info["probe_latitude"],
        "probe_longitude": probe_info["probe_longitude"],
        "probe_country_code": probe_info["probe_country_code"],
        "probe_address_v4": probe_info["probe_address_v4"],
        "probe_address_v6": probe_info["probe_address_v6"],
        "probe_asn_v4": probe_info["probe_asn_v4"],
        "probe_asn_v6": probe_info["probe_asn_v6"],
        "probe_status": probe_info["probe_status"],
        "probe_is_anchor": probe_info["probe_is_anchor"],
        "probe_is_public": probe_info["probe_is_public"],
        "probe_first_connected_utc": probe_info["probe_first_connected"],
        "probe_last_connected_utc": probe_info["probe_last_connected"],
        "has_valid_rtt": avg_rtt_ms != "",
    }


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        print(f"  No hay filas que guardar en {path}")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Guardado: {path} ({len(rows)} filas)")


def validate_configuration() -> None:
    missing = [af for af, measurement_id in MEASUREMENT_IDS.items() if not measurement_id]
    if missing:
        raise SystemExit(
            "Debe editar MEASUREMENT_IDS al principio del script e introducir "
            "un ID de medición para cada familia: "
            + ", ".join("IPv4 (af=4)" if af == 4 else "IPv6 (af=6)" for af in missing)
        )

    start = date.fromisoformat(DATE_START)
    end = date.fromisoformat(DATE_END)
    if end < start:
        raise SystemExit("DATE_END debe ser igual o posterior a DATE_START.")


def main() -> None:
    validate_configuration()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    start_epoch = date_to_epoch_start(DATE_START)
    stop_epoch = date_to_epoch_end_inclusive(DATE_END)
    print(f"Periodo UTC: {DATE_START} a {DATE_END}")
    print(f"Directorio de salida: {OUTPUT_DIR.resolve()}")

    probe_cache: dict[int, dict[str, Any]] = {}
    all_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for af in (4, 6):
        measurement_id = int(MEASUREMENT_IDS[af])
        family_name = "IPv4" if af == 4 else "IPv6"
        print(f"\n--- {family_name}: medición {measurement_id} ---")

        try:
            measurement = get_measurement(measurement_id)
        except Exception as exc:
            print(f"  ERROR al consultar la medición: {exc}")
            summary_rows.append({
                "family": family_name,
                "measurement_id": measurement_id,
                "status": "error_metadata",
                "rows_returned": 0,
                "valid_rtt_rows": 0,
                "unique_probes": 0,
                "message": str(exc),
            })
            continue

        measurement_type = str(measurement.get("type", "")).lower()
        actual_af = measurement.get("af")
        print(
            f"  Tipo: {measurement_type}; af: {actual_af}; "
            f"pública: {measurement.get('is_public')}; "
            f"estado: {(measurement.get('status') or {}).get('name', '')}"
        )

        if measurement_type != "ping":
            print("  ERROR: esta medición no es de tipo ping; se omite.")
            summary_rows.append({
                "family": family_name,
                "measurement_id": measurement_id,
                "status": "wrong_type",
                "rows_returned": 0,
                "valid_rtt_rows": 0,
                "unique_probes": 0,
                "message": f"type={measurement_type}",
            })
            continue

        if actual_af is not None and int(actual_af) != af:
            print(f"  ERROR: se esperaba af={af}, pero la API indica af={actual_af}; se omite.")
            summary_rows.append({
                "family": family_name,
                "measurement_id": measurement_id,
                "status": "wrong_address_family",
                "rows_returned": 0,
                "valid_rtt_rows": 0,
                "unique_probes": 0,
                "message": f"af={actual_af}",
            })
            continue

        # Comprueba solapamiento entre el periodo solicitado y la duración
        # declarada de la medición. Para mediciones one-off se comprobará también
        # la fecha de cada resultado.
        m_start = measurement.get("start_time")
        m_stop = measurement.get("stop_time")
        if m_start is not None and int(m_start) > stop_epoch:
            print("  Aviso: la medición empezó después del periodo solicitado.")
        if m_stop is not None and int(m_stop) < start_epoch:
            print("  Aviso: la medición terminó antes del periodo solicitado.")

        try:
            results = get_results(
                measurement_id,
                start_epoch,
                stop_epoch,
                PROBE_IDS_BY_AF[af],
            )
        except Exception as exc:
            print(f"  ERROR al consultar resultados: {exc}")
            summary_rows.append({
                "family": family_name,
                "measurement_id": measurement_id,
                "status": "error_results",
                "rows_returned": 0,
                "valid_rtt_rows": 0,
                "unique_probes": 0,
                "message": str(exc),
            })
            continue

        # Filtrado local adicional por seguridad: la API podría devolver
        # resultados fuera del intervalo esperado o con timestamps ausentes.
        filtered: list[dict[str, Any]] = []
        for result in results:
            try:
                timestamp = int(result.get("timestamp"))
            except (TypeError, ValueError):
                continue
            if start_epoch <= timestamp <= stop_epoch:
                filtered.append(result)

        # Orden cronológico y límite de filas guardadas por familia.
        filtered.sort(key=lambda item: int(item["timestamp"]))
        if len(filtered) > MAX_ROWS_PER_FAMILY:
            print(
                f"  Aviso: se recibieron {len(filtered)} resultados dentro del periodo; "
                f"se guardarán como máximo {MAX_ROWS_PER_FAMILY}. "
                "Para limitar también la descarga, especifica PROBE_IDS_BY_AF."
            )
            filtered = filtered[:MAX_ROWS_PER_FAMILY]

        rows: list[dict[str, Any]] = []
        for result in filtered:
            try:
                probe_id = int(result["prb_id"])
            except (KeyError, TypeError, ValueError):
                probe_id = None

            probe = get_probe(probe_id, probe_cache) if probe_id is not None else {}
            rows.append(normalize_result(result, measurement, probe, af))

        all_rows.extend(rows)
        save_csv(OUTPUT_DIR / f"piloto_ipv{af}.csv", rows)

        valid_rows = sum(1 for row in rows if row["has_valid_rtt"])
        unique_probes = len({row["probe_id"] for row in rows if row["probe_id"] != ""})
        status = "ok" if rows else "no_results_in_period"
        summary_rows.append({
            "family": family_name,
            "measurement_id": measurement_id,
            "status": status,
            "rows_returned": len(rows),
            "valid_rtt_rows": valid_rows,
            "unique_probes": unique_probes,
            "message": "",
        })
        print(
            f"  Resultados guardados: {len(rows)}; RTT válidos: {valid_rows}; "
            f"probes distintas: {unique_probes}"
        )

    save_csv(OUTPUT_DIR / "piloto_combinado.csv", all_rows)
    save_csv(OUTPUT_DIR / "resumen.csv", summary_rows)

    print("\n--- Resumen ---")
    for item in summary_rows:
        print(
            f"{item.get('family')}: estado={item.get('status')}, "
            f"filas={item.get('rows_returned')}, "
            f"RTT válidos={item.get('valid_rtt_rows')}, "
            f"probes={item.get('unique_probes')}"
        )

    if not all_rows:
        print(
            "\nNo se han obtenido filas. Revisa los IDs, las fechas, el tipo de "
            "medición, la familia IP y si hay resultados disponibles en ese periodo."
        )
    else:
        print(
            "\nPiloto terminado. Revise especialmente el CSV combinado y el resumen. "
            "Las coordenadas son las declaradas por RIPE Atlas y no deben asumirse "
            "como una verdad geográfica exacta sin validación adicional."
        )


if __name__ == "__main__":
    main()
