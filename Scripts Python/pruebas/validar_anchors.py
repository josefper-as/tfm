#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evalúa anchors de RIPE Atlas como posibles landmarks.

Fases:
  1. Filtrado local del CSV.
  2. Selección geográficamente equilibrada de hasta --max-anchors anchors.
  3. Consulta de las mediciones públicas Anchor Mesh dirigidas a esos anchors.
  4. Comprobación de respuestas ICMP satisfactorias en los resultados ping.

No crea mediciones ni consume créditos. No utiliza hilos ni caché.

La validación de alcanzabilidad se basa en Anchor Mesh: comprueba si otros
anchors de RIPE Atlas han recibido respuesta ICMP al medir hacia el anchor
evaluado. No demuestra que cualquier probe convencional pueda alcanzarlo.

Uso:
  python validar_anchors.py
  python validar_anchors.py --max-anchors 30 --max-mediciones 20
  python validar_anchors.py --input anchors_completo.csv --output-dir anchors
"""

import argparse
import csv
import ipaddress
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = SCRIPT_DIR / "ripe_atlas_piloto" / "anchors_completo.csv"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / ".." / ".." / "Datos" / "originales"
API = "https://atlas.ripe.net/api/v2"
USER_AGENT = "anchor-landmark-evaluator/2.0"
MAX_RETRY_AFTER = 120

REQUEST_COUNT = 0


def as_bool(value):
    return str(value or "").strip().lower() in {
        "1", "true", "yes", "si", "sí", "y"
    }


def finite_number(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def api_get(url, params=None, attempts=4):
    """Realiza una petición GET secuencial con reintentos básicos."""
    global REQUEST_COUNT

    if params:
        url += ("&" if "?" in url else "?") + urlencode(params, doseq=True)

    headers = {
        "Accept": "application/json",
        "User-Agent": USER_AGENT,
    }

    for attempt in range(attempts):
        try:
            REQUEST_COUNT += 1
            request = Request(url, headers=headers)
            with urlopen(request, timeout=45) as response:
                return json.loads(response.read().decode("utf-8"))

        except HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < attempts - 1:
                retry_after = (
                    finite_number(exc.headers.get("Retry-After"))
                    if exc.headers else None
                )
                delay = (
                    min(retry_after, MAX_RETRY_AFTER)
                    if retry_after and retry_after > 0
                    else 2 ** attempt
                )
                time.sleep(delay)
                continue

            raise RuntimeError(
                f"Error HTTP {exc.code} consultando {url}: {exc}"
            ) from exc

        except (URLError, TimeoutError) as exc:
            if attempt < attempts - 1:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(
                f"Error de conexión consultando {url}: {exc}"
            ) from exc

    raise RuntimeError(f"No se pudo completar la petición: {url}")


def extract_id(value):
    """Extrae el último identificador numérico de una URL o valor."""
    if isinstance(value, dict):
        value = value.get("id") or value.get("url") or ""
    match = re.search(r"(\d+)/?$", str(value or ""))
    return int(match.group(1)) if match else None


def row_ip_asn(row, family):
    ip = (row.get("ip_v4" if family == 4 else "ip_v6") or "").strip()
    asn = (row.get("as_v4" if family == 4 else "as_v6") or "").strip()
    return ip, asn


def normalize_ip(value):
    try:
        return str(ipaddress.ip_address(str(value).strip()))
    except ValueError:
        return None


def local_reasons(row, family):
    """Comprueba los requisitos que pueden verificarse sin consultar la API."""
    reasons = []

    if not (row.get("probe_id") or "").strip():
        reasons.append("sin_probe_id")

    status = (row.get("probe_status") or "").strip().lower()
    if status not in {"connected", "1", "true"}:
        reasons.append("probe_no_conectado")

    if as_bool(row.get("is_disabled")):
        reasons.append("anchor_deshabilitado")

    if (row.get("date_decommissioned") or "").strip():
        reasons.append("anchor_dado_de_baja")

    lat = finite_number(row.get("latitude"))
    lon = finite_number(row.get("longitude"))
    if (
        lat is None or lon is None
        or not (-90 <= lat <= 90)
        or not (-180 <= lon <= 180)
    ):
        reasons.append("coordenadas_invalidas")

    if not (row.get("city") or "").strip():
        reasons.append("ciudad_ausente")
    if not (row.get("country") or "").strip():
        reasons.append("pais_ausente")

    ip, asn = row_ip_asn(row, family)
    normalized_ip = normalize_ip(ip)
    if normalized_ip is None:
        reasons.append(f"sin_ipv{family}_valida")
    else:
        actual_version = ipaddress.ip_address(normalized_ip).version
        if actual_version != family:
            reasons.append(f"familia_ip_incorrecta_ipv{family}")

    if not asn:
        reasons.append(f"sin_asn_ipv{family}")

    return reasons


def base_local_reasons(row):
    """Requisitos comunes para decidir qué anchors entran en la muestra."""
    reasons = []

    if not (row.get("probe_id") or "").strip():
        reasons.append("sin_probe_id")

    status = (row.get("probe_status") or "").strip().lower()
    if status not in {"connected", "1", "true"}:
        reasons.append("probe_no_conectado")

    if as_bool(row.get("is_disabled")):
        reasons.append("anchor_deshabilitado")

    if (row.get("date_decommissioned") or "").strip():
        reasons.append("anchor_dado_de_baja")

    lat = finite_number(row.get("latitude"))
    lon = finite_number(row.get("longitude"))
    if (
        lat is None or lon is None
        or not (-90 <= lat <= 90)
        or not (-180 <= lon <= 180)
    ):
        reasons.append("coordenadas_invalidas")

    if not (row.get("city") or "").strip():
        reasons.append("ciudad_ausente")
    if not (row.get("country") or "").strip():
        reasons.append("pais_ausente")

    return reasons


def select_geographically_balanced(rows, limit):
    """
    Selecciona anchors de forma determinista y equilibrada por país y ciudad.

    En cada ronda se toma como máximo un anchor de cada país. Dentro de cada
    país se alternan las ciudades disponibles. Si solo hay un país, se reparte
    la selección entre sus ciudades.
    """
    countries = defaultdict(lambda: defaultdict(list))

    for row in rows:
        country = (row.get("country") or "País desconocido").strip()
        city = (row.get("city") or "Ciudad desconocida").strip()
        countries[country][city].append(row)

    for country in countries:
        for city in countries[country]:
            countries[country][city].sort(
                key=lambda item: (
                    str(item.get("anchor_id", "")),
                    str(item.get("probe_id", "")),
                )
            )

    country_names = sorted(countries)
    city_positions = {country: 0 for country in country_names}
    row_positions = {
        (country, city): 0
        for country in country_names
        for city in countries[country]
    }

    selected = []

    while len(selected) < limit:
        added_this_round = False

        for country in country_names:
            cities = sorted(countries[country])
            if not cities:
                continue

            # Busca la siguiente ciudad de ese país que aún tenga anchors.
            for offset in range(len(cities)):
                pos = (city_positions[country] + offset) % len(cities)
                city = cities[pos]
                key = (country, city)
                index = row_positions[key]

                if index < len(countries[country][city]):
                    selected.append(countries[country][city][index])
                    row_positions[key] += 1
                    city_positions[country] = (pos + 1) % len(cities)
                    added_this_round = True
                    break

            if len(selected) >= limit:
                break

        if not added_this_round:
            break

    return selected


def list_anchor_mesh_measurements():
    """
    Descarga una sola vez el inventario de mediciones dirigidas a anchors.

    Se incluyen target y measurement para asociar cada medición con
    su anchor de destino y obtener su identificador.
    """
    url = f"{API}/anchor-measurements/"
    params = {
        "is_active": "true",
        "include": "target,measurement",
        "page_size": 500,
    }

    entries = []

    while url:
        data = api_get(url, params if "?" not in url else None)
        params = None

        if not isinstance(data, dict):
            break

        entries.extend(data.get("results", []))
        url = data.get("next")

    return entries


def build_measurement_index(entries):
    """Construye un índice anchor_id -> identificadores de mediciones ping."""
    index = defaultdict(list)

    for entry in entries:
        if not isinstance(entry, dict):
            continue

        measurement_type = str(entry.get("type") or "").lower()
        if "ping" not in measurement_type:
            continue

        anchor_id = extract_id(entry.get("target"))
        measurement_id = extract_id(entry.get("measurement"))

        if anchor_id is None or measurement_id is None:
            continue

        index[anchor_id].append(measurement_id)

    # Elimina duplicados conservando el orden.
    for anchor_id, ids in index.items():
        index[anchor_id] = list(dict.fromkeys(ids))

    return index


def get_measurement_results(measurement_id):
    """
    Obtiene los resultados más recientes de una medición Anchor Mesh.
    La API puede devolver una lista o un diccionario agrupado por probe_id.
    """
    url = f"{API}/measurements/{measurement_id}/latest/"
    params = {
        "format": "json",
    }

    data = api_get(url, params)

    # Formato que aparece en la respuesta de Postman que has compartido.
    if isinstance(data, list):
        return [record for record in data if isinstance(record, dict)]

    # Formato agrupado por probe_id.
    if isinstance(data, dict):
        if isinstance(data.get("results"), list):
            return [
                record for record in data["results"]
                if isinstance(record, dict)
            ]

        flattened = []
        for probe_id, probe_results in data.items():
            if not isinstance(probe_results, list):
                continue

            for record in probe_results:
                if not isinstance(record, dict):
                    continue

                record.setdefault("prb_id", probe_id)
                flattened.append(record)

        return flattened

    return []


def record_has_icmp_reply(record, expected_ip, family):
    """
    Devuelve True si el resultado corresponde al destino/familia esperados
    y contiene al menos una respuesta ICMP con RTT válido.
    """
    if not isinstance(record, dict):
        return False

    if str(record.get("type", "")).lower() != "ping":
        return False

    record_family = finite_number(record.get("af"))
    if record_family is not None and int(record_family) != family:
        return False

    destination = normalize_ip(record.get("dst_addr") or record.get("addr"))
    if destination is not None and destination != expected_ip:
        return False

    received = finite_number(record.get("rcvd"))
    if received is not None and received > 0:
        return True

    for item in record.get("result", []) or []:
        if not isinstance(item, dict):
            continue
        rtt = finite_number(item.get("rtt"))
        if rtt is not None and rtt >= 0:
            return True

    return False


def evaluate_reachability(row, family, measurement_index, max_measurements):
    """Comprueba resultados ping dirigidos al anchor evaluado."""
    anchor_id = extract_id(row.get("anchor_id"))
    expected_ip = normalize_ip(row_ip_asn(row, family)[0])

    metrics = {
        "mediciones_disponibles": 0,
        "mediciones_consultadas": 0,
        "mediciones_con_respuesta": 0,
        "respuestas_icmp": 0,
        "probes_origen": "",
        "ids_mediciones": "",
        "error_api": "",
    }

    if anchor_id is None or expected_ip is None:
        metrics["error_api"] = "No se pudo identificar el anchor o su IP."
        return metrics

    measurement_ids = measurement_index.get(anchor_id, [])
    metrics["mediciones_disponibles"] = len(measurement_ids)

    # El límite se aplica a los identificadores de medición consultados.
    selected_ids = measurement_ids[:max_measurements]
    metrics["ids_mediciones"] = ";".join(map(str, selected_ids))

    successful_measurements = set()
    successful_probes = set()
    successful_replies = 0
    errors = []

    for measurement_id in selected_ids:
        metrics["mediciones_consultadas"] += 1

        try:
            results = get_measurement_results(measurement_id)
        except Exception as exc:
            errors.append(f"{measurement_id}: {exc}")
            continue

        measurement_had_reply = False

        for record in results:
            if not isinstance(record, dict):
                continue

            if not record_has_icmp_reply(record, expected_ip, family):
                continue

            # Las mediciones Anchor Mesh deben proceder de otro anchor.
            source_probe = record.get("prb_id")
            if source_probe is not None and str(source_probe) == str(row.get("probe_id")):
                continue

            measurement_had_reply = True
            successful_replies += 1
            if source_probe is not None:
                successful_probes.add(str(source_probe))

        if measurement_had_reply:
            successful_measurements.add(measurement_id)

    metrics["mediciones_con_respuesta"] = len(successful_measurements)
    metrics["respuestas_icmp"] = successful_replies
    metrics["probes_origen"] = ";".join(sorted(successful_probes))
    if errors:
        metrics["error_api"] = " | ".join(errors[:3])

    return metrics


def build_result(row, family, local_errors, metrics=None, phase="local"):
    ip, asn = row_ip_asn(row, family)
    metrics = metrics or {
        "mediciones_disponibles": 0,
        "mediciones_consultadas": 0,
        "mediciones_con_respuesta": 0,
        "respuestas_icmp": 0,
        "probes_origen": "",
        "ids_mediciones": "",
        "error_api": "",
    }

    reasons = list(local_errors)

    if not reasons and phase == "api":
        if metrics.get("error_api") and metrics["mediciones_con_respuesta"] == 0:
            state = "NO EVALUABLE"
            reasons.append("error_api")
        elif metrics["mediciones_con_respuesta"] > 0:
            state = "APTO"
        elif metrics["mediciones_consultadas"] == 0:
            state = "NO EVALUABLE"
            if metrics["mediciones_disponibles"] == 0:
                reasons.append("sin_mediciones_anchor_mesh")
            else:
                reasons.append("sin_mediciones_consultadas")
        elif metrics["respuestas_icmp"] == 0 and not metrics.get("error_api"):
            state = "NO APTO"
            reasons.append("sin_respuestas_icmp")
        else:
            state = "NO EVALUABLE"
            reasons.append("resultados_insuficientes")
    elif reasons:
        state = "NO APTO"
    else:
        state = "NO EVALUABLE"

    return {
        "familia": f"IPv{family}",
        "anchor_id": row.get("anchor_id", ""),
        "probe_id": (row.get("probe_id") or "").strip(),
        "hostname": row.get("hostname", ""),
        "city": row.get("city", ""),
        "country": row.get("country", ""),
        "latitude": row.get("latitude", ""),
        "longitude": row.get("longitude", ""),
        "ip": ip,
        "asn": asn,
        "probe_status": row.get("probe_status", ""),
        "is_disabled": row.get("is_disabled", ""),
        "date_decommissioned": row.get("date_decommissioned", ""),
        **metrics,
        "fase": phase,
        "estado": state,
        "motivos": ";".join(reasons),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evalúa la alcanzabilidad ICMP de anchors de RIPE Atlas."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--max-mediciones", type=int, default=10,
        help="Máximo de mediciones Anchor Mesh que se consultarán por anchor y familia (default: 10)."
    )
    parser.add_argument(
        "--max-anchors", type=int, default=10,
        help="Número máximo de anchors seleccionados, repartidos geográficamente (default: 10)."
    )
    args = parser.parse_args()

    if args.max_mediciones < 1:
        parser.error("--max-mediciones debe ser mayor que cero")
    if args.max_anchors < 1:
        parser.error("--max-anchors debe ser mayor que cero")
    if not args.input.is_file():
        parser.error(f"No existe el CSV de entrada: {args.input}")

    with args.input.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        parser.error("El CSV de entrada está vacío.")

    started = time.time()
    total_rows = len(rows)

    # Solo se consideran candidatos que superan los requisitos comunes.
    locally_valid = [row for row in rows if not base_local_reasons(row)]
    selected_rows = select_geographically_balanced(
        locally_valid, args.max_anchors
    )

    print(f"Filas del CSV: {total_rows}")
    print(f"Anchors que superan el filtrado local común: {len(locally_valid)}")
    print(f"Anchors seleccionados: {len(selected_rows)}")
    print("Distribución geográfica de la muestra:")

    distribution = defaultdict(int)
    for row in selected_rows:
        country = (row.get("country") or "Desconocido").strip()
        distribution[country] += 1
    for country, count in sorted(distribution.items()):
        print(f"  {country}: {count}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = []

    # Se consultan una sola vez las mediciones dirigidas a anchors.
    measurement_index = {}
    api_error = None
    try:
        print("\nConsultando el inventario de mediciones Anchor Mesh...")
        entries = list_anchor_mesh_measurements()
        measurement_index = build_measurement_index(entries)
        print(f"Mediciones ping dirigidas a anchors encontradas: "
              f"{sum(len(ids) for ids in measurement_index.values())}")
    except Exception as exc:
        api_error = str(exc)
        print(f"Error al obtener el inventario Anchor Mesh: {exc}",
              file=sys.stderr)

    for family in (4, 6):
        print(f"\nEvaluación IPv{family}:")
        for number, row in enumerate(selected_rows, 1):
            anchor_label = row.get("anchor_id") or row.get("probe_id") or "?"
            print(
                f"  Anchor {anchor_label} ({number}/{len(selected_rows)})",
                end=" "
            )

            local_errors = local_reasons(row, family)
            if local_errors:
                metrics = None
                result = build_result(
                    row, family, local_errors, metrics, phase="local"
                )
                print(f"-> {result['estado']} (filtrado local)")
            elif api_error:
                metrics = {
                    "mediciones_disponibles": 0,
                    "mediciones_consultadas": 0,
                    "mediciones_con_respuesta": 0,
                    "respuestas_icmp": 0,
                    "probes_origen": "",
                    "ids_mediciones": "",
                    "error_api": api_error,
                }
                result = build_result(
                    row, family, [], metrics, phase="api"
                )
                print("-> NO EVALUABLE (error API)")
            else:
                try:
                    metrics = evaluate_reachability(
                        row, family, measurement_index,
                        args.max_mediciones
                    )
                    result = build_result(
                        row, family, [], metrics, phase="api"
                    )
                    print(
                        f"-> {result['estado']} "
                        f"(mediciones con respuesta: "
                        f"{metrics['mediciones_con_respuesta']}/"
                        f"{metrics['mediciones_consultadas']})"
                    )
                except Exception as exc:
                    metrics = {
                        "mediciones_disponibles": 0,
                        "mediciones_consultadas": 0,
                        "mediciones_con_respuesta": 0,
                        "respuestas_icmp": 0,
                        "probes_origen": "",
                        "ids_mediciones": "",
                        "error_api": str(exc),
                    }
                    result = build_result(
                        row, family, [], metrics, phase="api"
                    )
                    print("-> NO EVALUABLE (error API)")

            output.append(result)

    output_path = args.output_dir / "anchors_evaluados.csv"
    fields = [
        "familia", "anchor_id", "probe_id", "hostname", "city", "country",
        "latitude", "longitude", "ip", "asn", "probe_status", "is_disabled",
        "date_decommissioned", "mediciones_disponibles",
        "mediciones_consultadas", "mediciones_con_respuesta",
        "respuestas_icmp", "probes_origen", "ids_mediciones", "error_api",
        "fase", "estado", "motivos",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=fields, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(output)

    print(f"\nResultado: {output_path}")
    print(f"Filas IPv4: {sum(item['familia'] == 'IPv4' for item in output)}")
    print(f"Filas IPv6: {sum(item['familia'] == 'IPv6' for item in output)}")
    print(
        "APTO: "
        f"{sum(item['estado'] == 'APTO' for item in output)} | "
        "NO APTO: "
        f"{sum(item['estado'] == 'NO APTO' for item in output)} | "
        "NO EVALUABLE: "
        f"{sum(item['estado'] == 'NO EVALUABLE' for item in output)}"
    )
    print(
        f"Peticiones HTTP: {REQUEST_COUNT} | "
        f"Tiempo: {time.time() - started:.1f} s"
    )


if __name__ == "__main__":
    main()
