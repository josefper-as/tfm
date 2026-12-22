#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Prepara el conjunto de nodos del TFM:
- Clasifica los anchors APTO de RIPE Atlas en targets (20 %) y landmarks (80 %).
- La selección se realiza por anchor_id, no por fila, para mantener la misma
  clasificación en IPv4 e IPv6.
- Añade las cuatro instancias AWS como targets adicionales.
- Escribe todos los nodos en un único CSV.

Datos de configuración externos (JSON):
- regiones.json: clasificación país -> región (nombres de región en inglés) y
  alias de nombres de país. Se usa para los anchors de RIPE Atlas y para las
  instancias AWS, de modo que la región siempre sale de la misma fuente.
- instancias_AWS.json: instancias AWS (nodo_id, ciudad, país, coordenadas, ASN
  e IP). Las coordenadas son el promedio de MaxMind e ipinfo calculado
  previamente. Cada instancia se incorpora como target en IPv4 e IPv6.

Dependencias: únicamente la biblioteca estándar de Python.

Uso:
    python 01_preparar_nodos.py

Opcional:
    python 01_preparar_nodos.py --entrada ../Datos/originales/anchors_evaluados.csv
    python 01_preparar_nodos.py --salida ../Datos/procesados/nodos.csv
    python 01_preparar_nodos.py --regiones ../Datos/originales/regiones.json
    python 01_preparar_nodos.py --instancias-aws ../Datos/originales/instancias_AWS.json
    python 01_preparar_nodos.py --porcentaje-targets 0.20 --semilla 42
"""

import argparse
import csv
import ipaddress
import json
import math
import random
import sys
from collections import defaultdict, namedtuple
from pathlib import Path


# Clasificación geográfica cargada desde regiones.json.
Regions = namedtuple("Regions", ["country_to_region", "aliases"])


# ---------------------------------------------------------------------------
# ESTRUCTURA DEL CSV DE SALIDA
# ---------------------------------------------------------------------------
# Es parte del código (build_output_rows construye las filas con estos campos),
# por eso no se externaliza.

OUTPUT_FIELDS = [
    "nodo_id",
    "origen",
    "target",
    "familia",
    "ip",
    "asn",
    "latitude",
    "longitude",
    "city",
    "country",
    "region",
    "anchor_id",
    "probe_id",
]


# ---------------------------------------------------------------------------
# CARGA DE LA CONFIGURACIÓN (JSON)
# ---------------------------------------------------------------------------

def read_json(path):
    try:
        with path.open("r", encoding="utf-8-sig") as file:
            return json.load(file)
    except json.JSONDecodeError as error:
        raise ValueError(f"JSON no válido en {path.name}: {error}")


def load_regions(path):
    """
    Lee regiones.json.

    Formato:
        {
          "regions": {"Europe": ["ES", "DE", ...], ...},
          "country_name_aliases": {"SPAIN": "ES", ...}
        }

    Se utilizan códigos ISO 3166-1 alpha-2, como los del CSV de RIPE Atlas.
    Algunos países transcontinentales pueden asignarse convencionalmente a
    una sola región; la decisión queda fija y reproducible en el JSON.
    """
    data = read_json(path)

    regions = data.get("regions") if isinstance(data, dict) else None
    if not isinstance(regions, dict) or not regions:
        raise ValueError(f"{path.name}: falta el objeto 'regions'.")

    country_to_region = {}

    for region, codes in regions.items():
        if not isinstance(codes, list) or not codes:
            raise ValueError(
                f"{path.name}: la región {region!r} debe ser una lista "
                "de códigos de país."
            )

        for code in codes:
            code = str(code).strip().upper()

            if len(code) != 2 or not code.isalpha():
                raise ValueError(
                    f"{path.name}: código de país no válido {code!r} "
                    f"en la región {region!r}."
                )

            if code in country_to_region and country_to_region[code] != region:
                raise ValueError(
                    f"{path.name}: el país {code} aparece en más de una "
                    f"región ({country_to_region[code]!r} y {region!r})."
                )

            country_to_region[code] = region

    raw_aliases = data.get("country_name_aliases", {})
    if not isinstance(raw_aliases, dict):
        raise ValueError(f"{path.name}: 'country_name_aliases' debe ser un objeto.")

    aliases = {}

    for name, code in raw_aliases.items():
        key = str(name).strip().upper()
        value = str(code).strip().upper()

        if value not in country_to_region:
            raise ValueError(
                f"{path.name}: el alias {name!r} apunta a {value!r}, "
                "que no está en ninguna región."
            )

        aliases[key] = value

    return Regions(country_to_region, aliases)


def load_aws_nodes(path, regions):
    """
    Lee instancias_AWS.json y devuelve los nodos con la estructura que usa
    build_output_rows.

    Formato (la clave es la zona de disponibilidad):
        {
          "eu-south-2a": {
            "nodo_id": "AWS_ES", "city": "Zaragoza", "country_code": "ES",
            "latitude": 41.65698, "longitude": -0.87752, "asn": "16509",
            "ipv4": "35.43.224.137", "ipv6": "2a05:..."
          },
          ...
        }

    La región no se guarda en el JSON: se obtiene del país mediante
    regiones.json.
    """
    data = read_json(path)

    if not isinstance(data, dict) or not data:
        raise ValueError(f"{path.name}: debe contener al menos una instancia.")

    required = (
        "nodo_id", "city", "country_code", "latitude", "longitude",
        "asn", "ipv4", "ipv6",
    )
    nodes = []
    seen_ids = set()

    for zone, info in data.items():
        label = f"instancia {zone!r}"

        if not isinstance(info, dict):
            raise ValueError(f"{path.name}: {label} debe ser un objeto.")

        missing = [field for field in required if not str(info.get(field, "")).strip()]
        if missing:
            raise ValueError(
                f"{path.name}: faltan campos en {label}: " + ", ".join(missing)
            )

        node_id = str(info["nodo_id"]).strip()
        if node_id in seen_ids:
            raise ValueError(f"{path.name}: nodo_id duplicado: {node_id}.")
        seen_ids.add(node_id)

        country = normalize_country(info["country_code"], regions)
        if not country:
            raise ValueError(
                f"{path.name}: país no válido en {label}: {info['country_code']!r}."
            )

        asn = str(info["asn"]).strip().upper()
        if asn.startswith("AS"):
            asn = asn[2:]
        if not asn.isdigit():
            raise ValueError(f"{path.name}: ASN no válido en {label}: {info['asn']!r}.")

        ips = {}
        for family, field, version in (("IPv4", "ipv4", 4), ("IPv6", "ipv6", 6)):
            value = str(info[field]).strip()
            try:
                address = ipaddress.ip_address(value)
            except ValueError:
                raise ValueError(
                    f"{path.name}: {field} no válida en {label}: {value!r}."
                )
            if address.version != version:
                raise ValueError(
                    f"{path.name}: {field} de {label} no es una dirección "
                    f"IPv{version}: {value!r}."
                )
            ips[family] = str(address)

        nodes.append({
            "nodo_id": node_id,
            "city": str(info["city"]).strip(),
            "country": country,
            "region": get_region(info["country_code"], label, regions),
            "latitude": parse_coordinate(info["latitude"], "latitude", label),
            "longitude": parse_coordinate(info["longitude"], "longitude", label),
            "asn": asn,
            "ips": ips,
        })

    return nodes


# ---------------------------------------------------------------------------
# NORMALIZACIÓN Y VALIDACIÓN
# ---------------------------------------------------------------------------

def normalize_country(value, regions):
    """Devuelve el código ISO2 a partir del valor del CSV o del JSON."""
    country = (value or "").strip().upper()
    if not country:
        return ""

    if country in regions.aliases:
        return regions.aliases[country]

    # El CSV de RIPE Atlas normalmente contiene códigos ISO2.
    if len(country) == 2:
        return country

    return ""


def get_region(country_value, label, regions):
    country_code = normalize_country(country_value, regions)
    region = regions.country_to_region.get(country_code)

    if region is None:
        raise ValueError(
            f"No se ha podido asignar una región al país "
            f"{country_value!r} de {label}. "
            "Añade su código ISO2 a regiones.json antes de continuar."
        )

    return region


def parse_bool(value):
    return str(value or "").strip().lower() in {
        "true", "1", "yes", "sí", "si"
    }


def parse_coordinate(value, field_name, label):
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        raise ValueError(
            f"Coordenada {field_name} no válida para {label}: "
            f"{value!r}"
        )

    if not math.isfinite(number):
        raise ValueError(
            f"Coordenada {field_name} no finita para {label}"
        )

    if field_name == "latitude" and not -90 <= number <= 90:
        raise ValueError(f"Latitud fuera de rango para {label}")

    if field_name == "longitude" and not -180 <= number <= 180:
        raise ValueError(f"Longitud fuera de rango para {label}")

    return number


def load_anchors(csv_path, regions):
    """
    Lee anchors_evaluados.csv y consolida las filas IPv4/IPv6 por anchor_id.

    Solo incorpora registros cuyo estado sea APTO. Se exige que cada anchor
    tenga información geográfica coherente entre sus filas de distintas
    familias.
    """
    anchors = {}

    with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        required = {
            "familia", "anchor_id", "probe_id", "city", "country",
            "latitude", "longitude", "ip", "asn", "estado",
        }
        missing = required.difference(reader.fieldnames or [])

        if missing:
            raise ValueError(
                "Faltan columnas obligatorias en el CSV: "
                + ", ".join(sorted(missing))
            )

        for line_number, row in enumerate(reader, start=2):
            if (row.get("estado") or "").strip().upper() != "APTO":
                continue

            family = (row.get("familia") or "").strip()
            if family not in {"IPv4", "IPv6"}:
                continue

            anchor_id = (row.get("anchor_id") or "").strip()
            if not anchor_id:
                raise ValueError(
                    f"Fila {line_number}: registro APTO sin anchor_id."
                )

            ip = (row.get("ip") or "").strip()
            asn = (row.get("asn") or "").strip()
            if not ip or not asn:
                raise ValueError(
                    f"Fila {line_number}: anchor_id={anchor_id} "
                    f"sin IP o ASN para {family}."
                )

            label = f"anchor_id={anchor_id}"
            country = normalize_country(row.get("country"), regions)
            region = get_region(row.get("country"), label, regions)
            latitude = parse_coordinate(
                row.get("latitude"), "latitude", label
            )
            longitude = parse_coordinate(
                row.get("longitude"), "longitude", label
            )

            if anchor_id not in anchors:
                anchors[anchor_id] = {
                    "nodo_id": f"RIPE_{anchor_id}",
                    "origen": "RIPE_ATLAS",
                    "anchor_id": anchor_id,
                    "probe_id": (row.get("probe_id") or "").strip(),
                    "city": (row.get("city") or "").strip(),
                    "country": country,
                    "region": region,
                    "latitude": latitude,
                    "longitude": longitude,
                    "families": {},
                }
            else:
                current = anchors[anchor_id]
                if (
                    current["country"] != country
                    or current["region"] != region
                    or abs(current["latitude"] - latitude) > 1e-6
                    or abs(current["longitude"] - longitude) > 1e-6
                ):
                    raise ValueError(
                        f"Datos geográficos inconsistentes entre filas "
                        f"del anchor_id={anchor_id}."
                    )

            if family in anchors[anchor_id]["families"]:
                previous_ip = anchors[anchor_id]["families"][family]["ip"]
                if previous_ip != ip:
                    raise ValueError(
                        f"El anchor_id={anchor_id} tiene más de una IP "
                        f"distinta para {family}: {previous_ip} y {ip}."
                    )
            else:
                anchors[anchor_id]["families"][family] = {
                    "ip": ip,
                    "asn": asn,
                }

    if not anchors:
        raise ValueError(
            "No se han encontrado anchors APTO con IPv4 o IPv6 válidas."
        )

    return anchors


def allocate_targets_by_region(anchors, target_ratio, rng):
    """
    Calcula cuotas proporcionales por región mediante el método de mayores
    restos (Hamilton) y selecciona aleatoriamente los anchors de cada cuota.

    El porcentaje se calcula sobre anchors físicos, no sobre filas IPv4/IPv6.
    """
    by_region = defaultdict(list)

    for anchor_id, anchor in anchors.items():
        by_region[anchor["region"]].append(anchor_id)

    total_anchors = len(anchors)
    target_total = int(math.floor(total_anchors * target_ratio + 0.5))

    exact_quotas = {
        region: len(ids) * target_ratio
        for region, ids in by_region.items()
    }

    quotas = {
        region: int(math.floor(quota))
        for region, quota in exact_quotas.items()
    }

    remaining = target_total - sum(quotas.values())

    # En caso de empate, el orden alfabético de la región hace el resultado
    # determinista antes de aplicar la semilla al muestreo de anchors.
    regions_by_remainder = sorted(
        by_region,
        key=lambda region: (
            -(exact_quotas[region] - quotas[region]),
            region,
        ),
    )

    for region in regions_by_remainder[:remaining]:
        quotas[region] += 1

    selected_targets = set()

    for region in sorted(by_region):
        candidates = sorted(by_region[region])
        quota = quotas[region]

        if quota > len(candidates):
            raise RuntimeError(
                f"La cuota de targets supera los anchors disponibles "
                f"en {region}."
            )

        selected_targets.update(rng.sample(candidates, quota))

    return selected_targets, by_region, quotas, target_total


def build_output_rows(anchors, target_ids, aws_nodes):
    rows = []

    for anchor_id, anchor in anchors.items():
        is_target = anchor_id in target_ids

        for family in ("IPv4", "IPv6"):
            if family not in anchor["families"]:
                continue

            family_data = anchor["families"][family]

            rows.append({
                "nodo_id": anchor["nodo_id"],
                "origen": "RIPE_ATLAS",
                "target": "true" if is_target else "false",
                "familia": family,
                "ip": family_data["ip"],
                "asn": family_data["asn"],
                "latitude": f'{anchor["latitude"]:.6f}',
                "longitude": f'{anchor["longitude"]:.6f}',
                "city": anchor["city"],
                "country": anchor["country"],
                "region": anchor["region"],
                "anchor_id": anchor_id,
                "probe_id": anchor["probe_id"],
            })

    # Las instancias AWS siempre son landmarks adicionales. No intervienen en
    # el cálculo del porcentaje de landmarks de RIPE Atlas.
    for node in aws_nodes:
        for family in ("IPv4", "IPv6"):
            rows.append({
                "nodo_id": node["nodo_id"],
                "origen": "AWS",
                "target": "false",
                "familia": family,
                "ip": node["ips"][family],
                "asn": node["asn"],
                "latitude": f'{node["latitude"]:.6f}',
                "longitude": f'{node["longitude"]:.6f}',
                "city": node["city"],
                "country": node["country"],
                "region": node["region"],
                "anchor_id": "",
                "probe_id": "",
            })

    rows.sort(
        key=lambda row: (
            row["region"],
            row["nodo_id"],
            row["familia"],
        )
    )
    return rows


def write_csv(output_path, rows):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def print_summary(anchors, target_ids, by_region, quotas, rows):
    landmark_count = len(anchors) - len(target_ids)

    print("\n========== RESUMEN DE PREPARACIÓN ==========")
    print(f"Anchors físicos APTO:       {len(anchors)}")
    print(f"Anchors clasificados target: {len(target_ids)}")
    print(f"Anchors clasificados landmark: {landmark_count}")
    if anchors:
        print(
            f"Porcentaje real de targets: "
            f"{100 * len(target_ids) / len(anchors):.2f} %"
        )

    print("\nDistribución por región:")
    print(
        f"{'Región':<22} {'Anchors':>9} {'Targets':>9} "
        f"{'Landmarks':>11}"
    )
    print("-" * 55)

    for region in sorted(by_region):
        total = len(by_region[region])
        targets = quotas[region]
        print(
            f"{region:<22} {total:>9} {targets:>9} "
            f"{total - targets:>11}"
        )

    ripe_rows = sum(1 for row in rows if row["origen"] == "RIPE_ATLAS")
    aws_rows = sum(1 for row in rows if row["origen"] == "AWS")
    print("\nFilas CSV:")
    print(f"  RIPE Atlas: {ripe_rows}")
    print(f"  AWS:        {aws_rows}")
    print(f"  Total:      {len(rows)}")
    print("============================================\n")


def main():
    parser = argparse.ArgumentParser(
        description="Clasifica anchors APTO como targets y landmarks."
    )
    parser.add_argument(
        "--entrada",
        type=Path,
        default=Path(__file__).resolve().parent
        / "../Datos/originales/anchors_evaluados.csv",
        help="Ruta del CSV anchors_evaluados.csv.",
    )
    parser.add_argument(
        "--salida",
        type=Path,
        default=Path(__file__).resolve().parent
        / "../Datos/procesados/nodos.csv",
        help="Ruta del CSV de nodos generado.",
    )
    parser.add_argument(
        "--regiones",
        type=Path,
        default=Path(__file__).resolve().parent
        / "../Datos/originales/regiones.json",
        help="Ruta de regiones.json (países por región y alias).",
    )
    parser.add_argument(
        "--instancias-aws",
        type=Path,
        default=Path(__file__).resolve().parent
        / "../Datos/originales/instancias_AWS.json",
        help="Ruta de instancias_AWS.json (instancias AWS).",
    )
    parser.add_argument(
        "--porcentaje-targets",
        type=float,
        default=0.20,
        help="Proporción de anchors RIPE Atlas que serán targets (0-1).",
    )
    parser.add_argument(
        "--semilla",
        type=int,
        default=42,
        help="Semilla aleatoria para reproducir la selección.",
    )
    args = parser.parse_args()

    if not 0 < args.porcentaje_targets < 1:
        parser.error("--porcentaje-targets debe ser mayor que 0 y menor que 1.")

    input_path = args.entrada.resolve()
    output_path = args.salida.resolve()
    regions_path = args.regiones.resolve()
    aws_path = args.instancias_aws.resolve()

    for path, description in (
        (input_path, "fichero de entrada"),
        (regions_path, "fichero de regiones"),
        (aws_path, "fichero de instancias AWS"),
    ):
        if not path.is_file():
            parser.error(f"No existe el {description}: {path}")

    try:
        regions = load_regions(regions_path)
        aws_nodes = load_aws_nodes(aws_path, regions)
        anchors = load_anchors(input_path, regions)
        rng = random.Random(args.semilla)

        target_ids, by_region, quotas, _ = allocate_targets_by_region(
            anchors,
            args.porcentaje_targets,
            rng,
        )

        rows = build_output_rows(anchors, target_ids, aws_nodes)
        write_csv(output_path, rows)
        print_summary(anchors, target_ids, by_region, quotas, rows)

        print(f"CSV generado correctamente: {output_path}")
        print(f"Semilla utilizada: {args.semilla}")

    except (ValueError, OSError, csv.Error) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()