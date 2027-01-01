
#!/usr/bin/env python3
"""
Analiza las mediciones históricas de RIPE Atlas dirigidas a instancias AWS.

Archivos esperados:
    RIPE-Atlas-measurement-<id>-spain<n>.json
    RIPE-Atlas-measurement-<id>-germany<n>.json
    RIPE-Atlas-measurement-<id>-america<n>.json
    RIPE-Atlas-measurement-<id>-newzealand<n>.json

Donde <n> es un número entero del 1 al 7 que identifica el día
de la medición. Para cada país y día debe existir un archivo IPv4
y otro IPv6. La familia IP se obtiene del campo 'af' del JSON.

Criterios:
    1. Porcentaje medio diario de probes con respuesta.
    2. Pérdida media diaria de paquetes (indicador informativo).
    3. Variabilidad relativa robusta del RTT entre días.

Uso:
    python comprobar_mediciones_AWS.py

    python comprobar_mediciones_AWS.py \
        --min-response-rate 90 \
        --max-rtt-variability 5 \
        --max-packet-loss 10

    python comprobar_mediciones_AWS.py \
        --dir "C:/ruta/mediciones" \
        --min-response-rate 90 \
        --max-rtt-variability 5 \
        --max-packet-loss 10

Dependencia:
    Ninguna. Solo utiliza la biblioteca estándar de Python.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import io
from contextlib import redirect_stdout
from collections import defaultdict
from pathlib import Path
from typing import Any


COUNTRIES = {
    "spain": "España",
    "germany": "Alemania",
    "america": "América",
    "newzealand": "Nueva Zelanda",
}

SCRIPT_DIR = Path(__file__).resolve().parent
LOGS_DIR = (SCRIPT_DIR / ".." / ".." / "Datos" / "originales" / "Medidas Diarias RIPE Atlas").resolve()
FILE_PATTERN = re.compile(
    r"^RIPE-Atlas-measurement-\d+-"
    r"(spain|germany|america|newzealand)([1-7])\.json$",
    re.IGNORECASE,
)


def load_json_records(filepath: Path) -> list[dict]:
    """Carga resultados JSON en distintos formatos."""
    content = filepath.read_text(encoding="utf-8-sig").strip()

    if not content:
        return []

    # Formato JSON convencional: lista u objeto.
    try:
        data = json.loads(content)

        if isinstance(data, list):
            return [x for x in data if isinstance(x, dict)]

        if isinstance(data, dict):
            if isinstance(data.get("results"), list):
                return [
                    x for x in data["results"]
                    if isinstance(x, dict)
                ]

            return [data]

    except json.JSONDecodeError:
        pass

    # Formato JSON Lines: un objeto JSON por línea.
    records = []

    for line_number, line in enumerate(content.splitlines(), start=1):
        line = line.strip()

        if not line:
            continue

        try:
            item = json.loads(line)

            if isinstance(item, dict):
                records.append(item)

            elif isinstance(item, list):
                records.extend(
                    x for x in item if isinstance(x, dict)
                )

        except json.JSONDecodeError:
            print(
                f"  AVISO: JSON inválido en {filepath.name}, "
                f"línea {line_number}."
            )

    return records


def extract_packet_counts(record: dict) -> tuple[int, int] | None:
    """Obtiene los paquetes enviados y recibidos de un resultado válido."""
    try:
        sent = int(record.get("sent"))
        received = int(record.get("rcvd"))
    except (TypeError, ValueError):
        return None

    if sent <= 0 or received < 0 or received > sent:
        return None

    return sent, received


def extract_rtt(record: dict) -> float | None:
    """
    Obtiene el RTT medio de un resultado.

    Prioridad:
        1. Campo avg.
        2. Media de los RTT individuales de result[].

    Solo acepta resultados con al menos un paquete recibido.
    """
    try:
        received = int(record.get("rcvd", 0))
    except (TypeError, ValueError):
        return None

    if received <= 0:
        return None

    # Intentar utilizar avg.
    try:
        avg = float(record.get("avg"))

        if math.isfinite(avg) and avg >= 0:
            return avg

    except (TypeError, ValueError):
        pass

    # Alternativa: calcular la media de los RTT individuales.
    individual_rtts = []

    for item in record.get("result", []) or []:
        if not isinstance(item, dict):
            continue

        try:
            rtt = float(item.get("rtt"))

            if math.isfinite(rtt) and rtt >= 0:
                individual_rtts.append(rtt)

        except (TypeError, ValueError):
            continue

    if individual_rtts:
        return statistics.mean(individual_rtts)

    return None


def read_measurement_file(filepath: Path) -> dict[int, dict]:
    """
    Lee un archivo y devuelve los resultados separados por familia IP.

    Estructura:
        {
            4: {
                probe_id: {
                    "success": bool,
                    "rtts": [float, ...],
                    "sent": int,
                    "received": int,
                    "destinations": set(...)
                }
            },
            6: {...}
        }
    """
    records = load_json_records(filepath)

    families = {
        4: defaultdict(lambda: {
            "success": False,
            "rtts": [],
            "sent": 0,
            "received": 0,
            "destinations": set(),
        }),
        6: defaultdict(lambda: {
            "success": False,
            "rtts": [],
            "sent": 0,
            "received": 0,
            "destinations": set(),
        }),
    }

    for record in records:
        try:
            af = int(record.get("af"))
            probe_id = int(record.get("prb_id"))
        except (TypeError, ValueError):
            continue

        if af not in (4, 6):
            continue

        probe = families[af][probe_id]

        destination = record.get("dst_addr")

        if destination:
            probe["destinations"].add(str(destination))

        packet_counts = extract_packet_counts(record)

        if packet_counts is not None:
            sent, received = packet_counts
            probe["sent"] += sent
            probe["received"] += received

        rtt = extract_rtt(record)

        if rtt is not None:
            probe["success"] = True
            probe["rtts"].append(rtt)

    return families


def median_absolute_deviation(values: list[float]) -> float:
    """Calcula la desviación absoluta mediana (MAD)."""
    median_value = statistics.median(values)

    deviations = [
        abs(value - median_value)
        for value in values
    ]

    return statistics.median(deviations)


def robust_rtt_variability(values: list[float]) -> float | None:
    """
    Calcula la variabilidad relativa robusta del RTT en porcentaje.

    V = 1.4826 * MAD / mediana * 100

    Devuelve None si no es posible calcularla.
    """
    if len(values) < 2:
        return None

    median_value = statistics.median(values)

    if median_value <= 0:
        return None

    mad = median_absolute_deviation(values)

    return (1.4826 * mad / median_value) * 100


def analyze_family(
    country: str,
    af: int,
    daily_data: dict[int, dict[int, dict]],
    min_response_rate: float,
    max_rtt_variability: float,
    max_packet_loss: float,
) -> dict[str, Any]:
    """Analiza una instancia AWS y una familia IP."""

    days = sorted(daily_data)

    # Conjunto de probes identificadas en todos los días.
    all_probes = set()

    for day in days:
        all_probes.update(daily_data[day])

    total_probes = len(all_probes)

    daily_rates = []
    daily_packet_loss_rates = []
    daily_details = []

    # ---------------------------------------------------------
    # 1. Porcentaje de respuesta diario
    # ---------------------------------------------------------

    for day in days:
        day_results = daily_data[day]

        successful = sum(
            1
            for probe_id in all_probes
            if (
                probe_id in day_results
                and day_results[probe_id]["success"]
            )
        )

        rate = (
            successful / total_probes * 100
            if total_probes
            else 0.0
        )

        daily_rates.append(rate)

        # Pérdida de paquetes agregada y ponderada por el número
        # de paquetes enviados por todas las probes durante el día.
        day_sent = sum(
            probe_data["sent"]
            for probe_data in day_results.values()
        )
        day_received = sum(
            probe_data["received"]
            for probe_data in day_results.values()
        )

        day_packet_loss = (
            (day_sent - day_received) / day_sent * 100
            if day_sent > 0
            else None
        )

        if day_packet_loss is not None:
            daily_packet_loss_rates.append(day_packet_loss)

        daily_details.append({
            "day": day,
            "successful": successful,
            "total": total_probes,
            "rate": rate,
            "sent": day_sent,
            "received": day_received,
            "packet_loss": day_packet_loss,
        })

    mean_response_rate = (
        statistics.mean(daily_rates)
        if daily_rates
        else 0.0
    )

    response_ok = mean_response_rate >= min_response_rate

    mean_packet_loss = (
        statistics.mean(daily_packet_loss_rates)
        if daily_packet_loss_rates
        else None
    )

    packet_loss_ok = (
        mean_packet_loss is not None
        and mean_packet_loss <= max_packet_loss
    )

    # ---------------------------------------------------------
    # 2. Variabilidad del RTT entre días
    # ---------------------------------------------------------

    probe_variabilities = []
    probes_with_enough_data = 0

    for probe_id in all_probes:
        daily_rtts = []

        for day in days:
            probe_data = daily_data[day].get(probe_id)

            if not probe_data or not probe_data["rtts"]:
                continue

            # Si existe más de un registro para una probe en un día,
            # se utiliza la mediana de sus RTT.
            daily_rtt = statistics.median(probe_data["rtts"])
            daily_rtts.append(daily_rtt)

        if len(daily_rtts) < 2:
            continue

        probes_with_enough_data += 1

        variability = robust_rtt_variability(daily_rtts)

        if variability is not None:
            probe_variabilities.append(variability)

    if probe_variabilities:
        median_rtt_variability = statistics.median(
            probe_variabilities
        )

        rtt_ok = median_rtt_variability <= max_rtt_variability

    else:
        median_rtt_variability = None
        rtt_ok = None

    # ---------------------------------------------------------
    # 3. Comprobación de consistencia del destino
    # ---------------------------------------------------------

    destinations = set()

    for day in days:
        for probe_data in daily_data[day].values():
            destinations.update(probe_data["destinations"])

    destination_consistent = len(destinations) == 1

    # ---------------------------------------------------------
    # 4. Evaluación conjunta
    # ---------------------------------------------------------

    if not total_probes or not days:
        overall_status = "NO EVALUABLE"

    elif not response_ok:
        overall_status = "NO APTO"

    elif mean_packet_loss is None:
        overall_status = "NO EVALUABLE"

    elif not packet_loss_ok:
        overall_status = "NO APTO"

    elif rtt_ok is False:
        overall_status = "NO APTO"

    elif rtt_ok is None:
        overall_status = "NO EVALUABLE"

    elif not destination_consistent:
        overall_status = "NO EVALUABLE"

    else:
        overall_status = "APTO"

    return {
        "country": country,
        "af": af,
        "days": days,
        "total_days": len(days),
        "total_probes": total_probes,
        "mean_response_rate": mean_response_rate,
        "response_ok": response_ok,
        "mean_packet_loss": mean_packet_loss,
        "daily_details": daily_details,
        "median_rtt_variability": median_rtt_variability,
        "probes_with_enough_data": probes_with_enough_data,
        "probes_used_for_rtt": len(probe_variabilities),
        "rtt_ok": rtt_ok,
        "destinations": sorted(destinations),
        "destination_consistent": destination_consistent,
        "overall_status": overall_status,
        "packet_loss_ok": packet_loss_ok,
    }


def print_report(
    result: dict,
    min_response_rate: float,
    max_rtt_variability: float,
    max_packet_loss: float,
) -> None:
    """Imprime el informe de una instancia y familia IP."""

    af = result["af"]
    family_name = "IPv4" if af == 4 else "IPv6"

    print("\n" + "=" * 72)
    print(
        f"INSTANCIA: {result['country'].upper()} "
        f"| FAMILIA: {family_name}"
    )
    print("=" * 72)

    print(f"Días analizados: {result['total_days']}")
    print(f"Días encontrados: {result['days']}")
    print(f"Probes identificadas: {result['total_probes']}")

    print("\n1. PORCENTAJE DE RESPUESTA")

    for detail in result["daily_details"]:
        print(
            f"  Día {detail['day']}: "
            f"{detail['successful']}/{detail['total']} "
            f"({detail['rate']:.2f} %)"
        )

    print(
        f"\n  Media diaria: "
        f"{result['mean_response_rate']:.2f} %"
    )

    print(f"  Umbral mínimo: {min_response_rate:.2f} %")
    print(
        "  Resultado: "
        + ("APTO" if result["response_ok"] else "NO APTO")
    )

    print("\n2. PÉRDIDA DE PAQUETES")

    for detail in result["daily_details"]:
        if detail["packet_loss"] is None:
            print(
                f"  Día {detail['day']}: No evaluable "
                "(sin paquetes enviados válidos)."
            )
        else:
            print(
                f"  Día {detail['day']}: "
                f"{detail['sent'] - detail['received']}/"
                f"{detail['sent']} paquetes perdidos "
                f"({detail['packet_loss']:.2f} %); "
                f"recibidos: {detail['received']}"
            )

    if result["mean_packet_loss"] is None:
        print("  Media diaria: No evaluable")
    else:
        print(
            f"  Media diaria de pérdida: "
            f"{result['mean_packet_loss']:.2f} %"
        )

    print(f"  Umbral máximo: {max_packet_loss:.2f} %")

    if result["packet_loss_ok"]:
        print("  Resultado: APTO")
    elif result["mean_packet_loss"] is None:
        print("  Resultado: NO EVALUABLE")
    else:
        print("  Resultado: NO APTO")

    print("\n3. ESTABILIDAD DEL RTT")

    if result["median_rtt_variability"] is None:
        print("  No hay suficientes datos para calcular la variabilidad.")

    else:
        print(
            f"  Variabilidad relativa robusta: "
            f"{result['median_rtt_variability']:.2f} %"
        )

        print(
            f"  Umbral máximo: "
            f"{max_rtt_variability:.2f} %"
        )

        print(
            f"  Probes con al menos dos días de datos: "
            f"{result['probes_with_enough_data']}"
        )

        print(
            f"  Probes utilizadas en el cálculo: "
            f"{result['probes_used_for_rtt']}"
        )

        if result["rtt_ok"] is True:
            print("  Resultado: ESTABLE")
        else:
            print("  Resultado: INESTABLE")

    print("\n4. CONSISTENCIA DEL DESTINO")

    if result["destinations"]:
        print(
            "  Direcciones de destino: "
            + ", ".join(result["destinations"])
        )

    if result["destination_consistent"]:
        print("  Resultado: CONSISTENTE")
    else:
        print("  Resultado: INCONSISTENTE")

    print("\n" + "-" * 72)
    print(f"RESULTADO GLOBAL: {result['overall_status']}")
    print("-" * 72)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Evalúa la disponibilidad de respuesta y estabilidad "
            "del RTT de instancias AWS mediante mediciones RIPE Atlas."
        )
    )

    parser.add_argument(
        "--dir",
        type=Path,
        default=LOGS_DIR,
        help="Directorio donde se encuentran los JSON.",
    )

    parser.add_argument(
        "--min-response-rate",
        type=float,
        default=90,
        help="Porcentaje mínimo medio de respuesta (0-100).",
    )

    parser.add_argument(
        "--max-rtt-variability",
        type=float,
        default=5,
        help=(
            "Variabilidad relativa robusta máxima admisible "
            "del RTT, expresada en porcentaje."
        ),
    )

    parser.add_argument(
        "--max-packet-loss",
        type=float,
        default=10,
        help="Porcentaje máximo medio de pérdida de paquetes (0-100).",
    )

    args = parser.parse_args()

    if not 0 <= args.min_response_rate <= 100:
        parser.error("--min-response-rate debe estar entre 0 y 100.")

    if args.max_rtt_variability < 0:
        parser.error("--max-rtt-variability no puede ser negativo.")

    if not 0 <= args.max_packet_loss <= 100:
        parser.error("--max-packet-loss debe estar entre 0 y 100.")

    directory = args.dir.resolve()

    if not directory.is_dir():
        parser.error(f"No existe el directorio: {directory}")

    files = sorted(directory.glob("RIPE-Atlas-measurement-*.json"))

    grouped_data = {
        country: {
            4: {},
            6: {},
        }
        for country in COUNTRIES
    }

    print("\nCOMPROBACIÓN DE MEDICIONES DE INSTANCIAS AWS")
    print(f"Directorio: {directory}")
    print(f"Archivos encontrados: {len(files)}")

    # Informes detallados separados por familia IP.
    reports = {
        4: [],
        6: [],
    }

    # ---------------------------------------------------------
    # 1. Lectura y agrupación de archivos
    # ---------------------------------------------------------

    for filepath in files:
        match = FILE_PATTERN.match(filepath.name)

        if not match:
            continue

        country = match.group(1).lower()
        day = int(match.group(2))

        # El patrón solo admite días del 1 al 7.
        # La familia IPv4/IPv6 se determina leyendo el campo "af".

        families = read_measurement_file(filepath)

        for af in (4, 6):
            if not families[af]:
                continue

            if day in grouped_data[country][af]:
                reports[af].append(
                    f"AVISO: Ya existe un archivo para {country}, "
                    f"día {day}, IPv{af}. Se omite el duplicado.\n"
                )
                continue

            grouped_data[country][af][day] = families[af]

    # ---------------------------------------------------------
    # 2. Análisis por instancia y familia IP
    # ---------------------------------------------------------

    results = []

    for country, country_name in COUNTRIES.items():
        for af in (4, 6):
            daily_data = grouped_data[country][af]

            if not daily_data:
                reports[af].append(
                    "\n" + "=" * 72 + "\n"
                    f"INSTANCIA: {country_name.upper()} | IPv{af}\n"
                    + "=" * 72 + "\n"
                    "NO EVALUABLE: No se encontraron archivos.\n"
                )
                continue

            result = analyze_family(
                country=country_name,
                af=af,
                daily_data=daily_data,
                min_response_rate=args.min_response_rate,
                max_rtt_variability=args.max_rtt_variability,
                max_packet_loss=args.max_packet_loss,
            )

            results.append(result)

            # Capturar el informe detallado en lugar de imprimirlo
            # directamente en la terminal.
            report_buffer = io.StringIO()

            with redirect_stdout(report_buffer):
                print_report(
                    result,
                    args.min_response_rate,
                    args.max_rtt_variability,
                    args.max_packet_loss,
                )

            reports[af].append(report_buffer.getvalue())

    # ---------------------------------------------------------
    # 3. Generación de informes en archivos
    # ---------------------------------------------------------

    output_directory = SCRIPT_DIR / "ripe_aws"
    output_directory.mkdir(parents=True, exist_ok=True)

    output_files = {
        4: output_directory / "resultados_ipv4.txt",
        6: output_directory / "resultados_ipv6.txt",
    }

    for af, output_file in output_files.items():
        with output_file.open("w", encoding="utf-8") as file:
            file.write(
                f"INFORME DE RESULTADOS - IPv{af}\n"
                + "=" * 72
                + "\n"
            )

            for report in reports[af]:
                file.write(report)
                file.write("\n")

    # ---------------------------------------------------------
    # 4. Resumen global
    # ---------------------------------------------------------

    print("\n" + "=" * 72)
    print("RESUMEN GLOBAL")
    print("=" * 72)

    print("| Instancia | Familia | Respuesta media | Pérdida paquetes | Variabilidad RTT | Estado |")
    print("|---|---|---:|---:|---:|---|")

    for result in results:
        variability = result["median_rtt_variability"]

        variability_text = (
            f"{variability:.2f} %"
            if variability is not None
            else "No evaluable"
        )
        packet_loss_text = (
            f"{result['mean_packet_loss']:.2f} %"
            if result["mean_packet_loss"] is not None
            else "No evaluable"
        )

        print(
            f"| {result['country']} "
            f"| IPv{result['af']} "
            f"| {result['mean_response_rate']:.2f} % "
            f"| {packet_loss_text} "
            f"| {variability_text} "
            f"| {result['overall_status']} |"
        )

    print(f"\nInformes detallados en: {output_directory}")

    print("\nANÁLISIS FINALIZADO")


if __name__ == "__main__":
    main()