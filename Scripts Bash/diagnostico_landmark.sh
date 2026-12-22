
#!/usr/bin/env bash

# ============================================================
# Diagnostico de una instancia EC2 como nodo de medicion
# para un experimento de geolocalizacion IP.
# ============================================================

REPORT="diagnostico_landmark_$(hostname)_$(date -u +%Y%m%dT%H%M%SZ).txt"

# Guardar la salida tanto en terminal como en archivo.
exec > >(tee "$REPORT") 2>&1

section() {
    echo
    echo "============================================================"
    echo "$1"
    echo "============================================================"
}

run_check() {
    echo
    echo "\$ $*"
    "$@" 2>&1
    result=$?
    if [ "$result" -ne 0 ]; then
        echo "[Aviso: el comando ha terminado con codigo $result]"
    fi
    return 0
}

echo "INFORME DE DIAGNOSTICO DE NODO DE MEDICION"
echo "Fecha UTC: $(date -u '+%Y-%m-%d %H:%M:%S')"
echo "Archivo: $REPORT"

# ------------------------------------------------------------
section "1. SISTEMA E IDENTIFICACION"

run_check hostnamectl
run_check cat /etc/os-release
run_check uptime
run_check timedatectl

# ------------------------------------------------------------
section "2. INTERFACES Y DIRECCIONES IP"

run_check ip -brief address
run_check ip link show
run_check ip -4 addr show scope global
run_check ip -6 addr show scope global

# ------------------------------------------------------------
section "3. TABLAS DE ENCAMINAMIENTO"

run_check ip -4 route
run_check ip -6 route
run_check ip -4 route get 8.8.8.8
run_check ip -6 route get 2001:4860:4860::8888

# ------------------------------------------------------------
section "4. RESOLUCION DNS"

run_check getent ahostsv4 atlas.ripe.net
run_check getent ahostsv6 atlas.ripe.net
run_check getent ahostsv4 ripe.net
run_check getent ahostsv6 ripe.net

# ------------------------------------------------------------
section "5. CONECTIVIDAD BASICA IPv4"

run_check ping -4 -c 5 -W 3 8.8.8.8
run_check ping -4 -c 5 -W 3 1.1.1.1

# ------------------------------------------------------------
section "6. CONECTIVIDAD BASICA IPv6"

run_check ping -6 -c 5 -W 3 2001:4860:4860::8888
run_check ping -6 -c 5 -W 3 2606:4700:4700::1111

# ------------------------------------------------------------
section "7. ACCESO HTTPS A RIPE ATLAS"

echo
echo "Prueba IPv4:"
curl -4 -sS -o /dev/null \
  --connect-timeout 5 --max-time 15 \
  -w 'HTTP=%{http_code} DNS=%{time_namelookup}s TCP=%{time_connect}s TLS=%{time_appconnect}s TOTAL=%{time_total}s\n' \
  https://atlas.ripe.net/

echo
echo "Prueba IPv6:"
curl -6 -sS -o /dev/null \
  --connect-timeout 5 --max-time 15 \
  -w 'HTTP=%{http_code} DNS=%{time_namelookup}s TCP=%{time_connect}s TLS=%{time_appconnect}s TOTAL=%{time_total}s\n' \
  https://atlas.ripe.net/

# ------------------------------------------------------------
section "8. ACCESO A LA API DE RIPE ATLAS"

echo
echo "API mediante IPv4:"
curl -4 -sS -o /dev/null \
  --connect-timeout 5 --max-time 15 \
  -w 'HTTP=%{http_code} TOTAL=%{time_total}s\n' \
  https://atlas.ripe.net/api/v2/

echo
echo "API mediante IPv6:"
curl -6 -sS -o /dev/null \
  --connect-timeout 5 --max-time 15 \
  -w 'HTTP=%{http_code} TOTAL=%{time_total}s\n' \
  https://atlas.ripe.net/api/v2/

# ------------------------------------------------------------
section "9. LATENCIA Y PERDIDA DE PAQUETES"

echo
echo "IPv4: 20 paquetes a Google DNS"
run_check ping -4 -c 20 -W 3 8.8.8.8

echo
echo "IPv6: 20 paquetes a Google DNS"
run_check ping -6 -c 20 -W 3 2001:4860:4860::8888

# ------------------------------------------------------------
section "10. RUTAS HACIA DESTINOS EXTERNOS"

if command -v tracepath >/dev/null 2>&1; then
    run_check tracepath -4 8.8.8.8
    run_check tracepath -6 2001:4860:4860::8888
else
    echo "tracepath no esta instalado."
    echo "Instalacion: sudo apt update && sudo apt install -y iputils-tracepath"
fi

# ------------------------------------------------------------
section "11. PRUEBAS TCP"

if command -v nc >/dev/null 2>&1; then
    run_check nc -4 -vz -w 5 8.8.8.8 443
    run_check nc -6 -vz -w 5 2001:4860:4860::8888 443
else
    echo "nc (netcat) no esta instalado; se omiten estas pruebas."
fi

# ------------------------------------------------------------
section "12. RELOJ Y SINCRONIZACION HORARIA"

run_check date -u
run_check timedatectl
run_check timedatectl timesync-status

# ------------------------------------------------------------
section "13. VERSIONES DE LAS HERRAMIENTAS"

run_check ping -V
run_check curl --version

if command -v tracepath >/dev/null 2>&1; then
    run_check tracepath --version
fi

if command -v nc >/dev/null 2>&1; then
    run_check nc -h
fi

# ------------------------------------------------------------
section "14. RESUMEN DE DIRECCIONES Y CONFIGURACION"

echo "Hostname:"
hostname

echo
echo "Interfaces:"
ip -brief address

echo
echo "Ruta IPv4 predeterminada:"
ip -4 route show default

echo
echo "Ruta IPv6 predeterminada:"
ip -6 route show default

echo
echo "Direcciones IPv4 publicas detectadas mediante servicios externos:"
curl -4 -sS --connect-timeout 5 --max-time 10 https://checkip.amazonaws.com/ || true

echo
echo "Direcciones IPv6 publicas detectadas mediante servicios externos:"
curl -6 -sS --connect-timeout 5 --max-time 10 https://ifconfig.co/ip || true

# ------------------------------------------------------------
section "FIN DEL DIAGNOSTICO"

echo "Fecha UTC de finalizacion: $(date -u '+%Y-%m-%d %H:%M:%S')"
echo "Informe guardado en: $REPORT"
