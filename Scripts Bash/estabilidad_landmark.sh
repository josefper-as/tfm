{
    echo "===== INICIO DE PRUEBA ====="
    date -u +"%Y-%m-%dT%H:%M:%SZ"
    hostname
    timedatectl
    ip -br addr
    ip route
    ip -6 route
    echo "===== IPv4 PUBLICA ====="
    curl -4 -sS --max-time 10 https://checkip.amazonaws.com
    echo "===== IPv6 PUBLICA ====="
    curl -6 -sS --max-time 10 https://api64.ipify.org
    echo
} | tee -a estabilidad_landmark.log