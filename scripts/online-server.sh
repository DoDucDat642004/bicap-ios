#!/usr/bin/env bash
# Explicit local debug server. Never binds a wildcard or creates a tunnel.
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd -P)"
port="${BICAP_PORT:-8000}"
threads="${BICAP_THREADS:-2}"
host=127.0.0.1
client_ip=""
peer=()
check=0

detect_lan_ip() {
  local ip=""
  for iface in en0 en1; do
    ip="$(/sbin/ifconfig "$iface" 2>/dev/null | awk '/inet / && $2 != "127.0.0.1"{print $2; exit}' || true)"
    if [[ -n "$ip" ]]; then
      printf '%s' "$ip"
      return 0
    fi
  done
  return 1
}

usage() {
  echo "Usage: $0 --check | --check-lan MAC_IPV4|auto IPHONE_IPV4 | --loopback | --lan MAC_IPV4|auto IPHONE_IPV4" >&2
}

case "${1:-}" in
  --check)
    if [[ $# -ne 1 ]]; then
      usage
      exit 2
    fi
    check=1
    ;;
  --loopback)
    if [[ $# -ne 1 ]]; then
      usage
      exit 2
    fi
    ;;
  --check-lan|--lan)
    if [[ $# -ne 3 ]]; then
      usage
      exit 2
    fi
    if [[ "$1" == "--check-lan" ]]; then
      check=1
    fi
    if [[ "$2" == "auto" ]]; then
      host="$(detect_lan_ip || true)"
      if [[ -z "$host" ]]; then
        echo "Could not auto-detect active Wi-Fi IPv4 on en0/en1; pass MAC_IPV4 explicitly." >&2
        exit 1
      fi
    else
      host="$2"
    fi
    client_ip="$3"
    peer=(--client-ip "$client_ip")
    ;;
  *)
    usage
    exit 2
    ;;
esac

if [[ -n "${BICAP_DEPLOYMENT:-}" ]]; then
  if [[ ! -d "$BICAP_DEPLOYMENT" ]]; then
    echo "BICAP_DEPLOYMENT does not exist: $BICAP_DEPLOYMENT" >&2
    exit 1
  fi
  deployment="$(cd "$BICAP_DEPLOYMENT" && pwd -P)"
elif [[ -d "$repo/../bicap-image-captioning/deployment" ]]; then
  deployment="$(cd "$repo/../bicap-image-captioning/deployment" && pwd -P)"
elif [[ -d "$repo/../Image-Caption-EN-VN/deployment" ]]; then
  deployment="$(cd "$repo/../Image-Caption-EN-VN/deployment" && pwd -P)"
else
  echo "Missing sibling bicap-image-captioning/deployment (or Image-Caption-EN-VN/deployment); set BICAP_DEPLOYMENT." >&2
  exit 1
fi

model="${BICAP_MODEL:-$deployment/models/onnx_scst_v63_fp32_pytorch}"
python="${BICAP_PYTHON:-$deployment/.venv/bin/python}"
if [[ ! -x "$python" ]]; then
  echo "Missing deployment/.venv; see deployment README." >&2
  exit 1
fi

for file in model.pt model_config.json selection.json sha256.json tokenizer.model tokenizer.vocab; do
  if [[ ! -s "$model/$file" ]]; then
    echo "Missing model asset: $file" >&2
    exit 1
  fi
done

model="$(cd "$model" && pwd -P)"
cd "$deployment"

# Fail before loading 1 GB of weights if peer policy, local interface ownership, or TCP port fails.
"$python" -c '
import errno
import re
import socket
import subprocess
import sys

from bicap.network import serve_policy

host, peer, port_s, threads_s, check_s = sys.argv[1], sys.argv[2] or None, sys.argv[3], sys.argv[4], sys.argv[5]
try:
    host, peer = serve_policy(host, peer)
    port, threads = int(port_s), int(threads_s)
    if not (1 <= port <= 65535 and threads > 0):
        raise ValueError("Invalid port/threads")
    if peer is not None:
        if host == peer:
            raise ValueError("MAC_IPV4 and IPHONE_IPV4 cannot be identical (would return HTTP 403 to the iPhone)")
        ifc = subprocess.run(["/sbin/ifconfig"], text=True, capture_output=True)
        local_ips = set(re.findall(r"\binet\s+(\d+\.\d+\.\d+\.\d+)\b", ifc.stdout))
        active = sorted(ip for ip in local_ips if ip != "127.0.0.1")
        if local_ips and host not in local_ips:
            raise ValueError(f"{host} is not assigned to an active local network interface (active: {active})")
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((host, port))
    except OSError as exc:
        if not (check_s == "1" and exc.errno == errno.EPERM and port >= 1024):
            raise
except (ValueError, OSError) as exc:
    sys.exit(f"Preflight error for {host}:{port_s}: {exc}")
' "$host" "$client_ip" "$port" "$threads" "$check"

if [[ $check -eq 1 ]]; then
  if [[ -n "$client_ip" ]]; then
    echo "LAN preflight passed (no server started)."
    echo "  Mac bind IPv4   : $host:$port"
    echo "  Allowed iPhone  : $client_ip"
    echo "  Safari check    : http://$host:$port/health"
    echo "  BiCap Debug URL : http://$host:$port/caption"
  else
    lan_hint="$(detect_lan_ip || true)"
    echo "Required local model files and loopback configuration ($host:$port) verified. No server started."
    if [[ -n "$lan_hint" ]]; then
      echo "Detected Mac Wi-Fi IPv4: $lan_hint (use: bash scripts/online-server.sh --check-lan $lan_hint <IPHONE_IPV4>)"
    fi
  fi
  exit 0
fi

echo "Caption endpoint (debug): http://$host:$port/caption"
if [[ -n "$client_ip" ]]; then
  echo "Health check (iPhone Safari): http://$host:$port/health (permitted peer: $client_ip only)"
  echo "HTTP is not encrypted. Only use trusted private Wi-Fi; stop with Ctrl+C."
fi

args=(-m bicap serve --model "$model" --backend torch --device cpu --threads "$threads" --host "$host" --port "$port")
if [[ ${#peer[@]} -gt 0 ]]; then
  args+=("${peer[@]}")
fi
exec "$python" "${args[@]}"
