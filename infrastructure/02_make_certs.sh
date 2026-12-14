#!/usr/bin/env bash
#
# Create a private certificate authority and a server certificate for the
# MQTT broker.
#
# Why not Let's Encrypt: it needs a public DNS name and an inbound port 80,
# which an AAU VM may not have. A private CA works regardless, never
# expires mid-project, and is arguably the better fit for IoT anyway: the
# nodes trust exactly one certificate, yours, rather than every public CA
# on the internet. That is certificate pinning, and it is stronger than
# what a public certificate gives you.
#
# Usage:
#   ./02_make_certs.sh mqtt.example.aau.dk
#   ./02_make_certs.sh 10.92.0.57          # an IP works too
#
set -euo pipefail

HOST="${1:-}"
if [[ -z "$HOST" ]]; then
    echo "Usage: $0 <broker-hostname-or-ip>" >&2
    exit 1
fi

DAYS_CA=3650      # 10 years; this is a student project, not a bank
DAYS_SERVER=3650
OUT="certs"

mkdir -p "$OUT"
cd "$OUT"

# Decide whether HOST is an IP or a DNS name. The Subject Alternative Name
# has to match how the ESP32 addresses the broker, and the two are spelled
# differently: IP:... versus DNS:...
if [[ "$HOST" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    SAN="IP:${HOST}"
    echo "[certs] ${HOST} looks like an IP address"
else
    SAN="DNS:${HOST}"
    echo "[certs] ${HOST} looks like a hostname"
fi

# ---------------------------------------------------------------------
# 1. The certificate authority
# ---------------------------------------------------------------------
echo "[certs] creating CA"
openssl genrsa -out ca.key 2048 2>/dev/null
openssl req -new -x509 -days "$DAYS_CA" -key ca.key -out ca.crt \
    -subj "/C=DK/O=AAU CCT5 Group 4/CN=Radiator Monitoring CA" 2>/dev/null

# ---------------------------------------------------------------------
# 2. The server certificate, signed by that CA
# ---------------------------------------------------------------------
echo "[certs] creating server certificate for ${HOST}"
openssl genrsa -out server.key 2048 2>/dev/null
openssl req -new -key server.key -out server.csr \
    -subj "/C=DK/O=AAU CCT5 Group 4/CN=${HOST}" 2>/dev/null

# The SAN extension is not optional. A certificate with only a CN is
# rejected by every modern TLS stack, including the ESP32's.
cat > server.ext <<EOF
basicConstraints = CA:FALSE
keyUsage = digitalSignature, keyEncipherment
extendedKeyUsage = serverAuth
subjectAltName = ${SAN}
EOF

openssl x509 -req -in server.csr -CA ca.crt -CAkey ca.key \
    -CAcreateserial -out server.crt -days "$DAYS_SERVER" \
    -extfile server.ext 2>/dev/null

rm -f server.csr server.ext ca.srl

chmod 600 ca.key server.key
chmod 644 ca.crt server.crt

# ---------------------------------------------------------------------
# 3. Verify, rather than hope
# ---------------------------------------------------------------------
echo
echo "[certs] verifying chain..."
openssl verify -CAfile ca.crt server.crt

echo
echo "[certs] server certificate:"
openssl x509 -in server.crt -noout -subject -dates -ext subjectAltName \
    | sed 's/^/        /'

# ---------------------------------------------------------------------
# 4. Print ca.crt in the form the ESP32 sketch needs
# ---------------------------------------------------------------------
echo
echo "[certs] paste this into the sketch:"
echo
echo "const char* BROKER_CA_CERT = R\"EOF("
cat ca.crt
echo ")EOF\";"
echo

echo "[certs] done. Files in $(pwd):"
echo "        ca.crt      -> goes in the ESP32 firmware"
echo "        server.crt  -> goes to the broker"
echo "        server.key  -> goes to the broker, keep it secret"
echo "        ca.key      -> keep it secret, needed only to issue more certs"
