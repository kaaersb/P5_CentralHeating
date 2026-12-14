#!/usr/bin/env bash
#
# Install and configure Mosquitto on the AAU VM.
#
# Run AFTER 02_make_certs.sh, from the directory that holds ./certs.
# Run it with sudo.
#
# Creates:
#   - a TLS listener on 8883
#   - username/password authentication, anonymous access off
#   - an ACL so each node can publish only to its own topic
#
set -euo pipefail

if [[ $EUID -ne 0 ]]; then
    echo "Run this with sudo." >&2
    exit 1
fi

if [[ ! -f certs/ca.crt ]]; then
    echo "No certs/ directory here. Run 02_make_certs.sh first." >&2
    exit 1
fi

echo "[1/6] installing mosquitto"
apt-get update -qq
apt-get install -y -qq mosquitto mosquitto-clients

echo "[2/6] installing certificates"
install -d -m 755 /etc/mosquitto/certs
install -m 644 certs/ca.crt     /etc/mosquitto/certs/
install -m 644 certs/server.crt /etc/mosquitto/certs/
install -m 640 certs/server.key /etc/mosquitto/certs/
chown root:mosquitto /etc/mosquitto/certs/server.key

echo "[3/6] writing broker config"
cat > /etc/mosquitto/conf.d/radiator.conf <<'EOF'
# ---------------------------------------------------------------------
# Radiator monitoring broker
# ---------------------------------------------------------------------

# Ubuntu's /etc/mosquitto/mosquitto.conf already sets persistence,
# persistence_location and log_dest. Setting them again here is a FATAL
# error in Mosquitto 2.0 ("Duplicate persistence_location value"), so only
# the log detail is added.
log_type error
log_type warning
log_type notice

# No plaintext listener. Port 1883 is deliberately not opened: every
# client must use TLS, including the bridge running on this machine.
listener 8883
protocol mqtt

cafile   /etc/mosquitto/certs/ca.crt
certfile /etc/mosquitto/certs/server.crt
keyfile  /etc/mosquitto/certs/server.key

tls_version tlsv1.2

# Clients authenticate with a username and password, not a client
# certificate. Client certs would be stronger, but they mean reissuing and
# reflashing to revoke one node, which is not worth it at this scale.
require_certificate false

allow_anonymous false
password_file /etc/mosquitto/passwd
acl_file /etc/mosquitto/acl

# Keep a node's last reading for a late subscriber, and cap how long a
# disconnected node's queued messages are held.
max_queued_messages 1000
EOF

echo "[4/6] creating users"
# -c creates the file; it must be used only for the first user.
touch /etc/mosquitto/passwd
chmod 600 /etc/mosquitto/passwd

create_user () {
    local user="$1"
    local pass
    pass="$(openssl rand -base64 18 | tr -d '/+=' | head -c 20)"
    mosquitto_passwd -b /etc/mosquitto/passwd "$user" "$pass"
    printf '  %-24s %s\n' "$user" "$pass" >> /root/mqtt-credentials.txt
}

: > /root/mqtt-credentials.txt
echo "MQTT credentials, generated $(date -Is)" >> /root/mqtt-credentials.txt
echo >> /root/mqtt-credentials.txt

create_user "node_apt1_living"
create_user "node_apt2_living"
create_user "bridge"

chown mosquitto:mosquitto /etc/mosquitto/passwd
chmod 600 /root/mqtt-credentials.txt

echo "[5/6] writing access control list"
cat > /etc/mosquitto/acl <<'EOF'
# Each node may publish to its own topics and nothing else. A node that is
# compromised cannot read other apartments' data, cannot impersonate
# another node, and cannot subscribe to anything at all.

user node_apt1_living
topic write heating/apt1/living_room/readings
topic write heating/apt1/living_room/status

user node_apt2_living
topic write heating/apt2/living_room/readings
topic write heating/apt2/living_room/status

# The bridge reads everything and writes nothing.
user bridge
topic read heating/#
EOF

chown mosquitto:mosquitto /etc/mosquitto/acl
chmod 600 /etc/mosquitto/acl

echo "[6/6] opening the firewall and starting"
if command -v ufw >/dev/null 2>&1; then
    ufw allow 8883/tcp || true
fi

systemctl enable mosquitto
systemctl restart mosquitto
sleep 2
systemctl --no-pager --lines=5 status mosquitto || true

echo
echo "======================================================================"
echo "Credentials written to /root/mqtt-credentials.txt:"
echo
cat /root/mqtt-credentials.txt
echo "======================================================================"
echo
echo "Test from this machine:"
echo "  mosquitto_sub -h <hostname> -p 8883 --cafile certs/ca.crt \\"
echo "      -u bridge -P '<bridge password>' -t 'heating/#' -v"
echo
echo "Then from another terminal:"
echo "  mosquitto_pub -h <hostname> -p 8883 --cafile certs/ca.crt \\"
echo "      -u node_apt1_living -P '<node password>' \\"
echo "      -t heating/apt1/living_room/readings -m '{\"test\":1}'"
