#!/usr/bin/env bash
# Integration tests for the deployed system. Run ON THE VIRTUAL MACHINE:
#
#     sudo bash integration_tests.sh | tee integration_results.txt
#
# Nothing here changes the stored data. The one test message that would be
# written if the access control list were broken carries node_id "acl_test"
# and a timestamp in the year 2000, so it is easy to find and delete.
#
# It reads the MQTT passwords from /root/mqtt-credentials.txt and the
# Supabase URL and PUBLISHABLE key from the heatmonitor unit file.

set -u
HOST="${HOST:-130.225.39.104}"
CA=/etc/mosquitto/certs/ca.crt
CREDS=/root/mqtt-credentials.txt
UNIT=/etc/systemd/system/heatmonitor.service

pass=0; fail=0
ok()   { echo "PASS  $1"; pass=$((pass+1)); }
bad()  { echo "FAIL  $1"; fail=$((fail+1)); }
check(){ if eval "$2"; then ok "$1"; else bad "$1"; fi; }

[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
pw()   { awk -v u="$1" '$1==u {print $2}' "$CREDS"; }
N1=node_apt1_living; N1P="$(pw $N1)"
N2=node_apt2_living; N2P="$(pw $N2)"
URL="$(grep -oP 'SUPABASE_URL=\K\S+' "$UNIT")"
KEY="$(grep -oP 'SUPABASE_KEY=\K\S+' "$UNIT")"
H=(-H "apikey: $KEY" -H "Content-Type: application/json")

echo "Integration tests, $(date -Is), broker $HOST"
echo "------------------------------------------------------------"

echo "## Broker: transport and authentication"
check "IT1  plain MQTT on port 1883 is refused" \
  "! timeout 8 mosquitto_pub -h $HOST -p 1883 -t test -m x 2>/dev/null"
check "IT2  TLS without credentials is refused" \
  "! timeout 8 mosquitto_pub -h $HOST -p 8883 --cafile $CA -t test -m x 2>/dev/null"
check "IT3  wrong password is refused" \
  "! timeout 8 mosquitto_pub -h $HOST -p 8883 --cafile $CA -u $N1 -P wrong -t heating/apt1/living_room/status -m x 2>/dev/null"
check "IT4  broker is rejected when checked against the public CAs" \
  "! timeout 8 mosquitto_pub -h $HOST -p 8883 --capath /etc/ssl/certs -u $N1 -P '$N1P' -t heating/apt1/living_room/status -m x 2>/dev/null"
check "IT5  TLS 1.1 handshake is refused" \
  "! echo | timeout 8 openssl s_client -connect $HOST:8883 -tls1_1 -cipher 'DEFAULT:@SECLEVEL=0' >/dev/null 2>&1"
check "IT6  TLS 1.2 handshake succeeds and the certificate verifies against the project CA" \
  "echo | timeout 8 openssl s_client -connect $HOST:8883 -tls1_2 -CAfile $CA 2>/dev/null | grep -q 'Verify return code: 0'"
P=$(echo | timeout 8 openssl s_client -connect $HOST:8883 -CAfile $CA 2>/dev/null | grep -m1 -oP 'Protocol\s*:\s*\K\S+|New, \K[^,]+')
echo "      negotiated by default: ${P:-unknown}"

echo "## Broker: access control"
check "IT7  node credentials connect and publish to the node's own status topic" \
  "timeout 8 mosquitto_pub -h $HOST -p 8883 --cafile $CA -u $N1 -P '$N1P' -t heating/apt1/living_room/status -m online -q 1"
check "IT8  node credentials receive nothing when subscribing to heating/# (40 s)" \
  "[ -z \"\$(timeout 45 mosquitto_sub -h $HOST -p 8883 --cafile $CA -u $N1 -P '$N1P' -t 'heating/#' -C 1 -W 40 2>/dev/null)\" ]"
timeout 8 mosquitto_pub -h $HOST -p 8883 --cafile $CA -u $N2 -P "$N2P" -q 1 \
  -t heating/apt1/living_room/readings \
  -m '{"node_id":"acl_test","apartment":"apt1","room":"living_room","measured_at":"2000-01-01T00:00:00Z","supply_c":40,"return_c":30}' 2>/dev/null
sleep 20   # longer than the bridge's 10 s batch interval
n=$(curl -s "${H[@]}" "$URL/rest/v1/readings?node_id=eq.acl_test&select=id" | grep -o '"id"' | wc -l)
check "IT9  apt2's node cannot publish on apt1's topic (nothing reached the database)" "[ $n -eq 0 ]"

echo "## Bridge"
check "IT10 bridge service is running" "systemctl is-active --quiet radiator-bridge"
timeout 8 mosquitto_pub -h $HOST -p 8883 --cafile $CA -u $N1 -P "$N1P" -q 1 \
  -t heating/apt1/living_room/readings -m 'this is not json' 2>/dev/null
sleep 3
check "IT11 bridge logs and drops a malformed message instead of crashing" \
  "journalctl -u radiator-bridge --since '-1 min' | grep -q 'unparseable' && systemctl is-active --quiet radiator-bridge"
last=$(curl -s "${H[@]}" "$URL/rest/v1/readings?select=measured_at&order=measured_at.desc&limit=1" | grep -oP '"measured_at":"\K[^"]+')
age=$(( $(date +%s) - $(date -d "$last" +%s) ))
echo "      newest reading in the database: $last (${age} s old)"
check "IT12 newest reading in the database is less than 2 minutes old" "[ $age -lt 120 ]"

echo "## Database: row level security with the publishable key"
id=$(curl -s "${H[@]}" "$URL/rest/v1/readings?select=id&order=id.desc&limit=1" | grep -oP '"id":\K[0-9]+')
r=$(curl -s "${H[@]}" -H "Prefer: return=representation" -X PATCH "$URL/rest/v1/readings?id=eq.$id" -d '{"supply_c":0}')
check "IT13 publishable key cannot update a reading" "[ \"$r\" = '[]' ] || echo \"$r\" | grep -qi 'denied\|policy\|401\|403'"
r=$(curl -s "${H[@]}" -H "Prefer: return=representation" -X DELETE "$URL/rest/v1/readings?id=eq.$id")
check "IT14 publishable key cannot delete a reading" "[ \"$r\" = '[]' ] || echo \"$r\" | grep -qi 'denied\|policy\|401\|403'"
still=$(curl -s "${H[@]}" "$URL/rest/v1/readings?id=eq.$id&select=id" | grep -c "\"id\":$id")
check "IT15 the reading is unchanged afterwards" "[ $still -eq 1 ]"
code=$(curl -s -o /dev/null -w '%{http_code}' "${H[@]}" -X POST "$URL/rest/v1/detections" \
  -d '{"scored_at":"2000-01-01T00:00:00Z","radiator_id":"acl_test","method":"z_score","state":"fault"}')
check "IT16 publishable key cannot write a detection result (HTTP $code)" "[ $code = 401 ] || [ $code = 403 ]"
code=$(curl -s -o /dev/null -w '%{http_code}' "${H[@]}" "$URL/rest/v1/detection_status?select=method,state")
check "IT17 publishable key can read detection_status (HTTP $code)" "[ $code = 200 ]"

echo "## Live scorer"
check "IT18 scorer timer is active" "systemctl is-active --quiet radiator-scorer.timer"
newest=$(curl -s "${H[@]}" "$URL/rest/v1/detections?select=scored_at&order=scored_at.desc&limit=1" | grep -oP '"scored_at":"\K[^"]+')
sage=$(( $(date +%s) - $(date -d "$newest" +%s) ))
echo "      newest detection: $newest (${sage} s old)"
check "IT19 newest detection result is less than 3 minutes old" "[ $sage -lt 180 ]"

echo "## Website"
check "IT20 website service is running" "systemctl is-active --quiet heatmonitor"
page=$(curl -s http://localhost:8080/; curl -s http://localhost:8080/script.js)
check "IT21 the page and its script do not contain the database key" "! echo \"\$page\" | grep -q 'sb_publishable\|sb_secret\|$KEY'"
check "IT22 /api/status reports the node as live" "curl -s http://localhost:8080/api/status | grep -q '\"live_sensors\": *true'"
check "IT23 /api/analysis returns a result from the live detectors" \
  "curl -s 'http://localhost:8080/api/analysis?radiator_id=rad_living' | grep -q '\"model_connected\": *true'"

echo "## Hardening"
check "IT24 bridge, scorer and website run as user radiator" \
  "[ \"\$(systemctl show -p User --value radiator-bridge)\" = radiator ] && [ \"\$(systemctl show -p User --value radiator-scorer)\" = radiator ] && [ \"\$(systemctl show -p User --value heatmonitor)\" = radiator ]"
check "IT25 broker private key has mode 640" "[ \"\$(stat -c %a /etc/mosquitto/certs/server.key)\" = 640 ]"
check "IT26 unit files holding keys are readable by root only" \
  "( for f in /etc/systemd/system/{radiator-bridge,radiator-scorer,heatmonitor}.service; do [ \"\$(stat -c %a \$f)\" = 600 ] || exit 1; done )"

echo "------------------------------------------------------------"
echo "passed $pass, failed $fail"
