#!/usr/bin/env bash
# Check or install on one explicitly selected iPhone. No account credentials.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd -P)"
bundle_id="${BICAP_BUNDLE_ID:-com.doducdat.bicap.ios}"

usage() {
  echo "Usage: $0 --check | --install DEVICE_UDID TEAM_ID [--provision]"
  echo "Optional env: DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer BICAP_BUNDLE_ID=$bundle_id"
}

ensure_xcode() {
  if xcodebuild -version >/dev/null 2>&1; then
    return 0
  fi
  for candidate in /Applications/Xcode.app/Contents/Developer /Applications/Xcode-beta.app/Contents/Developer; do
    if [[ -d "$candidate" ]]; then
      export DEVELOPER_DIR="$candidate"
      echo "Note: active xcode-select is '$(xcode-select -p 2>/dev/null || echo unset)'; auto-using DEVELOPER_DIR=$DEVELOPER_DIR" >&2
      echo "Tip:  persist system-wide with: sudo xcode-select -s \"$DEVELOPER_DIR\"" >&2
      if xcodebuild -version >/dev/null 2>&1; then
        return 0
      fi
    fi
  done
  echo "BLOCKED: full Xcode not active (current: '$(xcode-select -p 2>/dev/null || echo unset)')." >&2
  echo "Run: sudo xcode-select -s /Applications/Xcode.app/Contents/Developer" >&2
  exit 1
}

print_team_ids() {
  local pem
  pem="$(security find-certificate -a -c "Apple Development" -p 2>/dev/null || true)"
  [[ -n "$pem" ]] || return 0
  python3 - "$pem" <<'PY' || true
import re
import subprocess
import sys
certs = re.findall(r"-----BEGIN CERTIFICATE-----.*?-----END CERTIFICATE-----", sys.argv[1], re.S)
teams = []
for cert in certs:
    p = subprocess.run(["openssl", "x509", "-noout", "-subject", "-nameopt", "RFC2253"],
                       input=cert, text=True, capture_output=True)
    if p.returncode == 0:
        ou = re.search(r"(?:^|,)OU=([A-Z0-9]{10})(?:,|$)", p.stdout.strip())
        cn = re.search(r"(?:^|,)CN=([^,]+)", p.stdout.strip())
        if ou:
            entry = f"  TEAM_ID={ou.group(1)}  ({cn.group(1) if cn else 'Apple Development'})"
            if entry not in teams:
                teams.append(entry)
if teams:
    print("Detected Apple Development TEAM_ID(s) (X.509 OU):")
    print("\n".join(teams))
PY
}

case "${1:-}" in
  --check)
    [[ $# -eq 1 ]] || { usage; exit 2; }
    cd "$repo"
    ensure_xcode
    xcodebuild -version
    echo "--- CoreDevice (iOS 17+) ---"
    xcrun devicectl list devices 2>&1 || true
    echo "--- Physical Hardware UDIDs (xctrace) ---"
    xcrun xctrace list devices 2>/dev/null | awk '/^== Devices ==/{p=1;next} /^== Simulators ==/{exit} p && /iPhone|iPad/' || true
    echo "--- Codesigning Identities ---"
    identities="$(security find-identity -v -p codesigning 2>&1 || true)"
    printf '%s\n' "$identities"
    print_team_ids
    echo "--- Xcode Destinations ---"
    destinations="$(xcodebuild -project BiCap.xcodeproj -scheme BiCap -showdestinations 2>&1 || true)"
    printf '%s\n' "$destinations"
    blocked=0
    if ! printf '%s\n' "$identities" | grep -E 'Apple Development:|iPhone Developer:' >/dev/null; then
      echo "BLOCKED: no valid Apple Development signing identity (Xcode -> Settings -> Accounts -> Add Apple ID -> Manage Certificates -> + Apple Development)." >&2
      blocked=1
    fi
    if ! printf '%s\n' "$destinations" | awk '/Destinations incompatible|Ineligible destinations/{exit} /platform:iOS, / && !/placeholder/{found=1} END{exit !found}'; then
      echo "BLOCKED: no compatible physical iOS destination (connect iPhone XS Max via USB, tap Trust This Computer, and enable Settings -> Privacy & Security -> Developer Mode)." >&2
      blocked=1
    fi
    [[ $blocked -eq 0 ]] || exit 1
    echo "Preflight passed; provisioning and installation still require a signed build."
    ;;
  --install)
    [[ $# -eq 3 || $# -eq 4 ]] || { usage; exit 2; }
    device="$2"
    team="$3"
    [[ "$device" =~ ^[A-Fa-f0-9-]{8,64}$ && "$team" =~ ^[A-Z0-9]{10}$ ]] || {
      echo "Use the physical destination UDID from Xcode and your 10-character Team ID (OU)." >&2
      exit 2
    }
    provision=()
    if [[ $# -eq 4 ]]; then
      [[ "$4" == "--provision" ]] || { usage; exit 2; }
      provision=(-allowProvisioningUpdates -allowProvisioningDeviceRegistration)
    fi
    cd "$repo"
    ensure_xcode
    bash "$repo/scripts/iphone-device.sh" --check
    args=(-project BiCap.xcodeproj -scheme BiCap -configuration Debug
          -destination "platform=iOS,id=$device" -derivedDataPath DerivedData/device
          "DEVELOPMENT_TEAM=$team" "PRODUCT_BUNDLE_IDENTIFIER=$bundle_id"
          CODE_SIGNING_ALLOWED=YES -jobs 2)
    if [[ ${#provision[@]} -gt 0 ]]; then args+=("${provision[@]}"); fi
    xcodebuild "${args[@]}" build
    app="$repo/DerivedData/device/Build/Products/Debug-iphoneos/BiCap.app"
    [[ -f "$app/embedded.mobileprovision" ]] || { echo "Missing provisioning profile" >&2; exit 1; }
    codesign --verify --deep --strict "$app"
    if ! xcrun devicectl device install app --device "$device" "$app"; then
      echo "CoreDevice install unavailable for this device/OS; open BiCap.xcodeproj in Xcode and press Cmd+R (signed app built at $app)." >&2
      exit 1
    fi
    xcrun devicectl device process launch --device "$device" "$bundle_id"
    echo "App launched ($bundle_id). Complete the physical-device acceptance checklist; launch is not functional acceptance."
    ;;
  *) usage; exit 2 ;;
esac
