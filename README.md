# BiCap iOS (`bicap-ios`)

[![iOS CI](https://github.com/DoDucDat642004/bicap-ios/actions/workflows/ios.yml/badge.svg)](https://github.com/DoDucDat642004/bicap-ios/actions/workflows/ios.yml)

Native SwiftUI iOS 16+ client and reusable `BiCapCore` Swift package for **SwinV2-BiCap V6.3**, combining FastAPI v1 online captioning with on-device 5-graph Apple Core ML (`MLProgram`) offline inference, camera/Photos input, and bilingual `AVSpeechSynthesizer` playback.

## Architecture & Hardware Status

- **Online Mode**: Connects to an HTTPS FastAPI `/caption` endpoint (or an RFC1918 peer-locked private-LAN development server in Debug builds), reporting both server inference time and total app-side round-trip latency with cancellation support.
- **Offline-Only Mode (`BiCapCore`)**: Imports a SHA-256-verified Core ML package into private app storage (excluded from iCloud backup, automatically purging superseded UUID bundle imports), caches compiled `.mlmodelc` graphs under `Application Support/BiCapCompiled/<fingerprint>`, and executes Pillow-compatible `384×384` bicubic RGB preprocessing (`Raster.swift`), staged Core ML execution (`CoreMLRunner.swift`), KV-cached beam search (`BeamSearch.swift`), and decode-only SentencePiece (`SentencePiece.swift`) with zero network fallback.
- **iPhone XS Max (A12) Precision Gate**: FP32 (`1.668 GiB`) passes all `10/10` Mac host Swift tests (`0.0` raster error, `0.0002951622` vision max abs error, exact EN/VI captions) but is guarded by `os_proc_available_memory` on low-RAM devices. Full FP16, mixed `linear_conv` FP16, and W8A32 INT8 exceeded the `0.02` vision tolerance and remain unapproved—use **Online** mode (supporting both `/caption` and reverse-proxy `/<prefix>/caption` endpoints) on iPhone XS Max until a compact candidate clears both host and device gates.

## Build & Host Swift Tests

The `BiCapCoreTests` suite supports both **Xcode `XCTest`** and standalone **macOS Command Line Tools (`Swift Testing`)**, so `swift test` runs out of the box even without opening Xcode. For iOS app builds on device or unsigned iPhoneOS ARM64 verification, install full `Xcode.app`:

```sh
xcodebuild -project BiCap.xcodeproj -scheme BiCap -configuration Debug -destination 'generic/platform=iOS' CODE_SIGNING_ALLOWED=NO build
```

From the repository root, run the seven host tests that need no model or server. Three integration tests are skipped unless their inputs are configured.

```sh
swift test -j 2
```

For the tokenizer, raster and Core ML tests, export the bundles first in [bicap-image-captioning](https://github.com/DoDucDat642004/bicap-image-captioning). The example assumes sibling clones. Set `BICAP_DEPLOYMENT` to the absolute deployment directory for a different layout.

```sh
deployment="${BICAP_DEPLOYMENT:-$PWD/../bicap-image-captioning/deployment}"
export BICAP_ANDROID_FIXTURE="$deployment/models/onnx_scst_v63_android"
export BICAP_IOS_BUNDLE="$deployment/models/coreml_scst_v63_ios_fp32"
swift test -j 2
```

To exercise the live API, run `bash scripts/online-server.sh --loopback` in a separate terminal from the iOS root. Use the same deployment directory and prepare the PyTorch checkpoint first. In the terminal with the bundle variables above, run

~~~sh
export BICAP_LIVE_ENDPOINT="http://127.0.0.1:8000/caption"
export BICAP_LIVE_IMAGE="$BICAP_ANDROID_FIXTURE/fixtures/fixture-00.png"
swift test -j 2
~~~

The [live test](Tests/BiCapCoreTests/CoreTests.swift) checks both English and Vietnamese against the first Android fixture when configured. Stop the local server with Ctrl+C. Host tests do not measure iPhone latency or memory use.

## Physical iPhone & Peer-Locked LAN Preflight

Both helper scripts auto-detect `/Applications/Xcode.app/Contents/Developer` even when `xcode-select -p` points to Command Line Tools:

```sh
# 1. Inspect connected iPhones, X.509 Apple Development TEAM_IDs, and unsigned ARM64 build readiness
bash scripts/iphone-device.sh --check

# 2. Verify prepared V6.3 model bundle hashes and LAN interface/port readiness without starting a listener
bash scripts/online-server.sh --check
bash scripts/online-server.sh --check-lan auto 192.168.1.45
```

- **Signed USB Install**: Select your Apple Development team in Xcode, or run `BICAP_BUNDLE_ID=com.yourteam.bicap bash scripts/iphone-device.sh --install <DEVICE_UDID> <TEAM_ID> --provision`.
- **Peer-Locked LAN Server**: On trusted private Wi-Fi, start the server bound solely to your Mac's active Wi-Fi IPv4 and locked to your iPhone's Wi-Fi IPv4:
  ```sh
  bash scripts/online-server.sh --lan auto 192.168.1.45
  ```
  Verify `http://<MAC_IPV4>:8000/health` in iPhone Safari (granting Local Network permission), then set `http://<MAC_IPV4>:8000/caption` in the Debug app. Release builds require HTTPS.

## Offline Bundle Import & Device Acceptance

`scripts/online-server.sh` resolves the core deployment directory from `$BICAP_DEPLOYMENT`, sibling `../bicap-image-captioning/deployment`, or sibling `../Image-Caption-EN-VN/deployment` automatically.

Export and diagnose Core ML bundles using `deployment/export_ios_bundle.py` and `deployment/diagnose_coreml.py` in [bicap-image-captioning](https://github.com/DoDucDat642004/bicap-image-captioning), then follow the full checklist in [docs/DEVICE-ACCEPTANCE.md](docs/DEVICE-ACCEPTANCE.md).
