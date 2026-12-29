# BiCap iOS (`bicap-ios`)

[![iOS CI](https://github.com/DoDucDat642004/bicap-ios/actions/workflows/ios.yml/badge.svg)](https://github.com/DoDucDat642004/bicap-ios/actions/workflows/ios.yml)

Native SwiftUI iOS 16+ client and reusable `BiCapCore` Swift package for **SwinV2-BiCap V6.3**, combining FastAPI v1 online captioning with on-device 5-graph Apple Core ML (`MLProgram`) offline inference, camera/Photos input, and bilingual `AVSpeechSynthesizer` playback.

## Architecture & Hardware Status

- **Online Mode**: Connects to an HTTPS FastAPI `/caption` endpoint (or an RFC1918 peer-locked private-LAN development server in Debug builds), reporting both server inference time and total app-side round-trip latency with cancellation support.
- **Offline-Only Mode (`BiCapCore`)**: Imports a SHA-256-verified Core ML package into private app storage (excluded from iCloud backup, automatically purging superseded UUID bundle imports), caches compiled `.mlmodelc` graphs under `Application Support/BiCapCompiled/<fingerprint>`, and executes Pillow-compatible `384×384` bicubic RGB preprocessing (`Raster.swift`), staged Core ML execution (`CoreMLRunner.swift`), KV-cached beam search (`BeamSearch.swift`), and decode-only SentencePiece (`SentencePiece.swift`) with zero network fallback.
- **iPhone XS Max (A12) Precision Gate**: FP32 (`1.668 GiB`) passes all `10/10` Mac host Swift tests (`0.0` raster error, `0.0002951622` vision max abs error, exact EN/VI captions) but is guarded by `os_proc_available_memory` on low-RAM devices. Full FP16, mixed `linear_conv` FP16, and W8A32 INT8 exceeded the `0.02` vision tolerance and remain unapproved—use **Online** mode (supporting both `/caption` and reverse-proxy `/<prefix>/caption` endpoints) on iPhone XS Max until a compact candidate clears both host and device gates.

## Build & Host Swift Tests

`BiCapCoreTests` (`10/10` tests) supports both **Xcode `XCTest`** and standalone **macOS Command Line Tools (`Swift Testing`)**, so `swift test` runs out of the box even without opening Xcode. For iOS app builds on device or unsigned iPhoneOS ARM64 verification, install full `Xcode.app`:

```sh
xcodebuild -project BiCap.xcodeproj -scheme BiCap -configuration Debug -destination 'generic/platform=iOS' CODE_SIGNING_ALLOWED=NO build
```

Run the `BiCapCore` Swift test suite (including optional real Core ML bundle and live HTTP parity tests when environment paths are set):

```sh
export BICAP_ANDROID_FIXTURE="$HOME/GitHub-Workspace/repositories/Image-Caption-EN-VN/deployment/models/onnx_scst_v63_android"
export BICAP_IOS_BUNDLE="$HOME/GitHub-Workspace/repositories/Image-Caption-EN-VN/deployment/models/coreml_scst_v63_ios_fp32"
swift test -j 2
```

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
