# iPhone acceptance

Target: owner's iPhone XS Max running iOS 16 or later. Use Xcode to run the debug app; select the phone's exact OS and available storage first.

- Build with Xcode for iPhoneOS; sign with the owner's personal or organization team. No signing secrets are committed.
- Begin with online mode. FP32 is the only host-passing candidate and may exceed the available process memory threshold; do not bypass the guard. All tested compressed candidates failed the vision gate. Import a compact offline candidate only after it passes host parity.
- Run the real-image app verification. Input tensor max error must satisfy 1e-6 absolute/relative; FP32 vision reference is 0.002/0.002; FP16 candidate smoke gate is 0.02/0.02 with exact bilingual captions. Report actual maximum errors, not only the threshold.
- Capture camera and choose several independent photos. Verify both languages, AVSpeechSynthesizer, rotation, cancellation and offline-only behavior. Test airplane mode explicitly; never send an image in offline-only mode.
- Measure cold/steady latency, peak memory and thermal behavior using Xcode Instruments and repeated runs. A process-memory guard is a heuristic, not proof of safety.
- Test production quality on the original held-out dataset and compare CIDEr/BLEU/ROUGE and exact captions. Quantized artifacts must pass their own tests.
- Install failures, compiler warnings, OS-specific Core ML support, accuracy changes and memory failures are blockers, not successes.

Model import requires a trusted bundle from the owner's exporter. The SHA-256 manifest is not a digital signature. Never distribute unpublished checkpoint weights without owner authorization.

## Online device smoke test

1. Run `scripts/iphone-device.sh --check` and confirm a valid development identity plus compatible physical destination; build/install/run through Xcode or the explicitly selected script target.
2. Run `scripts/online-server.sh --check`, then use `--lan MAC_IPV4 IPHONE_IPV4` on the same trusted private Wi-Fi. On the iPhone, open the health URL in Safari, allow local network access, and enter the exact /caption URL in BiCap Debug.
3. Try one photo from Photos in EN and VI; compare both captions with the Mac reference for that same photo (app normalizes photo size/JPEG, which can change the input). Capture a new camera image and repeat. Record app total duration separately from server inference duration.
4. Cancel an in-flight request; then retry. Disable Wi-Fi and confirm online failure is visible, not silently switched to offline. Confirm offline-only without a verified model is unavailable and makes no server request.
5. Record iOS version, device model, signing/install result, each observed result and latency; mark anything untested PENDING. Stop the development server after acceptance.

Do not treat an IP-filtered cleartext server as a production deployment. Release requires HTTPS and a separately designed authentication/access policy.
