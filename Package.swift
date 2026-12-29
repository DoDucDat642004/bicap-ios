// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "BiCapCore",
    platforms: [.iOS(.v16), .macOS(.v14)],
    products: [.library(name: "BiCapCore", targets: ["BiCapCore"])],
    targets: [
        .target(name: "BiCapCore"),
        .testTarget(name: "BiCapCoreTests", dependencies: ["BiCapCore"])
    ]
)
