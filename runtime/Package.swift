// swift-tools-version: 6.0
import PackageDescription

// The Soliton runtime executes bundles and stays model-agnostic. CSoliton is its C ABI, used by the
// Python binding and by the harness's bench driver.
let package = Package(
    name: "SolitonRuntime",
    platforms: [.macOS(.v15)],
    products: [
        .library(name: "SolitonRuntime", targets: ["SolitonRuntime"]),
        .library(name: "CSoliton", targets: ["CSoliton"]),
    ],
    targets: [
        .target(name: "CSoliton"),
        .target(name: "SolitonRuntime", dependencies: ["CSoliton"]),
        .testTarget(name: "SolitonRuntimeTests", dependencies: ["SolitonRuntime", "CSoliton"]),
    ]
)
