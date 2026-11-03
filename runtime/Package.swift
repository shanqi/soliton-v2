// swift-tools-version: 6.0
import PackageDescription

// The Soliton runtime executes bundles and stays model-agnostic. CSoliton is its C ABI (the header, implemented by
// SolitonRuntime), used by the harness's bench driver; libsoliton.dylib is the same ABI for the Python binding and
// other languages.
let package = Package(
    name: "SolitonRuntime",
    platforms: [.macOS(.v15)],
    products: [
        .library(name: "SolitonRuntime", targets: ["SolitonRuntime"]),
        .library(name: "CSoliton", targets: ["CSoliton", "SolitonRuntime"]),
        .library(name: "soliton", type: .dynamic, targets: ["CSoliton", "SolitonRuntime"]),
    ],
    targets: [
        .target(name: "CSoliton"),
        .target(name: "SolitonRuntime", dependencies: ["CSoliton"]),
        .testTarget(name: "SolitonRuntimeTests", dependencies: ["SolitonRuntime", "CSoliton"],
                    resources: [.copy("Fixtures")]),
    ]
)
