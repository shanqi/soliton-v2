// swift-tools-version: 6.0
import PackageDescription

// Harness-owned timing, workloads and record writing (SolitonBenchCore) and the macOS CLI driver.
// The driver reaches the runtime only through its C ABI (CSoliton).
let package = Package(
    name: "SolitonBenchDriver",
    platforms: [.macOS(.v15)],
    products: [
        .library(name: "SolitonBenchCore", targets: ["SolitonBenchCore"]),
        .executable(name: "soliton-bench-driver", targets: ["soliton-bench-driver"]),
    ],
    dependencies: [.package(path: "../../runtime")],
    targets: [
        .target(name: "SolitonBenchCore", dependencies: [.product(name: "CSoliton", package: "runtime")]),
        .executableTarget(name: "soliton-bench-driver", dependencies: ["SolitonBenchCore"]),
        .testTarget(name: "SolitonBenchCoreTests", dependencies: ["SolitonBenchCore"]),
    ]
)
