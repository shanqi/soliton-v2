import Foundation
import SolitonBenchCore

// Workloads arrive with the bench driver step; until then the driver reports the runtime it links.
let linked = BenchCore.runtimeABIVersion
guard linked == BenchCore.expectedABIVersion else {
    FileHandle.standardError.write(
        Data("soliton-bench-driver: runtime ABI \(linked), expected \(BenchCore.expectedABIVersion)\n".utf8))
    exit(1)
}
print("soliton-bench-driver: runtime ABI \(linked)")
