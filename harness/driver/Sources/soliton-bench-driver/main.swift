import Foundation
import SolitonBenchCore

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data("soliton-bench-driver: \(message)\n".utf8))
    exit(1)
}

// `env` prints the machine state the harness records; workloads arrive with the bench driver step.
if CommandLine.arguments.dropFirst().first == "env" {
    do {
        print(try EnvironmentSnapshot.current().json())
    } catch {
        fail("cannot encode the environment: \(error)")
    }
    exit(0)
}

let linked = BenchCore.runtimeABIVersion
guard linked == BenchCore.expectedABIVersion else {
    fail("runtime ABI \(linked), expected \(BenchCore.expectedABIVersion)")
}
print("soliton-bench-driver: runtime ABI \(linked)")
