import CoreML
import Foundation
import SolitonBenchCore

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data("soliton-bench-driver: \(message)\n".utf8))
    exit(1)
}

/// `--name value` pairs after the subcommand.
func options(_ arguments: ArraySlice<String>) -> [String: String] {
    var result: [String: String] = [:]
    var rest = arguments.makeIterator()
    while let key = rest.next() {
        guard key.hasPrefix("--"), let value = rest.next() else { fail("expected --name value pairs, got \(key)") }
        result[String(key.dropFirst(2))] = value
    }
    return result
}

let arguments = CommandLine.arguments.dropFirst()
switch arguments.first {
case "env":
    // The machine state the harness records with every run.
    do {
        print(try EnvironmentSnapshot.current().json())
    } catch {
        fail("cannot encode the environment: \(error)")
    }

case "predict":
    // A diagnostic run for placement evidence: signposted predictions, with every call's start and end written
    // to --calls-out on the mach_continuous_time clock.
    let opts = options(arguments.dropFirst())
    guard let model = opts["model"], let units = opts["units"], let name = opts["display-name"],
          let out = opts["calls-out"], let iterations = Int(opts["iterations"] ?? "1000")
    else {
        fail("usage: predict --model <model.mlmodelc> --units <cpuAndNeuralEngine|cpuAndGPU|cpuOnly> "
             + "--display-name <name> --calls-out <calls.json> [--iterations N]")
    }
    do {
        var url = URL(fileURLWithPath: model)
        if url.pathExtension != "mlmodelc" {
            url = try MLModel.compileModel(at: url)
        }
        let log = try PredictionRun.run(compiledModel: url, units: units, displayName: name, iterations: iterations)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        try encoder.encode(log).write(to: URL(fileURLWithPath: out))
        print("soliton-bench-driver: \(log.calls.count) predictions as \(name) on \(units)")
    } catch {
        fail("\(error)")
    }

default:
    // Workloads arrive with the bench driver step; until then the driver reports the runtime it links.
    let linked = BenchCore.runtimeABIVersion
    guard linked == BenchCore.expectedABIVersion else {
        fail("runtime ABI \(linked), expected \(BenchCore.expectedABIVersion)")
    }
    print("soliton-bench-driver: runtime ABI \(linked)")
}
