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

case "run":
    // One run of a bundle for `soliton bench`: the timed trials of one operating point on the prompt's token ids
    // (a JSON array), each generated token's time on the harness's clock, reported as one JSON line after
    // "soliton-engine-result ". Progress goes to standard error.
    let opts = options(arguments.dropFirst())
    let usage = "usage: run --bundle <dir.soliton> --prompt-file <tokens.json> --generate N [--trials 1] [--warmup 1] "
        + "[--units cpuAndNeuralEngine|cpuOnly] [--kv surface|host] [--capacity T]"
    guard let bundle = opts["bundle"], let promptFile = opts["prompt-file"], let generate = Int(opts["generate"] ?? ""),
          let trials = Int(opts["trials"] ?? "1"), let warmup = Int(opts["warmup"] ?? "1"),
          let units = RuntimeEngine.Units(rawValue: opts["units"] ?? "cpuAndNeuralEngine"),
          let kv = RuntimeEngine.KVBuffers(rawValue: opts["kv"] ?? "surface")
    else { fail(usage) }
    var capacity: Int?
    if let given = opts["capacity"] {
        guard let value = Int(given), value > 0, value <= Int(UInt32.max) else { fail(usage) }
        capacity = value
    }
    let known: Set = ["bundle", "prompt-file", "generate", "trials", "warmup", "units", "kv", "capacity"]
    if let unknown = opts.keys.sorted().first(where: { !known.contains($0) }) { fail("unknown option --\(unknown); \(usage)") }
    do {
        let total = try BundleRun.trialCount(trials: trials, warmup: warmup)
        let prompt = try JSONDecoder().decode([Int32].self, from: Data(contentsOf: URL(fileURLWithPath: promptFile)))
        let report = try BundleRun.execute(bundle: bundle, prompt: prompt, generate: generate, trials: trials,
                                           warmup: warmup, units: units, kvBuffers: kv, capacity: capacity) { i, t in
            let first = Double(t.tokenTimesNs[0]), last = Double(t.tokenTimesNs[t.tokenTimesNs.count - 1])
            let decode = t.tokenTimesNs.count > 1 ? Double(t.tokenTimesNs.count - 1) / ((last - first) / 1e9) : 0
            let line = "soliton-bench-driver: trial \(i + 1)/\(total)\(t.warmup ? " (warm-up)" : ""): "
                + "TTFT \(String(format: "%.1f", first / 1e6)) ms, decode \(String(format: "%.3f", decode)) tok/s\n"
            FileHandle.standardError.write(Data(line.utf8))
        }
        print(BundleRun.resultPrefix + (try report.json()))
    } catch {
        fail("\(error)")
    }

case "predict":
    // A diagnostic run for placement evidence: signposted predictions, with every call's start and end written
    // to --calls-out on the mach_continuous_time clock.
    let opts = options(arguments.dropFirst())
    guard let model = opts["model"], let units = opts["units"], let name = opts["display-name"],
          let out = opts["calls-out"], let iterations = Int(opts["iterations"] ?? "1000")
    else {
        fail("usage: predict --model <model.mlmodelc> --units <cpuAndNeuralEngine|cpuAndGPU|cpuOnly> "
             + "--display-name <name> --calls-out <calls.json> [--iterations N] [--function F]")
    }
    do {
        var url = URL(fileURLWithPath: model)
        if url.pathExtension != "mlmodelc" {
            url = try MLModel.compileModel(at: url)
        }
        let log = try PredictionRun.run(compiledModel: url, units: units, displayName: name, iterations: iterations,
                                        functionName: opts["function"])
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        try encoder.encode(log).write(to: URL(fileURLWithPath: out))
        print("soliton-bench-driver: \(log.calls.count) predictions as \(name) on \(units)")
    } catch {
        fail("\(error)")
    }

case "plan":
    // The compute plan of one function: per operation, the preferred and supported devices and estimated cost.
    let opts = options(arguments.dropFirst())
    guard let model = opts["model"], let out = opts["out"] else {
        fail("usage: plan --model <model.mlmodelc> --out <plan.json> [--units cpuAndNeuralEngine] [--function F]")
    }
    do {
        let operations = try await ComputePlanReport.operations(compiledModel: URL(fileURLWithPath: model),
                                                                units: opts["units"] ?? "cpuAndNeuralEngine",
                                                                functionName: opts["function"])
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        try encoder.encode(operations).write(to: URL(fileURLWithPath: out))
        print("soliton-bench-driver: plan of \(opts["function"] ?? "main"): \(operations.count) operations")
    } catch {
        fail("\(error)")
    }

case "residency":
    // Wired memory while a model's functions are loaded one after another, each kept loaded (EXP-0017).
    let opts = options(arguments.dropFirst())
    guard let model = opts["model"], let functions = opts["functions"]?.split(separator: ",").map(String.init),
          let out = opts["out"]
    else {
        fail("usage: residency --model <model.mlmodelc> --functions <f1,f2,...> --out <steps.json> "
             + "[--units cpuAndNeuralEngine] [--settle seconds]")
    }
    do {
        let steps = try Residency.run(compiledModel: URL(fileURLWithPath: model), functions: functions,
                                      units: opts["units"] ?? "cpuAndNeuralEngine",
                                      settle: Double(opts["settle"] ?? "3") ?? 3)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        try encoder.encode(steps).write(to: URL(fileURLWithPath: out))
        for step in steps {
            print("soliton-bench-driver: \(step.event) \(step.function ?? "-"): wired \(step.wiredBytes) B, "
                  + "footprint \(step.footprintBytes) B, \(String(format: "%.3f", step.seconds)) s")
        }
    } catch {
        fail("\(error)")
    }

case nil:
    // With no subcommand, the driver reports the runtime it links.
    let linked = BenchCore.runtimeABIVersion
    guard linked == BenchCore.expectedABIVersion else {
        fail("runtime ABI \(linked), expected \(BenchCore.expectedABIVersion)")
    }
    print("soliton-bench-driver: runtime ABI \(linked)")

case let unknown?:
    fail("unknown command \(unknown); the commands are env, run, predict, plan and residency")
}
