import Foundation
import SolitonBenchCore
import Testing

@Test func environmentSnapshotUsesTheRecordVocabulary() throws {
    let snapshot = EnvironmentSnapshot.current()
    #expect(["nominal", "fair", "serious", "critical"].contains(snapshot.thermalState))
    let decoded = try JSONSerialization.jsonObject(with: Data(try snapshot.json().utf8)) as? [String: Any]
    #expect(decoded?["thermal_state"] as? String == snapshot.thermalState)
    #expect(decoded?["low_power_mode"] as? Bool == snapshot.lowPowerMode)
}

@Test func environmentSnapshotNamesTheBinaryThatRan() throws {
    // `env` gives the sha256 of the executable that answered, so a run can be tied to the driver build that made it
    let file = FileManager.default.temporaryDirectory.appendingPathComponent("soliton-driver-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: file) }
    try Data("abc".utf8).write(to: file)
    #expect(EnvironmentSnapshot.fileSHA256(file)
            == "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
    #expect(EnvironmentSnapshot.fileSHA256(file.appendingPathExtension("none")) == nil)
    let snapshot = EnvironmentSnapshot.current()
    #expect(snapshot.driverSHA256 == EnvironmentSnapshot.executableSHA256)
    let named = Bundle.main.executableURL ?? URL(fileURLWithPath: CommandLine.arguments[0])
    #expect(snapshot.driverSHA256 == EnvironmentSnapshot.fileSHA256(named), "\(named.path)")
    let decoded = try JSONSerialization.jsonObject(with: Data(try snapshot.json().utf8)) as? [String: Any]
    #expect(decoded?["driver_sha256"] as? String == snapshot.driverSHA256)
}

@Test func residencyReadingsAreNonZero() {
    #expect(Residency.wiredBytes() > 0)
    #expect(Residency.footprintBytes() > 0)
}
