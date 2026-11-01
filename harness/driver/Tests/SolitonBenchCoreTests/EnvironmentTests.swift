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

@Test func residencyReadingsAreNonZero() {
    #expect(Residency.wiredBytes() > 0)
    #expect(Residency.footprintBytes() > 0)
}
