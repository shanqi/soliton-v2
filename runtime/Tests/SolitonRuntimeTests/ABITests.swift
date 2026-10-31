import CSoliton
import SolitonRuntime
import Testing

@Test func abiVersionMatchesHeader() {
    #expect(SolitonRuntime.abiVersion == SOLITON_ABI_VERSION)
}

@Test func statusCodesAreStable() {
    let codes: [(soliton_status, Int)] = [
        (SOLITON_OK, 0), (SOLITON_E_INVALID, 1), (SOLITON_E_IO, 2), (SOLITON_E_FORMAT, 3),
        (SOLITON_E_UNSUPPORTED_OS, 4), (SOLITON_E_RESIDENCY, 5), (SOLITON_E_RUNTIME, 6),
        (SOLITON_E_CAPACITY, 7), (SOLITON_E_MEMORY, 8),
    ]
    for (status, raw) in codes {
        #expect(Int(status.rawValue) == raw)
    }
}
