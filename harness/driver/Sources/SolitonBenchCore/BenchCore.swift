import CSoliton

/// Harness-owned measurement core: the timed trials of one bundle run (`BundleRun`), the engine that runs a bundle
/// through the runtime's C ABI (`RuntimeEngine`), and the process and machine readings that go with a run.
public enum BenchCore {
    /// The runtime C ABI version this driver was built against.
    public static let expectedABIVersion: UInt32 = SOLITON_ABI_VERSION

    /// The C ABI version of the linked runtime.
    public static var runtimeABIVersion: UInt32 { soliton_abi_version() }
}
