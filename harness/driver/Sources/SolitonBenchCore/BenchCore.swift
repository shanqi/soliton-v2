import CSoliton

/// Harness-owned measurement core. Workloads, timing and record writing arrive with the bench driver.
public enum BenchCore {
    /// The runtime C ABI version this driver was built against.
    public static let expectedABIVersion: UInt32 = SOLITON_ABI_VERSION

    /// The C ABI version of the linked runtime.
    public static var runtimeABIVersion: UInt32 { soliton_abi_version() }
}
