import CSoliton

/// Entry point of the Soliton runtime. Bundle loading, sessions and step execution arrive in M1.
public enum SolitonRuntime {
    /// The C ABI version this build implements.
    public static var abiVersion: UInt32 { soliton_abi_version() }
}
