import CSoliton

/// The Soliton runtime (design/11-runtime.md): it runs a bundle's step programs on Core ML, model-agnostic.
/// `Runtime` opens a bundle and `Session` runs its programs; the C ABI (`soliton.h`) wraps both.
public enum SolitonRuntime {
    /// The C ABI version this build implements.
    public static var abiVersion: UInt32 { soliton_abi_version() }
}
