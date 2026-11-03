/// An error the runtime reports: the C ABI status it maps to, and a message that names the step, component,
/// function and model where it arose.
public struct SolitonError: Error, CustomStringConvertible, Equatable {
    /// The C ABI's status codes (`soliton_status`), less `SOLITON_OK`.
    public enum Kind: UInt32, Sendable {
        case invalid = 1, io, format, unsupportedOS, residency, runtime, capacity, memory
    }

    public let kind: Kind
    public let message: String

    public init(_ kind: Kind, _ message: String) {
        self.kind = kind
        self.message = message
    }

    public var description: String { message }

    static func invalid(_ message: String) -> SolitonError { SolitonError(.invalid, message) }
    static func io(_ message: String) -> SolitonError { SolitonError(.io, message) }
    static func format(_ message: String) -> SolitonError { SolitonError(.format, message) }
    static func runtime(_ message: String) -> SolitonError { SolitonError(.runtime, message) }
    static func capacity(_ message: String) -> SolitonError { SolitonError(.capacity, message) }

    /// The same error with `context` before its message ("sb00.decode_t8192: …").
    func within(_ context: String) -> SolitonError { SolitonError(kind, "\(context): \(message)") }
}
