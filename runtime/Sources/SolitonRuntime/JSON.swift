/// A JSON value as a manifest holds it. Numbers keep their source text, so that a document Python's `json` wrote
/// serializes back byte for byte as `json.dumps(value, sort_keys=True)` does, which the content hash needs.
public enum JSON: Equatable, Sendable {
    case null
    case bool(Bool)
    case number(String)
    case string(String)
    case array([JSON])
    case object([String: JSON])

    public subscript(key: String) -> JSON? {
        if case .object(let fields) = self { return fields[key] }
        return nil
    }

    public var string: String? {
        if case .string(let s) = self { return s }
        return nil
    }

    public var double: Double? {
        if case .number(let text) = self { return Double(text) }
        return nil
    }

    /// An integer, or a number with an integral value (`64.0`), as Python's indexing takes either.
    public var int: Int? {
        guard case .number(let text) = self else { return nil }
        if let n = Int(text) { return n }
        if let d = Double(text), d.rounded() == d, let n = Int(exactly: d) { return n }
        return nil
    }

    public var bool: Bool? {
        if case .bool(let b) = self { return b }
        return nil
    }

    public var array: [JSON]? {
        if case .array(let items) = self { return items }
        return nil
    }

    public var object: [String: JSON]? {
        if case .object(let fields) = self { return fields }
        return nil
    }

    /// The value parsed from UTF-8 text, as Python's `json.loads` reads it (NaN and Infinity included).
    public static func parse(_ bytes: [UInt8]) throws -> JSON {
        var parser = Parser(bytes: bytes)
        let value = try parser.value()
        parser.skipSpace()
        guard parser.at == bytes.count else { throw parser.error("extra data") }
        return value
    }

    /// Python's `json.dumps(value, sort_keys=True)`: `", "` and `": "` separators, keys in code-point order, every
    /// character outside printable ASCII escaped, floats as Python's shortest repr.
    public func pythonDumps() -> String {
        var out = ""
        dump(into: &out)
        return out
    }

    private func dump(into out: inout String) {
        switch self {
        case .null: out += "null"
        case .bool(let b): out += b ? "true" : "false"
        case .number(let text): out += JSON.pythonNumber(text)
        case .string(let s): JSON.quote(s, into: &out)
        case .array(let items):
            out += "["
            for (i, item) in items.enumerated() {
                if i > 0 { out += ", " }
                item.dump(into: &out)
            }
            out += "]"
        case .object(let fields):
            out += "{"
            let keys = fields.keys.sorted { $0.unicodeScalars.lexicographicallyPrecedes($1.unicodeScalars) { $0.value < $1.value } }
            for (i, key) in keys.enumerated() {
                if i > 0 { out += ", " }
                JSON.quote(key, into: &out)
                out += ": "
                fields[key]!.dump(into: &out)
            }
            out += "}"
        }
    }

    /// An integer as Python writes it (`-0` is 0); a float as Python's repr, which a document Python wrote already
    /// holds, an overflowing one as `Infinity`.
    static func pythonNumber(_ text: String) -> String {
        if ["NaN", "Infinity", "-Infinity"].contains(text) { return text }
        if text.allSatisfy({ $0 == "-" || $0.isASCII && $0.isNumber }) { return text == "-0" ? "0" : text }
        guard let value = Double(text) else { return text }
        return pythonRepr(value)
    }

    /// A float as Python's `repr` writes it: the shortest digits that read back as the value, in positional notation
    /// when the decimal point falls within 16 digits before or 4 after them, else in exponent notation with at least two
    /// exponent digits.
    static func pythonRepr(_ value: Double) -> String {
        if value.isNaN { return "NaN" }
        if value.isInfinite { return value < 0 ? "-Infinity" : "Infinity" }
        if value == 0 { return value.sign == .minus ? "-0.0" : "0.0" }
        var text = value.magnitude.description              // Swift's shortest digits, in its own notation
        var exponent = 0
        if let e = text.firstIndex(where: { $0 == "e" || $0 == "E" }) {
            exponent = Int(text[text.index(after: e)...]) ?? 0
            text = String(text[..<e])
        }
        let parts = text.split(separator: ".", omittingEmptySubsequences: false)
        var digits = parts.joined()
        var point = parts[0].count + exponent               // the decimal point's place after the first digit
        while digits.first == "0" {
            digits.removeFirst()
            point -= 1
        }
        while digits.last == "0" { digits.removeLast() }
        let sign = value < 0 ? "-" : ""
        if point > -4 && point <= 16 {
            if point <= 0 { return sign + "0." + String(repeating: "0", count: -point) + digits }
            if point >= digits.count { return sign + digits + String(repeating: "0", count: point - digits.count) + ".0" }
            let at = digits.index(digits.startIndex, offsetBy: point)
            return sign + digits[..<at] + "." + digits[at...]
        }
        let e = point - 1, magnitude = String(abs(e))
        let mantissa = digits.count > 1 ? String(digits.first!) + "." + digits.dropFirst() : digits
        return sign + mantissa + "e" + (e < 0 ? "-" : "+") + (magnitude.count < 2 ? "0" + magnitude : magnitude)
    }

    static func quote(_ s: String, into out: inout String) {
        out += "\""
        for scalar in s.unicodeScalars {
            switch scalar {
            case "\"": out += "\\\""
            case "\\": out += "\\\\"
            case "\n": out += "\\n"
            case "\r": out += "\\r"
            case "\t": out += "\\t"
            case "\u{08}": out += "\\b"
            case "\u{0C}": out += "\\f"
            default:
                let v = scalar.value
                if v >= 0x20 && v <= 0x7E {
                    out.unicodeScalars.append(scalar)
                } else if v < 0x10000 {
                    out += hex4(v)
                } else {
                    let u = v - 0x10000
                    out += hex4(0xD800 | (u >> 10)) + hex4(0xDC00 | (u & 0x3FF))
                }
            }
        }
        out += "\""
    }

    private static func hex4(_ v: UInt32) -> String {
        let digits = String(v, radix: 16)
        return "\\u" + String(repeating: "0", count: max(0, 4 - digits.count)) + digits
    }

    struct Parser {
        let bytes: [UInt8]
        var at = 0
        var depth = 0
        /// Nesting past this is refused rather than recursed into, which would overflow a thread's stack first (a
        /// manifest nests a handful of levels).
        static let maxDepth = 100

        func error(_ what: String) -> SolitonError { .format("invalid JSON at byte \(at): \(what)") }

        mutating func skipSpace() {
            while at < bytes.count, [0x20, 0x09, 0x0A, 0x0D].contains(bytes[at]) { at += 1 }
        }

        mutating func value() throws -> JSON {
            skipSpace()
            guard at < bytes.count else { throw error("unexpected end") }
            switch bytes[at] {
            case UInt8(ascii: "{"): return try object()
            case UInt8(ascii: "["): return try array()
            case UInt8(ascii: "\""): return .string(try string())
            case UInt8(ascii: "t"): return try literal("true", .bool(true))
            case UInt8(ascii: "f"): return try literal("false", .bool(false))
            case UInt8(ascii: "n"): return try literal("null", .null)
            case UInt8(ascii: "N"): return try literal("NaN", .number("NaN"))
            case UInt8(ascii: "I"): return try literal("Infinity", .number("Infinity"))
            case UInt8(ascii: "-") where at + 1 < bytes.count && bytes[at + 1] == UInt8(ascii: "I"):
                return try literal("-Infinity", .number("-Infinity"))
            case UInt8(ascii: "-"), UInt8(ascii: "0")...UInt8(ascii: "9"): return try number()
            default: throw error("unexpected character")
            }
        }

        mutating func literal(_ text: String, _ value: JSON) throws -> JSON {
            let utf8 = Array(text.utf8)
            guard at + utf8.count <= bytes.count, Array(bytes[at..<at + utf8.count]) == utf8 else {
                throw error("expected \(text)")
            }
            at += utf8.count
            return value
        }

        mutating func digits() -> Int {
            let start = at
            while at < bytes.count, bytes[at] >= UInt8(ascii: "0"), bytes[at] <= UInt8(ascii: "9") { at += 1 }
            return at - start
        }

        mutating func number() throws -> JSON {
            let start = at
            if bytes[at] == UInt8(ascii: "-") { at += 1 }
            guard at < bytes.count else { throw error("bad number") }
            if bytes[at] == UInt8(ascii: "0") {
                at += 1
            } else if digits() == 0 {
                throw error("bad number")
            }
            if at < bytes.count, bytes[at] == UInt8(ascii: ".") {
                at += 1
                guard digits() > 0 else { throw error("bad fraction") }
            }
            if at < bytes.count, bytes[at] == UInt8(ascii: "e") || bytes[at] == UInt8(ascii: "E") {
                at += 1
                if at < bytes.count, bytes[at] == UInt8(ascii: "+") || bytes[at] == UInt8(ascii: "-") { at += 1 }
                guard digits() > 0 else { throw error("bad exponent") }
            }
            return .number(String(decoding: bytes[start..<at], as: UTF8.self))
        }

        mutating func string() throws -> String {
            at += 1                                         // the opening quote
            var scalars = String.UnicodeScalarView()
            var run = at
            func flush(_ end: Int) { scalars.append(contentsOf: String(decoding: bytes[run..<end], as: UTF8.self).unicodeScalars) }
            while true {
                guard at < bytes.count else { throw error("unterminated string") }
                let c = bytes[at]
                if c == UInt8(ascii: "\"") {
                    flush(at)
                    at += 1
                    return String(scalars)
                }
                if c < 0x20 { throw error("control character in a string") }
                if c != UInt8(ascii: "\\") {
                    at += 1
                    continue
                }
                flush(at)
                at += 1
                guard at < bytes.count else { throw error("unterminated escape") }
                let e = bytes[at]
                at += 1
                switch e {
                case UInt8(ascii: "\""): scalars.append("\"")
                case UInt8(ascii: "\\"): scalars.append("\\")
                case UInt8(ascii: "/"): scalars.append("/")
                case UInt8(ascii: "b"): scalars.append("\u{08}")
                case UInt8(ascii: "f"): scalars.append("\u{0C}")
                case UInt8(ascii: "n"): scalars.append("\n")
                case UInt8(ascii: "r"): scalars.append("\r")
                case UInt8(ascii: "t"): scalars.append("\t")
                case UInt8(ascii: "u"):
                    var v = try hex()
                    if (0xD800..<0xDC00).contains(v) {
                        guard at + 1 < bytes.count, bytes[at] == UInt8(ascii: "\\"), bytes[at + 1] == UInt8(ascii: "u")
                        else { throw error("a lone surrogate") }
                        at += 2
                        let low = try hex()
                        guard (0xDC00..<0xE000).contains(low) else { throw error("a lone surrogate") }
                        v = 0x10000 + ((v - 0xD800) << 10) + (low - 0xDC00)
                    }
                    guard let scalar = Unicode.Scalar(v) else { throw error("a lone surrogate") }
                    scalars.append(scalar)
                default: throw error("bad escape")
                }
                run = at
            }
        }

        mutating func hex() throws -> UInt32 {
            guard at + 4 <= bytes.count, let v = UInt32(String(decoding: bytes[at..<at + 4], as: UTF8.self), radix: 16)
            else { throw error("bad \\u escape") }
            at += 4
            return v
        }

        mutating func nest() throws {
            depth += 1
            guard depth <= Parser.maxDepth else { throw error("nested deeper than \(Parser.maxDepth) levels") }
        }

        mutating func array() throws -> JSON {
            try nest()
            defer { depth -= 1 }
            at += 1
            var items: [JSON] = []
            skipSpace()
            if at < bytes.count, bytes[at] == UInt8(ascii: "]") {
                at += 1
                return .array(items)
            }
            while true {
                items.append(try value())
                skipSpace()
                guard at < bytes.count else { throw error("unterminated array") }
                if bytes[at] == UInt8(ascii: "]") {
                    at += 1
                    return .array(items)
                }
                guard bytes[at] == UInt8(ascii: ",") else { throw error("expected , or ]") }
                at += 1
            }
        }

        mutating func object() throws -> JSON {
            try nest()
            defer { depth -= 1 }
            at += 1
            var fields: [String: JSON] = [:]
            skipSpace()
            if at < bytes.count, bytes[at] == UInt8(ascii: "}") {
                at += 1
                return .object(fields)
            }
            while true {
                skipSpace()
                guard at < bytes.count, bytes[at] == UInt8(ascii: "\"") else { throw error("expected a key") }
                let key = try string()
                skipSpace()
                guard at < bytes.count, bytes[at] == UInt8(ascii: ":") else { throw error("expected :") }
                at += 1
                fields[key] = try value()                  // a repeated key keeps its last value, as in Python
                skipSpace()
                guard at < bytes.count else { throw error("unterminated object") }
                if bytes[at] == UInt8(ascii: "}") {
                    at += 1
                    return .object(fields)
                }
                guard bytes[at] == UInt8(ascii: ",") else { throw error("expected , or }") }
                at += 1
            }
        }
    }
}
