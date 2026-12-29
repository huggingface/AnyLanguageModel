import Foundation

/// The rules for the text of a JSON number that a model writes one token at a time.
///
/// The text never has an exponent, because the tokens for numbers have only digits, signs, and decimal points.
struct StructuredGenerationNumber {
    let node: GenerationSchema.NumberNode

    /// Whether `text` is a number that JSON and the schema allow.
    ///
    /// Bounds that start at zero allow no sign, so they don't allow a negative zero either.
    func isComplete(_ text: String) -> Bool {
        guard let parts = Parts(text), !parts.digits.isEmpty, parts.fraction?.isEmpty != true else { return false }
        switch node {
        case .integer(_, let bounds):
            guard parts.fraction == nil, let value = Int(text) else { return false }
            return bounds.contains(value) && !(parts.isNegative && bounds.minimum == 0)
        case .floatingPoint(_, let bounds):
            guard let value = Double(text), value.isFinite else { return false }
            return bounds.contains(value) && !(parts.isNegative && bounds.minimum == 0)
        }
    }

    /// Whether `text` is such a number, or can become one with more characters.
    func canStart(with text: String) -> Bool {
        guard let parts = Parts(text) else { return false }
        if text.isEmpty || isComplete(text) { return true }
        switch node {
        case .integer(_, let bounds):
            return parts.fraction == nil && canStartInteger(parts, bounds)
        case .floatingPoint(_, let bounds):
            return canStartDecimal(parts, bounds)
        }
    }

    /// With `n` more digits, the magnitude `m` becomes one from `m * 10^n` through `m * 10^n + 10^n - 1`.
    private func canStartInteger(_ parts: Parts, _ bounds: Bounds<Int>) -> Bool {
        let minimum = bounds.minimum ?? .min
        let maximum = bounds.maximum ?? .max
        // The magnitudes that the bounds allow with this sign. A negative zero is complete, so it doesn't get here.
        guard parts.isNegative ? minimum < 0 : maximum >= 0 else { return false }
        let smallest = parts.isNegative ? (maximum < 0 ? maximum.magnitude : 1) : max(minimum, 0).magnitude
        let largest = parts.isNegative ? minimum.magnitude : maximum.magnitude

        guard !parts.digits.isEmpty else { return true }
        // No digit can follow a zero, and a number that is complete doesn't get here.
        guard parts.digits != "0", var low = UInt(parts.digits) else { return false }
        var high = low
        while low <= largest {
            if high >= smallest { return true }
            let nextLow = low.multipliedReportingOverflow(by: 10)
            guard !nextLow.overflow else { return false }
            low = nextLow.partialValue
            let nextHigh = high.multipliedReportingOverflow(by: 10)
            high = nextHigh.overflow || nextHigh.partialValue > .max - 9 ? .max : nextHigh.partialValue + 9
        }
        return false
    }

    /// More digits after the point lead to any value from the magnitude up to the next one with as many digits.
    /// Before the point, they multiply both by 10 first.
    private func canStartDecimal(_ parts: Parts, _ bounds: Bounds<Double>) -> Bool {
        let minimum = bounds.minimum ?? -.greatestFiniteMagnitude
        let maximum = bounds.maximum ?? .greatestFiniteMagnitude
        guard parts.isNegative ? minimum < 0 : maximum >= 0 else { return false }
        let smallest = parts.isNegative ? -maximum : minimum
        let largest = parts.isNegative ? -minimum : maximum

        guard !parts.digits.isEmpty else { return true }
        let magnitude = parts.fraction.map { "\(parts.digits).\($0)" } ?? parts.digits
        let next = Self.incremented(magnitude)
        var exponent = 0
        // Decimal text gives the nearest value, where adding or multiplying values would round again.
        while let low = Double("\(magnitude)e\(exponent)"), let high = Double("\(next)e\(exponent)"), low <= largest {
            if high > smallest { return true }
            guard parts.fraction == nil, parts.digits != "0" else { return false }
            exponent += 1
        }
        return false
    }

    /// The decimal text `text` with 1 added to its last digit.
    private static func incremented(_ text: String) -> String {
        var characters = Array(text)
        for index in characters.indices.reversed() where characters[index] != "." {
            if let digit = characters[index].wholeNumberValue, digit < 9 {
                characters[index] = Character(String(digit + 1))
                return String(characters)
            }
            characters[index] = "0"
        }
        return "1" + String(characters)
    }

    /// The parts of a text that starts a JSON number.
    private struct Parts {
        let isNegative: Bool
        /// The digits before the decimal point.
        let digits: String
        /// The digits after the decimal point, or `nil` without one.
        let fraction: String?

        /// Returns `nil` when no JSON number starts with `text`.
        init?(_ text: String) {
            isNegative = text.hasPrefix("-")
            let parts = text.dropFirst(isNegative ? 1 : 0)
                .split(separator: ".", omittingEmptySubsequences: false)
                .map(String.init)
            guard parts.count <= 2, parts.joined().allSatisfy({ $0 >= "0" && $0 <= "9" }) else { return nil }
            digits = parts[0]
            fraction = parts.count == 2 ? parts[1] : nil
            guard digits.count <= 1 || !digits.hasPrefix("0") else { return nil }
            guard fraction == nil || !digits.isEmpty else { return nil }
        }
    }
}
