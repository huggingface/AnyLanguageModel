import Foundation
import Testing

@testable import AnyLanguageModel

struct StructuredGenerationNumberTests {
    private func integer(_ bounds: Bounds<Int>) -> StructuredGenerationNumber {
        StructuredGenerationNumber(node: .integer(description: nil, bounds: bounds))
    }

    private func decimal(_ bounds: Bounds<Double>) -> StructuredGenerationNumber {
        StructuredGenerationNumber(node: .floatingPoint(description: nil, bounds: bounds))
    }

    @Test(arguments: ["", "-", "007", "00", "-00", "--1", "1-2", "+1", "1.0", "1.", " 1", "9223372036854775808"])
    func textThatIsNoIntegerIsNotComplete(text: String) {
        #expect(!integer(.unbounded).isComplete(text))
    }

    @Test(arguments: ["", "-", ".", ".5", "1.", "-.5", "01.5", "1.2.3", "--1", "1e5"])
    func textThatIsNoDecimalIsNotComplete(text: String) {
        #expect(!decimal(.unbounded).isComplete(text))
    }

    /// A model that rounds a small negative number writes `-0.0`, which is valid JSON.
    @Test func zeroCanHaveASignWhenNegativeNumbersAreInRange() {
        for bounds: Bounds<Double> in [.unbounded, .closed(-1 ... 1), .from(-0.5), .closed(-1 ... 0)] {
            for text in ["-0", "-0.0", "-0.00"] {
                #expect(decimal(bounds).isComplete(text), "\(text) in \(bounds)")
                #expect(decimal(bounds).canStart(with: text + (text == "-0" ? ".5" : "")), "\(text) in \(bounds)")
            }
        }
        for bounds: Bounds<Int> in [.unbounded, .closed(-5 ... 5), .closed(-1 ... 0)] {
            #expect(integer(bounds).isComplete("-0"))
        }
        // These bounds allow no negative number, so a model can't start with a sign.
        for text in ["-", "-0", "-0.0"] {
            #expect(!decimal(.closed(0 ... 1)).isComplete(text) && !decimal(.closed(0 ... 1)).canStart(with: text))
            #expect(!decimal(.closed(1 ... 2)).isComplete(text) && !decimal(.closed(1 ... 2)).canStart(with: text))
        }
        #expect(!decimal(.closed(-2 ... -1)).isComplete("-0.0"))
        #expect(!integer(.closed(0 ... 5)).canStart(with: "-0"))
    }

    @Test func integersCanUseTheWholeRangeOfInt() {
        for text in ["\(Int.max)", "\(Int.min)", "0"] {
            #expect(integer(.unbounded).isComplete(text))
            for count in 1 ... text.count { #expect(integer(.unbounded).canStart(with: String(text.prefix(count)))) }
            #expect(!integer(.unbounded).canStart(with: text + "0"))
        }
        #expect(!integer(.unbounded).canStart(with: "\(Int.max / 10)8"))
    }

    /// Compares with every text of up to five characters.
    @Test func integerCanStartExactlyWhenOneThatIsInRangeStartsWithIt() {
        let texts = Self.texts(of: "-0159", upTo: 5)
        let ranges: [ClosedRange<Int>] = [
            0 ... 0, 0 ... 10, 5 ... 20, 100 ... 159, -9 ... -5, -105 ... 9, 990 ... 1005, -1 ... 0,
        ]
        for range in ranges {
            let rule = StructuredGenerationNumber(node: .integer(description: nil, bounds: .closed(range)))
            let numbers = range.map { "\($0)" } + (range.contains(0) && range.lowerBound < 0 ? ["-0"] : [])
            let starts = Set(
                numbers.flatMap { text in (0 ... text.count).map { String(text.prefix($0)) } }
            )
            for text in texts {
                #expect(rule.isComplete(text) == numbers.contains(text), "\(text) in \(range)")
                #expect(rule.canStart(with: text) == starts.contains(text), "\(text) in \(range)")
            }
        }
    }

    /// Compares with every text of up to six characters, which is enough for a number in each range.
    @Test func decimalCanStartWhenOneThatIsInRangeStartsWithIt() {
        let texts = Self.texts(of: "-.0159", upTo: 6)
        for range in [0.1 ... 0.5, 0 ... 1, -0.5 ... 0, 9.5 ... 15, -1.05 ... -0.9, 0.05 ... 0.05, -5 ... 100] {
            let rule = decimal(.closed(range))
            let complete = texts.filter(rule.isComplete)
            for text in complete { #expect(Double(text).map(range.contains) == true, "\(text) in \(range)") }
            let starts = Set(complete.flatMap { text in (0 ... text.count).map { String(text.prefix($0)) } })
            for text in texts where text.count <= 4 {
                #expect(rule.canStart(with: text) == starts.contains(text), "\(text) in \(range)")
            }
        }
    }

    private static func texts(of characters: String, upTo length: Int) -> [String] {
        var texts = [""]
        var longest = [""]
        for _ in 0 ..< length {
            longest = longest.flatMap { text in characters.map { text + String($0) } }
            texts += longest
        }
        return texts
    }
}
