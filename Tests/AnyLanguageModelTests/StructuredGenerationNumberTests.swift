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

    @Test(arguments: ["", "-", "007", "00", "-0", "--1", "1-2", "+1", "1.0", "1.", " 1", "9223372036854775808"])
    func textThatIsNoIntegerIsNotComplete(text: String) {
        #expect(!integer(.unbounded).isComplete(text))
    }

    @Test(arguments: ["", "-", ".", ".5", "1.", "-.5", "01.5", "1.2.3", "--1", "1e5"])
    func textThatIsNoDecimalIsNotComplete(text: String) {
        #expect(!decimal(.unbounded).isComplete(text))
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
            let starts = Set(
                range.map { "\($0)" }.flatMap { text in (0 ... text.count).map { String(text.prefix($0)) } }
            )
            for text in texts {
                #expect(rule.isComplete(text) == range.contains { "\($0)" == text }, "\(text) in \(range)")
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
