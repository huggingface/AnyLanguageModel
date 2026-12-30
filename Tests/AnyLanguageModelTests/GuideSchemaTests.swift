import Foundation
import Testing

@testable import AnyLanguageModel

private enum Limits {
    static let top = 7
    static let text = "A constant"
}

@Generable(description: "A \"guided\" value")
private struct GuidedValue {
    @Guide(.range(1 ... 9)) var spaced: Float
    @Guide(.range(1 ... 9)) var commented: Float  // A trailing comment
    @Guide(.range(1 ... 9)) var defaulted: Float = 3
    @Guide(.range(1 ... 9)) var decimal: Decimal
    @Guide(.minimum(1), .maximum(9)) var optionalDecimal: Decimal?
    @Guide(.count(2)) var array: Array<Int>
    @Guide(.maximumCount(3), .element(.range(1 ... 9))) var elements: [Int]?
    @Guide(.range(0 ... Limits.top)) var constant: Int
    @Guide(.maximum(1_000)) var grouped: Int
    @Guide(description: Limits.text) var described: Int
    @Guide(description: "say \"hi\"") var quoted: Int
    @Guide(
        description: """
            one
              two
            """
    )
    var multiline: Int
    @Guide(description: "first") @Guide(.minimum(1)) var repeated: Int
    @Guide(description: "A pattern", #/a+/#) var pattern: String
    var note: String? = nil
}

@Generable(description: Limits.text)
private enum GuidedChoice {
    case one, two
}

/// Compiles only if the macro leaves out the comments after the types.
@Generable
private enum CommentedPayload {
    case size(
        width: Int,  // in points
        height: Int  // in points
    )
}

@Suite("Guides in schemas")
struct GuideSchemaTests {
    private func object() throws -> GenerationSchema.ObjectNode {
        let schema = GuidedValue.generationSchema
        var root = schema.root
        if case .ref(let name) = root, let definition = schema.defs[name] { root = definition }
        guard case .object(let object) = root else { throw CancellationError() }
        return object
    }

    private func number(_ name: String) throws -> GenerationSchema.NumberNode? {
        if case .number(let node)? = try object().properties[name] { node } else { nil }
    }

    @Test(arguments: ["spaced", "commented", "defaulted", "decimal", "optionalDecimal"])
    func fractionalNumberKeepsItsBounds(name: String) throws {
        #expect(try number(name) == .floatingPoint(description: nil, bounds: .closed(1 ... 9)))
    }

    @Test func otherSpellingsKeepTheirGuides() throws {
        #expect(try number("constant") == .integer(description: nil, bounds: .closed(0 ... 7)))
        #expect(try number("grouped") == .integer(description: nil, bounds: .through(1000)))
        guard case .array(let array)? = try object().properties["array"] else {
            Issue.record("Expected an array schema")
            return
        }
        #expect(array.minItems == 2)
        #expect(array.maxItems == 2)
        guard case .array(let elements)? = try object().properties["elements"] else {
            Issue.record("Expected an array schema")
            return
        }
        #expect(elements.maxItems == 3)
        #expect(elements.items == .number(.integer(description: nil, bounds: .closed(1 ... 9))))
    }

    @Test func descriptionsKeepTheirValue() throws {
        #expect(try object().description == #"A "guided" value"#)
        #expect(try number("described") == .integer(description: "A constant", bounds: .unbounded))
        #expect(try number("quoted") == .integer(description: #"say "hi""#, bounds: .unbounded))
        #expect(try number("multiline") == .integer(description: "one\n  two", bounds: .unbounded))
        #expect(try number("repeated") == .integer(description: "first", bounds: .from(1)))
        let choice = try JSONEncoder().encode(GuidedChoice.generationSchema)
        #expect(String(decoding: choice, as: UTF8.self).contains("A constant"))
    }

    /// An optional property with a default value is left out when it's `nil`, like one without.
    @Test func defaultedOptionalIsLeftOut() {
        let value = GuidedValue(
            spaced: 1,
            commented: 1,
            defaulted: 1,
            decimal: 1,
            optionalDecimal: nil,
            array: [1, 2],
            elements: nil,
            constant: 1,
            grouped: 1,
            described: 1,
            quoted: 1,
            multiline: 1,
            repeated: 1,
            pattern: "a",
            note: nil
        )
        guard case .structure(let properties, _) = value.generatedContent.kind else {
            Issue.record("Expected a structure")
            return
        }
        #expect(properties["note"] == nil)
        #expect(properties["optionalDecimal"] == nil)
    }

    @Test func commentedPayloadKeepsItsValues() throws {
        let size = try CommentedPayload(GeneratedContent(json: #"{"type": "size", "width": 1, "height": 2}"#))
        guard case .size(let width, let height) = size else { return }
        #expect(width == 1)
        #expect(height == 2)
    }
}
