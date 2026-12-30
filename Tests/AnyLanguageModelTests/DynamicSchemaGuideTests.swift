import Foundation
import Testing

@testable import AnyLanguageModel

@Generable
private struct Placeholder {
    var value: Int
}

@Suite("Guides in dynamic schemas")
struct DynamicSchemaGuideTests {
    /// Checks that a dynamic schema has the node that `@Generable` gives a property with the same guides.
    private func expectSameNode<Value: Generable>(
        _ type: Value.Type,
        _ guides: [GenerationGuide<Value>],
        sourceLocation: SourceLocation = #_sourceLocation
    ) throws {
        let property = GenerationSchema.Property(name: "value", description: "A value", type: type, guides: guides)
        let expected = GenerationSchema(type: Placeholder.self, properties: [property])
        let schema = try GenerationSchema(
            root: DynamicGenerationSchema(
                name: String(reflecting: Placeholder.self),
                properties: [
                    .init(name: "value", description: "A value", schema: .init(type: type, guides: guides))
                ]
            ),
            dependencies: []
        )
        #expect(schema == expected, sourceLocation: sourceLocation)
        #expect(schema.defs == expected.defs, sourceLocation: sourceLocation)
    }

    private func root<Value: Generable>(
        _ type: Value.Type,
        _ guides: [GenerationGuide<Value>]
    ) throws -> GenerationSchema.Node {
        try GenerationSchema(root: .init(type: type, guides: guides), dependencies: []).root
    }

    @Test func numbersKeepTheirBounds() throws {
        #expect(try root(Int.self, [.minimum(1)]) == .number(.integer(description: nil, bounds: .from(1))))
        #expect(try root(Int.self, [.maximum(5)]) == .number(.integer(description: nil, bounds: .through(5))))
        #expect(try root(Int.self, [.range(1 ... 5)]) == .number(.integer(description: nil, bounds: .closed(1 ... 5))))

        let tenths = GenerationSchema.Node.number(.floatingPoint(description: nil, bounds: .closed(0.1 ... 0.7)))
        #expect(try root(Double.self, [.range(0.1 ... 0.7)]) == tenths)
        #expect(try root(Float.self, [.range(0.1 ... 0.7)]) == tenths)
        let decimals = try #require(Decimal(string: "0.1")) ... #require(Decimal(string: "0.7"))
        #expect(try root(Decimal.self, [.range(decimals)]) == tenths)
    }

    /// As in Foundation Models, a later guide replaces the bounds that it gives.
    @Test func laterBoundReplacesEarlierOne() throws {
        #expect(
            try root(Int.self, [.range(1 ... 5), .range(3 ... 9)])
                == .number(.integer(description: nil, bounds: .closed(3 ... 9)))
        )
        #expect(
            try root(Int.self, [.range(1 ... 5), .maximum(3)])
                == .number(.integer(description: nil, bounds: .closed(1 ... 3)))
        )
        #expect(
            try root(Double.self, [.minimum(3), .minimum(1), .maximum(5)])
                == .number(.floatingPoint(description: nil, bounds: .closed(1 ... 5)))
        )
    }

    @Test func scalarsMatchGenerableProperties() throws {
        try expectSameNode(Bool.self, [])
        try expectSameNode(Int.self, [])
        try expectSameNode(Int.self, [.range(1 ... 5)])
        try expectSameNode(Int.self, [.range(1 ... 5), .minimum(8)])
        try expectSameNode(Float.self, [.minimum(0.1), .maximum(0.7)])
        try expectSameNode(Double.self, [.range(0.1 ... 0.7)])
        try expectSameNode(Decimal.self, [.maximum(5)])
        try expectSameNode(String.self, [])
        try expectSameNode(String.self, [.constant("a")])
        try expectSameNode(String.self, [.anyOf(["a", "b"]), .constant("a")])
        try expectSameNode(String.self, [.pattern(#/a+/#)])
    }

    /// The model prefers 9, then 7, then 3.
    @Test func generatedNumbersAreInRange() async throws {
        func generate(_ schema: DynamicGenerationSchema) async throws -> String {
            let backend = MockTokenBackend(
                tokenToText: [
                    0: "9", 1: "7", 2: "3", 3: "[", 4: "]", 5: ",", 6: "</s>", 7: "\"", 8: "{", 9: "}", 10: ":",
                ],
                specialTokens: [6],
                eosToken: 6,
                endTokens: [6],
                maximumTokens: 16
            )
            var generator = try ConstrainedJSONGenerator(
                backend: backend,
                schema: GenerationSchema(root: schema, dependencies: [])
            )
            return try await generator.generate()
        }

        #expect(try await generate(.init(type: Int.self, guides: [.range(1 ... 5)])) == "3")
        #expect(try await generate(.init(type: Int.self, guides: [.range(1 ... 5), .range(3 ... 7)])) == "7")
        let numbers = DynamicGenerationSchema(
            arrayOf: .init(type: Int.self, guides: [.range(1 ... 5)]),
            minimumElements: 2,
            maximumElements: 2
        )
        #expect(try await generate(numbers) == "[3,3]")
        #expect(try await generate(.init(type: Double.self, guides: [.range(1 ... 5)])).hasPrefix("3"))
    }
}
