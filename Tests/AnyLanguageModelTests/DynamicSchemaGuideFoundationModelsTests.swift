import Foundation
import Testing

@testable import AnyLanguageModel

#if canImport(FoundationModels) && (!os(tvOS) || compiler(<6.4))
    import FoundationModels

    private let isFoundationModelsAvailable: Bool = {
        if #available(macOS 26.0, iOS 26.0, watchOS 27.0, tvOS 26.0, visionOS 26.0, *) {
            return true
        }
        return false
    }()

    /// A type whose schema is a number.
    private struct Celsius: AnyLanguageModel.Generable {
        var degrees: Int

        static var generationSchema: AnyLanguageModel.GenerationSchema { Int.generationSchema }

        init(_ content: AnyLanguageModel.GeneratedContent) throws { degrees = try Int(content) }

        var generatedContent: AnyLanguageModel.GeneratedContent { degrees.generatedContent }
    }

    /// A type whose schema is a union of plain values.
    private struct Scalar: AnyLanguageModel.Generable {
        static var generationSchema: AnyLanguageModel.GenerationSchema {
            .init(type: Scalar.self, anyOf: [Int.self, Double.self, Bool.self, String.self])
        }

        init(_ content: AnyLanguageModel.GeneratedContent) throws {}

        var generatedContent: AnyLanguageModel.GeneratedContent { .init(properties: [:]) }
    }

    /// The schema is the one that the macro makes.
    /// The macro itself is ambiguous in a file that imports both modules.
    private struct Reading: AnyLanguageModel.Generable {
        static var generationSchema: AnyLanguageModel.GenerationSchema {
            .init(
                type: Reading.self,
                properties: [
                    .init(name: "temperature", type: Celsius.self),
                    .init(name: "value", type: Scalar.self),
                    .init(name: "details", type: AnyLanguageModel.GeneratedContent.self),
                ]
            )
        }

        init(_ content: AnyLanguageModel.GeneratedContent) throws {}

        var generatedContent: AnyLanguageModel.GeneratedContent { .init(properties: [:]) }
    }

    @Suite("Guides in dynamic schemas in Foundation Models", .enabled(if: isFoundationModelsAvailable))
    struct DynamicSchemaGuideFoundationModelsTests {
        /// Checks that a dynamic schema, converted for the system model,
        /// encodes as Foundation Models' own schema with the same guides does.
        @available(macOS 26.0, iOS 26.0, watchOS 27.0, tvOS 26.0, visionOS 26.0, *)
        private func expectSameEncoding(
            _ schema: AnyLanguageModel.DynamicGenerationSchema,
            _ native: FoundationModels.DynamicGenerationSchema,
            sourceLocation: SourceLocation = #_sourceLocation
        ) throws {
            func encode(_ schema: FoundationModels.GenerationSchema) throws -> NSDictionary {
                let object = try JSONSerialization.jsonObject(with: JSONEncoder().encode(schema))
                return try #require(object as? NSDictionary)
            }
            let converted = try FoundationModels.GenerationSchema(
                AnyLanguageModel.GenerationSchema(root: schema, dependencies: [])
            )
            let expected = try FoundationModels.GenerationSchema(root: native, dependencies: [])
            #expect(try encode(converted) == encode(expected), sourceLocation: sourceLocation)
        }

        @available(macOS 26.0, iOS 26.0, watchOS 27.0, tvOS 26.0, visionOS 26.0, *)
        @Test func numberGuidesMatch() throws {
            try expectSameEncoding(
                .init(type: Int.self, guides: [.range(1 ... 5)]),
                .init(type: Int.self, guides: [.range(1 ... 5)])
            )
            try expectSameEncoding(
                .init(type: Int.self, guides: [.range(1 ... 5), .range(3 ... 9), .maximum(7)]),
                .init(type: Int.self, guides: [.range(1 ... 5), .range(3 ... 9), .maximum(7)])
            )
            try expectSameEncoding(
                .init(type: Double.self, guides: [.minimum(3), .minimum(1)]),
                .init(type: Double.self, guides: [.minimum(3), .minimum(1)])
            )
            try expectSameEncoding(
                .init(type: Float.self, guides: [.range(0.5 ... 2)]),
                .init(type: Float.self, guides: [.range(0.5 ... 2)])
            )
            try expectSameEncoding(
                .init(type: Decimal.self, guides: [.maximum(5)]),
                .init(type: Decimal.self, guides: [.maximum(5)])
            )
        }

        @available(macOS 26.0, iOS 26.0, watchOS 27.0, tvOS 26.0, visionOS 26.0, *)
        @Test func arrayGuidesMatch() throws {
            try expectSameEncoding(
                .init(type: [Int].self, guides: [.count(2 ... 4), .minimumCount(3)]),
                .init(type: [Int].self, guides: [.count(2 ... 4), .minimumCount(3)])
            )
            try expectSameEncoding(
                .init(type: [Int].self, guides: [.element(.range(1 ... 9)), .element(.maximum(5))]),
                .init(type: [Int].self, guides: [.element(.range(1 ... 9)), .element(.maximum(5))])
            )
            // Foundation Models combines a constant with a later `anyOf` differently on macOS 26 and 27,
            // so these compare them one at a time.
            try expectSameEncoding(
                .init(type: [String].self, guides: [.count(2), .element(.constant("a"))]),
                .init(type: [String].self, guides: [.count(2), .element(.constant("a"))])
            )
            try expectSameEncoding(
                .init(type: [String].self, guides: [.count(2), .element(.anyOf(["a", "b"]))]),
                .init(type: [String].self, guides: [.count(2), .element(.anyOf(["a", "b"]))])
            )
            try expectSameEncoding(
                .init(type: [[Int]].self, guides: [.element(.count(2)), .element(.element(.minimum(1)))]),
                .init(type: [[Int]].self, guides: [.element(.count(2)), .element(.element(.minimum(1)))])
            )
        }

        /// A schema that can't be converted becomes an empty object.
        @available(macOS 26.0, iOS 26.0, watchOS 27.0, tvOS 26.0, visionOS 26.0, *)
        @Test func plainValuesWithNamesAreConverted() throws {
            let dynamic = try AnyLanguageModel.GenerationSchema(
                root: .init(
                    name: "Reading",
                    properties: [
                        .init(name: "temperature", schema: .init(type: Celsius.self)),
                        .init(name: "value", schema: .init(type: Scalar.self)),
                        .init(name: "details", schema: .init(type: AnyLanguageModel.GeneratedContent.self)),
                    ]
                ),
                dependencies: []
            )
            for schema in [Reading.generationSchema, dynamic] {
                let data = try JSONEncoder().encode(FoundationModels.GenerationSchema(schema))
                let converted = try JSONDecoder().decode(AnyLanguageModel.GenerationSchema.self, from: data)
                let root = try #require(try JSONValue(converted.inlinedJSONSchema()).objectValue)
                let properties = try #require(root["properties"]?.objectValue)
                #expect(properties.keys.sorted() == ["details", "temperature", "value"])
                func types(_ value: JSONValue?) -> [String] {
                    guard let object = value?.objectValue else { return [] }
                    if let type = object["type"]?.stringValue { return [type] }
                    return object["anyOf"]?.arrayValue?.flatMap { types($0) } ?? []
                }
                #expect(types(properties["temperature"]) == ["integer"])
                #expect(types(properties["value"]) == ["integer", "number", "boolean", "string"])
                #expect(types(properties["details"]) == ["string"])
            }
        }

        @available(macOS 26.0, iOS 26.0, watchOS 27.0, tvOS 26.0, visionOS 26.0, *)
        @Test func plainValuesWithNamesKeepTheirDescriptions() throws {
            let schema = try JSONDecoder().decode(
                AnyLanguageModel.GenerationSchema.self,
                from: Data(
                    #"""
                    {
                        "type": "object", "required": ["temperature", "unit", "tags"],
                        "properties": {
                            "temperature": {"$ref": "#/$defs/Temperature"},
                            "unit": {"$ref": "#/$defs/Unit"},
                            "tags": {"$ref": "#/$defs/Tags"}
                        },
                        "$defs": {
                            "Temperature": {"type": "integer", "description": "Degrees Celsius"},
                            "Unit": {"type": "string", "description": "A unit symbol"},
                            "Tags": {"type": "array", "description": "Short labels", "items": {"type": "string"}}
                        }
                    }
                    """#.utf8
                )
            )
            let data = try JSONEncoder().encode(FoundationModels.GenerationSchema(schema))
            let encoded = try JSONDecoder().decode(JSONValue.self, from: data)
            let definitions = try #require(encoded.objectValue?["$defs"]?.objectValue)
            #expect(definitions["Temperature"]?.objectValue?["description"] == "Degrees Celsius")
            #expect(definitions["Unit"]?.objectValue?["description"] == "A unit symbol")
            #expect(definitions["Tags"]?.objectValue?["description"] == "Short labels")
        }

        @available(macOS 26.0, iOS 26.0, watchOS 27.0, tvOS 26.0, visionOS 26.0, *)
        @Test func boundsThatAreNotFiniteAreConverted() throws {
            try expectSameEncoding(
                .init(type: Double.self, guides: [.range(0 ... .infinity)]),
                .init(type: Double.self, guides: [.minimum(0)])
            )
        }
    }
#endif
