import Foundation
import Testing

@testable import AnyLanguageModel

/// The schemas of tools' arguments in requests to Ollama.
///
/// Ollama before 0.40.17 drops a property's `$ref`, and a union at the root.
@Suite("Ollama tool schemas")
struct OllamaToolSchemaTests {
    @Generable(description: "A system of units")
    enum Unit: String { case metric, imperial }

    @Generable(description: "A place")
    struct Place {
        @Guide(description: "The city's name")
        var city: String
        var unit: Unit?
    }

    @Generable(description: "A trip")
    struct Trip {
        var start: Place
        @Guide(description: "The places on the way", .maximumCount(3))
        var stops: [Place]
    }

    @Generable(description: "A stay")
    struct Flat {
        @Guide(description: "The city's name")
        var city: String
        @Guide(description: "The number of days", .range(1 ... 7))
        var days: Int
        @Guide(description: "The share of sun", .range(0.5 ... 1))
        var sun: Double?
        @Guide(description: "A code", .constant("a/b"))
        var code: String
        @Guide(.count(2))
        var notes: [String]
    }

    @Generable(description: "No arguments")
    struct Nothing {}

    @Generable
    struct Options { var place: Place? }

    @Generable(description: "What to do")
    enum Action {
        case visit(Place)
        case wait(days: Int)
    }

    @Generable(description: "A step")
    struct Step { var action: Action }

    private struct SchemaTool: Tool {
        let name = "plan"
        let description = "Plans something"
        let parameters: GenerationSchema

        func call(arguments: GeneratedContent) async throws -> String { "Planned" }
    }

    /// The tool's `parameters` in the request's body.
    private func parameters(_ schema: GenerationSchema, streaming: Bool) async throws -> JSONValue {
        let reply =
            #"{"model":"test","created_at":"2026-12-31T00:00:00.000Z","message":{"role":"assistant","content":"Done"},"done":true}"#
        let transport = FakeTransport(replies: [.init(chunks: [reply + "\n"])])
        let model = OllamaLanguageModel(model: "test", transport: transport)
        let session = LanguageModelSession(model: model, tools: [SchemaTool(parameters: schema)])
        if streaming {
            _ = try await session.streamResponse(to: "Hi").collect()
        } else {
            _ = try await session.respond(to: "Hi")
        }
        let body = try JSONDecoder().decode(JSONValue.self, from: try #require(transport.bodies.first))
        guard case .array(let tools)? = body.objectValue?["tools"] else {
            Issue.record("The request has no tools")
            return .null
        }
        return try #require(tools.first?.objectValue?["function"]?.objectValue?["parameters"])
    }

    @Test(arguments: [false, true])
    func nestedTypesAreWrittenInPlace(streaming: Bool) async throws {
        let place: JSONValue = [
            "type": "object",
            "description": "A place",
            "properties": [
                "city": ["type": "string", "description": "The city's name"],
                "unit": ["type": "string", "description": "A system of units", "enum": ["metric", "imperial"]],
            ],
            "required": ["city"],
            "additionalProperties": false,
        ]
        let expected: JSONValue = [
            "type": "object",
            "description": "A trip",
            "properties": [
                "start": place,
                "stops": [
                    "type": "array", "description": "The places on the way", "items": place, "maxItems": 3,
                ],
            ],
            "required": ["start", "stops"],
            "additionalProperties": false,
        ]
        #expect(try await parameters(Trip.generationSchema, streaming: streaming) == expected)
    }

    @Test func argumentsWithoutANestedTypeKeepTheirGuides() async throws {
        let expected: JSONValue = [
            "type": "object",
            "description": "A stay",
            "properties": [
                "city": ["type": "string", "description": "The city's name"],
                "days": ["type": "integer", "description": "The number of days", "minimum": 1, "maximum": 7],
                "sun": ["type": "number", "description": "The share of sun", "minimum": 0.5, "maximum": 1],
                "code": ["type": "string", "description": "A code", "enum": ["a/b"]],
                "notes": ["type": "array", "items": ["type": "string"], "minItems": 2, "maxItems": 2],
            ],
            "required": ["city", "code", "days", "notes"],
            "additionalProperties": false,
        ]
        #expect(try await parameters(Flat.generationSchema, streaming: false) == expected)
    }

    /// A chat template can read `properties` and `required`.
    @Test func emptyPropertiesAndRequiredStay() async throws {
        let nothing = try await parameters(Nothing.generationSchema, streaming: false)
        let expected: JSONValue = [
            "type": "object", "description": "No arguments", "properties": [:], "required": [],
            "additionalProperties": false,
        ]
        #expect(nothing == expected)

        let options = try await parameters(Options.generationSchema, streaming: false)
        #expect(options.objectValue?["required"] == [])
        #expect(options.objectValue?["properties"]?.objectValue?["place"]?.objectValue?["type"] == "object")
    }

    /// Ollama before 0.40.17 keeps the definitions beside a union at the root, but drops the union.
    @Test(arguments: [false, true])
    func aUnionAtTheRootKeepsItsDefinitions(streaming: Bool) async throws {
        let decoded =
            ##"{"anyOf":[{"$ref":"#/$defs/Stop"},{"type":"null"}],"$defs":{"Stop":\##(Self.stop)}}"##
        let schemas = [
            Action.generationSchema,
            GenerationSchema(type: Step.self, anyOf: [Place.self, Flat.self]),
            try JSONDecoder().decode(GenerationSchema.self, from: Data(decoded.utf8)),
        ]
        for schema in schemas {
            let parameters = try await parameters(schema, streaming: streaming)
            #expect(try parameters == (schema.withResolvedRoot() ?? schema).jsonValue(constantsAsEnums: true))
            #expect(parameters.objectValue?["anyOf"] != nil)
            #expect(parameters.objectValue?["$defs"]?.objectValue?.isEmpty == false)
        }
    }

    @Test func aUnionInAPropertyIsWrittenInPlace() async throws {
        let parameters = try await parameters(Step.generationSchema, streaming: false)
        #expect(parameters.objectValue?["type"] == "object")
        #expect(parameters.objectValue?["$defs"] == nil)

        let action = parameters.objectValue?["properties"]?.objectValue?["action"]?.objectValue
        guard case .array(let cases)? = action?["anyOf"] else {
            Issue.record("The property has no union: \(parameters)")
            return
        }
        let properties = cases.map { $0.objectValue?["properties"]?.objectValue }
        #expect(properties.map { $0?["type"]?.objectValue?["enum"] } == [["visit"], ["wait"]])
        #expect(properties.first??["value"]?.objectValue?["properties"]?.objectValue?["city"] != nil)
        #expect(properties.last??["days"]?.objectValue?["type"] == "integer")
    }

    private static let stop =
        #"{"type":"object","description":"A stop","properties":{"city":{"type":"string"}},"required":["city"]}"#

    /// The root's definition can itself be a reference.
    @Test func aChainOfReferencesAtTheRootIsWrittenInPlace() async throws {
        let json =
            ##"{"$ref":"#/$defs/Arguments","$defs":{"Arguments":{"$ref":"#/$defs/Stop"},"Stop":\##(Self.stop)}}"##
        let schema = try JSONDecoder().decode(GenerationSchema.self, from: Data(json.utf8))
        let parameters = try await parameters(schema, streaming: false)
        #expect(parameters.objectValue?["properties"] == ["city": ["type": "string"]])
        #expect(parameters.objectValue?["$defs"] == nil)
    }

    /// A server of the Model Context Protocol describes its tools with JSON schemas.
    @Test func aDecodedSchemaWithItsOwnDefinitionsIsWrittenInPlace() async throws {
        let json = #"""
            {
                "type": "object",
                "properties": {
                    "start": {"$ref": "#/$defs/Stop"},
                    "stops": {"type": "array", "items": {"$ref": "#/$defs/Stop"}}
                },
                "required": ["start"],
                "$defs": {"Stop": \#(Self.stop)}
            }
            """#
        let schema = try JSONDecoder().decode(GenerationSchema.self, from: Data(json.utf8))
        let stop: JSONValue = [
            "type": "object", "description": "A stop", "properties": ["city": ["type": "string"]],
            "required": ["city"], "additionalProperties": false,
        ]
        let expected: JSONValue = [
            "type": "object",
            "properties": ["start": stop, "stops": ["type": "array", "items": stop]],
            "required": ["start"],
            "additionalProperties": false,
        ]
        #expect(try await parameters(schema, streaming: false) == expected)
    }

    private static func recursive() throws -> GenerationSchema { Recursive.Tree.generationSchema }

    private static func tooDeep() throws -> GenerationSchema {
        var list = DynamicGenerationSchema(type: Int.self)
        for _ in 0 ..< 100 { list = DynamicGenerationSchema(arrayOf: list) }
        let root = DynamicGenerationSchema(name: "Deep", properties: [.init(name: "list", schema: list)])
        return try GenerationSchema(root: root, dependencies: [])
    }

    /// Each level refers to the next one twice, so the schema has 2^15 numbers without references.
    private static func tooLarge() throws -> GenerationSchema {
        let levels = (0 ..< 15).map { level in
            DynamicGenerationSchema(
                name: "Level\(level)",
                properties: ["left", "right"].map { name in
                    .init(
                        name: name,
                        schema: level == 14 ? .init(type: Int.self) : .init(referenceTo: "Level\(level + 1)")
                    )
                }
            )
        }
        return try GenerationSchema(root: .init(referenceTo: "Level0"), dependencies: levels)
    }

    /// Such a schema keeps its references and definitions, with the root's definition in place.
    @Test(arguments: [recursive, tooDeep, tooLarge], [false, true])
    func schemasThatCannotBeInlinedKeepTheirReferences(
        makeSchema: @Sendable () throws -> GenerationSchema,
        streaming: Bool
    ) async throws {
        let schema = try makeSchema()
        #expect(throws: GenerationSchema.InliningError.self) { try schema.inlinedJSONSchema() }

        let parameters = try await parameters(schema, streaming: streaming)
        #expect(try parameters == (schema.withResolvedRoot() ?? schema).jsonValue(constantsAsEnums: true))
        #expect(parameters.objectValue?["type"] == "object")
    }
}
