import Foundation
import Testing

@testable import AnyLanguageModel

/// Anthropic's structured outputs reject the bounds of numbers and most array counts,
/// so a request describes them instead.
@Suite("Anthropic schema limits")
struct AnthropicSchemaLimitsTests {
    @Test(arguments: [false, true])
    func boundsAndCountsMoveToDescriptions(streaming: Bool) async throws {
        let review = #"{"stars":4,"score":0.5,"tags":["a","b"],"notes":["n"],"place":{"floor":2}}"#
        let schema = try await sentResponseSchema(for: Review.self, reply: review, streaming: streaming)

        let properties = try #require(schema["properties"]?.objectValue)
        #expect(
            properties["stars"]
                == ["type": "integer", "description": "The rating\n\n{minimum: 1, maximum: 5}"]
        )
        #expect(properties["score"] == ["type": "number", "description": "{minimum: 0.0, maximum: 1.0}"])
        #expect(
            properties["tags"]
                == [
                    "type": "array", "items": ["type": "string"],
                    "description": "Labels\n\n{minItems: 2, maxItems: 4}",
                ]
        )
        // Anthropic accepts a `minItems` of 0 or 1.
        #expect(properties["notes"] == ["type": "array", "items": ["type": "string"], "minItems": 1])
        // The nested type is a definition of its own.
        #expect(
            properties["place"]
                == [
                    "type": "object", "description": "Generated Place",
                    "required": ["floor"], "additionalProperties": false,
                    "properties": ["floor": ["type": "integer", "description": "{minimum: -3}"]],
                ]
        )
    }

    @Test func boundsInChoicesAndItemsMoveToDescriptions() async throws {
        let schema = try JSONDecoder().decode(
            GenerationSchema.self,
            from: Data(
                #"""
                {
                    "type": "array", "minItems": 0, "maxItems": 3,
                    "items": {"anyOf": [
                        {"type": "integer", "maximum": 9},
                        {"$ref": "#/$defs/Pair"},
                        {"type": "null"}
                    ]},
                    "$defs": {"Pair": {
                        "type": "array", "minItems": 2, "maxItems": 2,
                        "items": {"type": "number", "minimum": 0.5}
                    }}
                }
                """#.utf8
            )
        )
        let transport = FakeTransport(replies: [try Self.reply("[1]", streaming: false)])
        let session = LanguageModelSession(
            model: AnthropicLanguageModel(apiKey: "test", model: "test", transport: transport)
        )
        _ = try await session.respond(to: "Go", schema: schema)

        #expect(
            try Self.responseSchema(in: transport)
                == [
                    "type": "array", "minItems": 0, "description": "{maxItems: 3}",
                    "items": [
                        "anyOf": [
                            ["type": "integer", "description": "{maximum: 9}"],
                            [
                                "type": "array", "description": "{minItems: 2, maxItems: 2}",
                                "items": ["type": "number", "description": "{minimum: 0.5}"],
                            ],
                            ["type": "null"],
                        ]
                    ],
                ]
        )
    }

    /// The rules apply only to tools with `strict: true`, which no request has.
    @Test(arguments: [false, true])
    func toolsKeepTheirConstraints(streaming: Bool) async throws {
        let transport = FakeTransport(replies: [try Self.reply("Done.", streaming: streaming)])
        let session = LanguageModelSession(
            model: AnthropicLanguageModel(apiKey: "test", model: "test", transport: transport),
            tools: [ReviewTool()]
        )
        if streaming {
            _ = try await session.streamResponse(to: "Go").collect()
        } else {
            _ = try await session.respond(to: "Go")
        }

        let body = try JSONDecoder().decode(JSONValue.self, from: try #require(transport.bodies.last))
        let tool = try #require(body.objectValue?["tools"]?.arrayValue?.first?.objectValue)
        #expect(tool["strict"] == nil)
        let properties = try #require(tool["input_schema"]?.objectValue?["properties"]?.objectValue)
        #expect(
            properties["stars"]
                == ["type": "integer", "description": "The rating", "minimum": 1, "maximum": 5]
        )
        #expect(
            properties["tags"]
                == [
                    "type": "array", "items": ["type": "string"], "description": "Labels",
                    "minItems": 2, "maxItems": 4,
                ]
        )
    }

    // MARK: - Fixtures

    @Generable
    struct Review {
        @Guide(description: "The rating", .range(1 ... 5))
        var stars: Int
        @Guide(.range(0.0 ... 1.0))
        var score: Double
        @Guide(description: "Labels", .minimumCount(2), .maximumCount(4))
        var tags: [String]
        @Guide(.minimumCount(1))
        var notes: [String]
        var place: Place
    }

    @Generable
    struct Place {
        @Guide(.minimum(-3))
        var floor: Int
    }

    struct ReviewTool: Tool {
        let name = "review"
        let description = "Saves a review"

        func call(arguments: Review) async throws -> String { "Saved" }
    }

    private func sentResponseSchema<Content: Generable & Sendable>(
        for type: Content.Type,
        reply: String,
        streaming: Bool
    ) async throws -> [String: JSONValue] {
        let transport = FakeTransport(replies: [try Self.reply(reply, streaming: streaming)])
        let session = LanguageModelSession(
            model: AnthropicLanguageModel(apiKey: "test", model: "test", transport: transport)
        )
        if streaming {
            _ = try await session.streamResponse(to: "Go", generating: type).collect()
        } else {
            _ = try await session.respond(to: "Go", generating: type)
        }
        return try #require(try Self.responseSchema(in: transport).objectValue)
    }

    private static func responseSchema(in transport: FakeTransport) throws -> JSONValue {
        let body = try JSONDecoder().decode(JSONValue.self, from: try #require(transport.bodies.last))
        let format = body.objectValue?["output_config"]?.objectValue?["format"]?.objectValue
        return try #require(format?["schema"])
    }

    private static func reply(_ text: String, streaming: Bool) throws -> FakeTransport.Reply {
        func message(_ content: [JSONValue]) -> JSONValue {
            [
                "id": "m", "type": "message", "role": "assistant", "model": "test",
                "content": .array(content), "stop_reason": "end_turn",
                "usage": ["input_tokens": 1, "output_tokens": 1],
            ]
        }
        func encode(_ value: JSONValue) throws -> String {
            String(decoding: try JSONEncoder().encode(value), as: UTF8.self)
        }
        guard streaming else {
            return .init(chunks: [try encode(message([["type": "text", "text": .string(text)]]))])
        }
        let events: [JSONValue] = [
            ["type": "message_start", "message": message([])],
            ["type": "content_block_start", "index": 0, "content_block": ["type": "text", "text": ""]],
            ["type": "content_block_delta", "index": 0, "delta": ["type": "text_delta", "text": .string(text)]],
            ["type": "content_block_stop", "index": 0],
            ["type": "message_stop"],
        ]
        return .init(chunks: try events.map { "data: \(try encode($0))\n\n" })
    }
}
