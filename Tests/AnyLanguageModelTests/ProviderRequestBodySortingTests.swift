import Foundation
import Testing

@testable import AnyLanguageModel

/// Every remote provider encodes request bodies with keys sorted at every level,
/// so equivalent requests produce identical bytes for prompt-cache prefix matching.
@Suite("Provider request body key sorting")
struct ProviderRequestBodySortingTests {
    private static let nestedExtraBody: [String: JSONValue] = [
        "vendor_options": .object([
            "zeta": .int(1),
            "alpha": .object(["omega": .bool(true), "beta": .string("b")]),
            "mu": .array([.object(["y": .null, "b": .double(0.5)])]),
        ])
    ]

    @Test(arguments: [false, true])
    func anthropicRequestBodyKeysAreSortedAtEveryLevel(streaming: Bool) async throws {
        let transport = FakeTransport(replies: [try Self.anthropicReply(streaming: streaming)])
        let model = AnthropicLanguageModel(apiKey: "test", model: "test", transport: transport)
        var options = GenerationOptions()
        options[custom: AnthropicLanguageModel.self] = .init(extraBody: Self.nestedExtraBody)
        let session = LanguageModelSession(
            model: model,
            tools: [MultiFieldTool()],
            instructions: "Be concise."
        )

        try await Self.respond(in: session, options: options, streaming: streaming)

        let body = try #require(transport.bodies.last)
        let json = try Self.jsonObject(body)
        #expect(json["vendor_options"] is [String: Any])
        #expect((json["tools"] as? [[String: Any]])?.count == 1)
        try Self.expectKeysSortedAtEveryLevel(body)
    }

    @Test(arguments: [false, true])
    func geminiRequestBodyKeysAreSortedAtEveryLevel(streaming: Bool) async throws {
        let transport = FakeTransport(replies: [try Self.geminiReply(streaming: streaming)])
        let model = GeminiLanguageModel(apiKey: "test", model: "test", transport: transport)
        var options = GenerationOptions(temperature: 0.2, maximumResponseTokens: 128)
        options[custom: GeminiLanguageModel.self] = .init(thinking: .budget(256))
        let session = LanguageModelSession(
            model: model,
            tools: [MultiFieldTool()],
            instructions: "Be concise."
        )

        try await Self.respond(in: session, options: options, streaming: streaming)

        let body = try #require(transport.bodies.last)
        let json = try Self.jsonObject(body)
        #expect(json["generationConfig"] is [String: Any])
        #expect((json["tools"] as? [[String: Any]])?.count == 1)
        try Self.expectKeysSortedAtEveryLevel(body)
    }

    @Test(arguments: [false, true])
    func openResponsesRequestBodyKeysAreSortedAtEveryLevel(streaming: Bool) async throws {
        let transport = FakeTransport(replies: [try Self.openResponsesReply(streaming: streaming)])
        let model = OpenResponsesLanguageModel(
            baseURL: URL(string: "https://example.com/v1")!,
            apiKey: "test",
            model: "test",
            transport: transport
        )
        var options = GenerationOptions()
        options[custom: OpenResponsesLanguageModel.self] = .init(extraBody: Self.nestedExtraBody)
        let session = LanguageModelSession(
            model: model,
            tools: [MultiFieldTool()],
            instructions: "Be concise."
        )

        try await Self.respond(in: session, options: options, streaming: streaming)

        let body = try #require(transport.bodies.last)
        let json = try Self.jsonObject(body)
        #expect(json["vendor_options"] is [String: Any])
        #expect((json["tools"] as? [[String: Any]])?.count == 1)
        try Self.expectKeysSortedAtEveryLevel(body)
    }

    @Test(arguments: [false, true])
    func ollamaRequestBodyKeysAreSortedAtEveryLevel(streaming: Bool) async throws {
        let transport = FakeTransport(replies: [try Self.ollamaReply(streaming: streaming)])
        let model = OllamaLanguageModel(model: "test", transport: transport)
        var options = GenerationOptions(temperature: 0.2, maximumResponseTokens: 128)
        options[custom: OllamaLanguageModel.self] = [
            "top_p": .double(0.9),
            "repeat_penalty": .double(1.1),
            "seed": .int(42),
        ]
        let session = LanguageModelSession(
            model: model,
            tools: [MultiFieldTool()],
            instructions: "Be concise."
        )

        try await Self.respond(in: session, options: options, streaming: streaming)

        let body = try #require(transport.bodies.last)
        let json = try Self.jsonObject(body)
        #expect(json["options"] is [String: Any])
        #expect((json["tools"] as? [[String: Any]])?.count == 1)
        try Self.expectKeysSortedAtEveryLevel(body)
    }

    // MARK: - Helpers

    private static func respond(
        in session: LanguageModelSession,
        options: GenerationOptions,
        streaming: Bool
    ) async throws {
        if streaming {
            _ = try await session.streamResponse(to: "Weather in Paris?", options: options).collect()
        } else {
            _ = try await session.respond(to: "Weather in Paris?", options: options)
        }
    }

    private static func jsonObject(_ data: Data) throws -> [String: Any] {
        try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
    }

    /// Re-encoding the body with sorted keys changes no byte only if every object,
    /// at every level, already has its keys sorted.
    private static func expectKeysSortedAtEveryLevel(_ body: Data) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        let sorted = try encoder.encode(try JSONDecoder().decode(JSONValue.self, from: body))
        #expect(String(decoding: body, as: UTF8.self) == String(decoding: sorted, as: UTF8.self))
    }

    private static func encode(_ object: [String: Any]) throws -> String {
        String(decoding: try JSONSerialization.data(withJSONObject: object), as: UTF8.self)
    }

    // MARK: - Fixtures

    struct MultiFieldTool: Tool {
        let name = "getWeather"
        let description = "Weather for a city"

        @Generable
        struct Arguments {
            var city: String
            var unit: String
            var days: Int
        }

        func call(arguments: Arguments) async throws -> String { "Sunny" }
    }

    private static func anthropicReply(streaming: Bool) throws -> FakeTransport.Reply {
        func message(_ content: [[String: Any]]) -> [String: Any] {
            [
                "id": "m", "type": "message", "role": "assistant", "model": "test",
                "content": content, "stop_reason": "end_turn",
                "usage": ["input_tokens": 1, "output_tokens": 1],
            ]
        }
        guard streaming else {
            return .init(chunks: [try encode(message([["type": "text", "text": "Done."]]))])
        }
        let events: [[String: Any]] = [
            ["type": "message_start", "message": message([])],
            ["type": "content_block_start", "index": 0, "content_block": ["type": "text", "text": ""]],
            ["type": "content_block_delta", "index": 0, "delta": ["type": "text_delta", "text": "Done."]],
            ["type": "content_block_stop", "index": 0],
            ["type": "message_stop"],
        ]
        return .init(chunks: try events.map { "data: \(try encode($0))\n\n" })
    }

    private static func geminiReply(streaming: Bool) throws -> FakeTransport.Reply {
        let object: [String: Any] = [
            "candidates": [["content": ["role": "model", "parts": [["text": "Done."]]], "finishReason": "STOP"]]
        ]
        let body = try encode(object)
        return .init(chunks: [streaming ? "data: \(body)\n\n" : body])
    }

    private static func openResponsesReply(streaming: Bool) throws -> FakeTransport.Reply {
        let response: [String: Any] = [
            "id": "resp_1",
            "output": [["type": "message", "content": [["type": "output_text", "text": "Done."]]]],
        ]
        guard streaming else {
            return .init(chunks: [try encode(response)])
        }
        let events: [[String: Any]] = [
            ["type": "response.output_text.delta", "delta": "Done."],
            ["type": "response.completed", "response": response],
        ]
        return .init(chunks: try events.map { "data: \(try encode($0))\n\n" })
    }

    private static func ollamaReply(streaming: Bool) throws -> FakeTransport.Reply {
        let reply: [String: Any] = [
            "model": "test",
            "created_at": "2026-09-11T00:00:00.000Z",
            "message": ["role": "assistant", "content": "Done."],
            "done": true,
        ]
        let body = try encode(reply)
        return .init(chunks: [streaming ? "\(body)\n" : body])
    }
}
