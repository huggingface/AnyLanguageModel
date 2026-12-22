import Foundation
import Testing

@testable import AnyLanguageModel

/// Output text extraction for OpenAI Responses and Open Responses across non-streaming and streaming replies.
@Suite("Responses output text extraction")
struct ResponsesOutputTextTests {
    enum Provider: CaseIterable, Sendable {
        case openAIResponses
        case openResponses
    }

    @Generable
    struct Answer: Equatable {
        let value: String
    }

    struct WeatherTool: Tool {
        let name = "getWeather"
        let description = "Returns weather for a city"

        @Generable
        struct Arguments {
            var city: String
        }

        func call(arguments: Arguments) async throws -> String {
            "Sunny in \(arguments.city)"
        }
    }

    @Test(arguments: Provider.allCases)
    func structuredOutputUsesTopLevelOutputTextWhenOutputIsOmitted(provider: Provider) async throws {
        let reply = try Self.jsonReply(["id": "resp_1", "output_text": #"{"value":"Hi"}"#])
        let transport = FakeTransport(replies: [reply])
        let session = LanguageModelSession(model: Self.model(provider, transport: transport))

        let response = try await session.respond(to: "Hello", generating: Answer.self)

        #expect(response.content == Answer(value: "Hi"))
    }

    @Test(arguments: Provider.allCases)
    func structuredOutputJoinsMultipleOutputTextBlocks(provider: Provider) async throws {
        let reply = try Self.jsonReply([
            "id": "resp_1",
            "output": [
                [
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        ["type": "output_text", "text": "", "annotations": []],
                        ["type": "output_text", "text": #"{"value":"#, "annotations": []],
                    ],
                ],
                [
                    "type": "message",
                    "id": "msg_2",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        ["type": "output_text", "text": #""Hi"}"#, "annotations": []]
                    ],
                ],
            ],
        ])
        let transport = FakeTransport(replies: [reply])
        let session = LanguageModelSession(model: Self.model(provider, transport: transport))

        let response = try await session.respond(to: "Hello", generating: Answer.self)

        #expect(response.content == Answer(value: "Hi"))
    }

    @Test(arguments: Provider.allCases)
    func emptyTopLevelOutputTextFallsBackToOutputItems(provider: Provider) async throws {
        let transport = FakeTransport(replies: [
            try Self.jsonReply([
                "id": "resp_1",
                "output_text": "",
                "output": [Self.message("Hello")],
            ]),
            try Self.jsonReply([
                "id": "resp_2",
                "output_text": "",
                "output": [Self.message(#"{"value":"Hi"}"#)],
            ]),
        ])
        let session = LanguageModelSession(model: Self.model(provider, transport: transport))

        let text = try await session.respond(to: "First")
        let structured = try await session.respond(to: "Second", generating: Answer.self)

        #expect(text.content == "Hello")
        #expect(structured.content == Answer(value: "Hi"))
    }

    @Test(arguments: Provider.allCases, [nil, ""])
    func structuredOutputThrowsNoResponseWhenOutputIsEmpty(
        provider: Provider,
        outputText: String?
    ) async throws {
        var payload: [String: Any] = ["id": "resp_1", "output": []]
        if let outputText {
            payload["output_text"] = outputText
        }
        let transport = FakeTransport(replies: [try Self.jsonReply(payload)])
        let session = LanguageModelSession(model: Self.model(provider, transport: transport))

        switch provider {
        case .openAIResponses:
            do {
                _ = try await session.respond(to: "Hello", generating: Answer.self)
                Issue.record("Expected OpenAILanguageModelError.noResponseGenerated")
            } catch OpenAILanguageModelError.noResponseGenerated {
                // Expected.
            }
        case .openResponses:
            do {
                _ = try await session.respond(to: "Hello", generating: Answer.self)
                Issue.record("Expected OpenResponsesLanguageModelError.noResponseGenerated")
            } catch OpenResponsesLanguageModelError.noResponseGenerated {
                // Expected.
            }
        }
    }

    @Test(arguments: Provider.allCases)
    func streamRecoversTextFromCompletedEventWithoutDeltas(provider: Provider) async throws {
        let transport = FakeTransport(replies: [
            try Self.streamReply([
                [
                    "type": "response.completed",
                    "response": ["id": "resp_1", "output_text": "Hello"],
                ]
            ]),
            try Self.streamReply([
                [
                    "type": "response.completed",
                    "response": [
                        "id": "resp_2",
                        "output": [
                            [
                                "type": "message",
                                "id": "msg_1",
                                "role": "assistant",
                                "status": "completed",
                                "content": [
                                    ["type": "output_text", "text": #"{"value":"#, "annotations": []],
                                    ["type": "output_text", "text": #""Hi"}"#, "annotations": []],
                                ],
                            ]
                        ],
                    ],
                ]
            ]),
        ])
        let session = LanguageModelSession(model: Self.model(provider, transport: transport))

        let text = try await session.streamResponse(to: "First").collect()
        #expect(text.content == "Hello")

        let structured = try await session.streamResponse(to: "Second", generating: Answer.self).collect()
        #expect(structured.content == Answer(value: "Hi"))
    }

    @Test(arguments: Provider.allCases)
    func streamDoesNotDuplicateCompletedTextAfterDeltas(provider: Provider) async throws {
        let transport = FakeTransport(replies: [
            try Self.streamReply([
                ["type": "response.output_text.delta", "delta": "Hel"],
                ["type": "response.output_text.delta", "delta": "lo"],
                [
                    "type": "response.completed",
                    "response": [
                        "id": "resp_1",
                        "output_text": "Hello",
                        "output": [Self.message("Hello")],
                    ],
                ],
            ]),
            try Self.streamReply([
                ["type": "response.output_text.delta", "delta": #"{"value":"#],
                ["type": "response.output_text.delta", "delta": #""Hi"}"#],
                [
                    "type": "response.completed",
                    "response": [
                        "id": "resp_2",
                        "output_text": #"{"value":"Hi"}"#,
                        "output": [Self.message(#"{"value":"Hi"}"#)],
                    ],
                ],
            ]),
        ])
        let session = LanguageModelSession(model: Self.model(provider, transport: transport))

        let text = try await session.streamResponse(to: "First").collect()
        #expect(text.content == "Hello")

        let structured = try await session.streamResponse(to: "Second", generating: Answer.self).collect()
        #expect(structured.content == Answer(value: "Hi"))
    }

    @Test(arguments: Provider.allCases)
    func streamToolRoundRecoversCompletedTextWithoutDeltas(provider: Provider) async throws {
        let transport = FakeTransport(replies: [
            try Self.streamReply([
                [
                    "type": "response.completed",
                    "response": [
                        "id": "resp_1",
                        "output": [
                            Self.message("Checking."),
                            [
                                "type": "function_call",
                                "id": "fc_1",
                                "call_id": "call_1",
                                "name": "getWeather",
                                "arguments": #"{"city":"Paris"}"#,
                            ],
                        ],
                    ],
                ]
            ]),
            try Self.streamReply([
                [
                    "type": "response.completed",
                    "response": ["id": "resp_2", "output_text": "Sunny."],
                ]
            ]),
            try Self.streamReply([
                [
                    "type": "response.completed",
                    "response": ["id": "resp_3", "output_text": "Bye."],
                ]
            ]),
        ])
        let session = LanguageModelSession(
            model: Self.model(provider, transport: transport),
            tools: [WeatherTool()]
        )

        let first = try await session.streamResponse(to: "Weather?").collect()
        let second = try await session.streamResponse(to: "Thanks").collect()

        #expect(first.content == "Checking.Sunny.")
        #expect(second.content == "Bye.")
        let secondTurnBody = try #require(
            try JSONSerialization.jsonObject(with: transport.bodies[2]) as? [String: Any]
        )
        let input = try #require(secondTurnBody["input"] as? [[String: Any]])
        let assistantTexts = input.compactMap { item -> String? in
            guard item["type"] as? String == "message", item["role"] as? String == "assistant" else {
                return nil
            }
            if let text = item["content"] as? String { return text }
            return (item["content"] as? [[String: Any]] ?? []).compactMap { $0["text"] as? String }.joined()
        }
        #expect(assistantTexts == ["Checking.", "Sunny."])
    }

    // MARK: - Fixtures

    private static func model(_ provider: Provider, transport: FakeTransport) -> any LanguageModel {
        switch provider {
        case .openAIResponses:
            OpenAILanguageModel(apiKey: "test", model: "test", apiVariant: .responses, transport: transport)
        case .openResponses:
            OpenResponsesLanguageModel(
                baseURL: URL(string: "https://example.com/v1/")!,
                apiKey: "test",
                model: "test",
                transport: transport
            )
        }
    }

    private static func message(_ text: String) -> [String: Any] {
        [
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": [["type": "output_text", "text": text, "annotations": []]],
        ]
    }

    private static func encode(_ object: [String: Any]) throws -> String {
        String(decoding: try JSONSerialization.data(withJSONObject: object), as: UTF8.self)
    }

    private static func jsonReply(_ object: [String: Any]) throws -> FakeTransport.Reply {
        .init(chunks: [try encode(object)])
    }

    private static func streamReply(_ events: [[String: Any]]) throws -> FakeTransport.Reply {
        .init(chunks: try events.map { "data: \(try encode($0))\n\n" })
    }
}
