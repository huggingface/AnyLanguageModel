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

    @Test(
        arguments: Provider.allCases,
        [
            // An answer before commentary.
            [#"{"value":"Hi"}"#, "I kept it short."],
            // Commentary before an answer.
            ["Here is the answer.", #"{"value":"Hi"}"#],
            // Two complete answers.
            [#"{"value":"Hi"}"#, #"{"value":"Bye"}"#],
            // Commentary that is itself a JSON value.
            ["42", #"{"value":"Hi"}"#],
            ["[1]", #"{"value":"Hi"}"#],
            // An answer split so that one part is a JSON value.
            [#"{"value":"#, #""Hi""#, "}"],
        ]
    )
    func structuredOutputSelectsAnswerAmongMessages(provider: Provider, texts: [String]) async throws {
        let reply = try Self.jsonReply(["id": "resp_1", "output": texts.map { Self.message($0) }])
        let transport = FakeTransport(replies: [reply])
        let session = LanguageModelSession(model: Self.model(provider, transport: transport))

        let response = try await session.respond(to: "Hello", generating: Answer.self)

        #expect(response.content == Answer(value: "Hi"))
    }

    @Test(arguments: Provider.allCases)
    func structuredOutputSelectsAnswerBeforeCommentaryInOneMessage(provider: Provider) async throws {
        let reply = try Self.jsonReply([
            "id": "resp_1",
            "output": [Self.message(#"{"value":"Hi"}"#, "I kept it short.")],
        ])
        let transport = FakeTransport(replies: [reply])
        let session = LanguageModelSession(model: Self.model(provider, transport: transport))

        let response = try await session.respond(to: "Hello", generating: Answer.self)

        #expect(response.content == Answer(value: "Hi"))
    }

    @Test(arguments: Provider.allCases, [#"{"value":"Bye"}"#, "Here is the answer."])
    func structuredOutputPrefersItemsToConflictingTopLevelText(
        provider: Provider,
        outputText: String
    ) async throws {
        let reply = try Self.jsonReply([
            "id": "resp_1",
            "output_text": outputText,
            "output": [Self.message(#"{"value":"Hi"}"#)],
        ])
        let transport = FakeTransport(replies: [reply])
        let session = LanguageModelSession(model: Self.model(provider, transport: transport))

        let response = try await session.respond(to: "Hello", generating: Answer.self)

        #expect(response.content == Answer(value: "Hi"))
    }

    /// A provider that doesn't apply the schema can return an array without its wrapper object.
    @Test(
        arguments: Provider.allCases,
        [
            [#"[{"value":"Hi"}]"#, "I kept it short."],
            ["[", #"{"value":"Hi"}"#, "]"],
            [#"{"response":[{"value":"Hi"}]}"#, "I kept it short."],
        ]
    )
    func structuredOutputSelectsArrayAnswer(provider: Provider, texts: [String]) async throws {
        let reply = try Self.jsonReply(["id": "resp_1", "output": texts.map { Self.message($0) }])
        let transport = FakeTransport(replies: [reply])
        let session = LanguageModelSession(model: Self.model(provider, transport: transport))

        let response = try await session.respond(to: "Hello", generating: [Answer].self)

        #expect(response.content == [Answer(value: "Hi")])
    }

    @Test(arguments: Provider.allCases)
    func structuredOutputReplaysSelectedAnswerAfterToolRound(provider: Provider) async throws {
        let transport = FakeTransport(replies: [
            try Self.jsonReply([
                "id": "resp_1",
                "output": [
                    Self.message(#"{"value":"Draft"}"#),
                    Self.message("Checking."),
                    [
                        "type": "function_call",
                        "id": "fc_1",
                        "call_id": "call_1",
                        "name": "getWeather",
                        "arguments": #"{"city":"Paris"}"#,
                    ],
                ],
            ]),
            try Self.jsonReply([
                "id": "resp_2",
                "output_text": "Done.",
                "output": [Self.message(#"{"value":"Sunny"}"#), Self.message("Done.")],
            ]),
            try Self.jsonReply(["id": "resp_3", "output_text": "Bye."]),
        ])
        let session = LanguageModelSession(
            model: Self.model(provider, transport: transport),
            tools: [WeatherTool()]
        )

        let response = try await session.respond(to: "Weather?", generating: Answer.self)
        _ = try await session.respond(to: "Thanks")

        #expect(response.content == Answer(value: "Sunny"))
        #expect(response.rawContent.jsonString == #"{"value":"Sunny"}"#)
        // The tool round replays all of its text, and the response replays only the answer.
        #expect(
            try Self.assistantTexts(in: transport.bodies[2])
                == [#"{"value":"Draft"}Checking."#, #"{"value":"Sunny"}"#]
        )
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
        #expect(try Self.assistantTexts(in: transport.bodies[2]) == ["Checking.", "Sunny."])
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

    /// The text of each assistant message in a request body.
    private static func assistantTexts(in body: Data) throws -> [String] {
        let object = try #require(try JSONSerialization.jsonObject(with: body) as? [String: Any])
        let input = try #require(object["input"] as? [[String: Any]])
        return input.compactMap { item -> String? in
            guard item["type"] as? String == "message", item["role"] as? String == "assistant" else {
                return nil
            }
            if let text = item["content"] as? String { return text }
            return (item["content"] as? [[String: Any]] ?? []).compactMap { $0["text"] as? String }.joined()
        }
    }

    private static func message(_ texts: String...) -> [String: Any] {
        [
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": texts.map { ["type": "output_text", "text": $0, "annotations": []] as [String: Any] },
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
