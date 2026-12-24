import Foundation
import Testing

@testable import AnyLanguageModel

/// Refusal handling for OpenAI (Chat Completions and Responses) and Open Responses across
/// non-streaming and streaming replies.
@Suite("Provider refusals")
struct ProviderRefusalTests {
    enum Provider: CaseIterable, Sendable {
        case chatCompletions
        case responses
        case openResponses

        var name: String {
            switch self {
            case .chatCompletions, .responses: "OpenAI"
            case .openResponses: "Open Responses"
            }
        }
    }

    enum ResponsesProvider: CaseIterable, Sendable {
        case responses
        case openResponses

        var provider: Provider {
            switch self {
            case .responses: .responses
            case .openResponses: .openResponses
            }
        }
    }

    enum StreamRefusalVariant: CaseIterable, Sendable {
        case fullSequence
        case doneWithoutCompletedOutput
        case deltasOnlyWithoutCompleted
        case completedOutputOnly
    }

    @Generable
    struct Answer: Equatable {
        let value: String
    }

    final class RecordingWeatherTool: Tool, @unchecked Sendable {
        let name = "getWeather"
        let description = "Returns weather for a city"
        private let countLock = NSLock()
        private var _callCount = 0

        var callCount: Int {
            countLock.withLock { _callCount }
        }

        @Generable
        struct Arguments {
            var city: String
        }

        func call(arguments: Arguments) async throws -> String {
            countLock.withLock { _callCount += 1 }
            return "Sunny in \(arguments.city)"
        }
    }

    /// Selects the next model after the tool runs.
    private struct ToolRoundProfile: LanguageModelSession.DynamicProfile, @unchecked Sendable {
        let tool: RecordingWeatherTool
        let first: any LanguageModel
        let next: any LanguageModel

        var body: some LanguageModelSession.DynamicProfile {
            LanguageModelSession.Profile { tool }
                .model(tool.callCount == 0 ? first : next)
        }
    }

    private static let refusalText = "I'm sorry, I can't assist with that."

    @Test(arguments: Provider.allCases, [false, true])
    func throwsRefusalForTextReplies(provider: Provider, streaming: Bool) async throws {
        for includesUsage in [false, true] {
            let reply = try Self.refusalReply(
                provider: provider,
                message: Self.refusalText,
                includesUsage: includesUsage,
                streaming: streaming
            )
            let session = LanguageModelSession(model: Self.model(provider, transport: FakeTransport(replies: [reply])))

            let error = try await #require(throws: (any Error).self) {
                try await Self.answer(from: session, streaming: streaming)
            }
            try await Self.expectRefusal(
                error,
                provider: provider,
                expectedMessage: Self.refusalText,
                in: session
            )
            #expect(session.usage.input.totalTokenCount == (includesUsage ? 9 : 0))
        }
    }

    @Test(arguments: Provider.allCases, [false, true])
    func throwsRefusalForStructuredReplies(provider: Provider, streaming: Bool) async throws {
        let reply = try Self.refusalReply(
            provider: provider,
            message: Self.refusalText,
            includesUsage: true,
            streaming: streaming
        )
        let session = LanguageModelSession(model: Self.model(provider, transport: FakeTransport(replies: [reply])))

        let error = try await #require(throws: (any Error).self) {
            if streaming {
                _ = try await session.streamResponse(to: "Question", generating: Answer.self).collect()
            } else {
                _ = try await session.respond(to: "Question", generating: Answer.self)
            }
        }
        try await Self.expectRefusal(
            error,
            provider: provider,
            expectedMessage: Self.refusalText,
            in: session
        )
    }

    @Test(arguments: Provider.allCases, [false, true])
    func throwsRefusalAfterToolRound(provider: Provider, streaming: Bool) async throws {
        let tool = RecordingWeatherTool()
        let transport = FakeTransport(replies: [
            try Self.toolCallReply(provider: provider, streaming: streaming),
            try Self.refusalReply(
                provider: provider,
                message: Self.refusalText,
                includesUsage: true,
                streaming: streaming
            ),
        ])
        let session = LanguageModelSession(model: Self.model(provider, transport: transport), tools: [tool])

        let error = try await #require(throws: (any Error).self) {
            try await Self.answer(from: session, streaming: streaming)
        }
        try await Self.expectRefusal(
            error,
            provider: provider,
            expectedMessage: Self.refusalText,
            in: session
        )
        #expect(tool.callCount == 1)
        #expect(transport.bodies.count == 2)
    }

    @Test(arguments: Provider.allCases, [false, true])
    func throwsRefusalWithoutRunningToolsInSameRound(provider: Provider, streaming: Bool) async throws {
        let tool = RecordingWeatherTool()
        let reply = try Self.refusalWithToolCallReply(
            provider: provider,
            message: Self.refusalText,
            streaming: streaming
        )
        let session = LanguageModelSession(
            model: Self.model(provider, transport: FakeTransport(replies: [reply])),
            tools: [tool]
        )

        let error = try await #require(throws: (any Error).self) {
            try await Self.answer(from: session, streaming: streaming)
        }
        try await Self.expectRefusal(
            error,
            provider: provider,
            expectedMessage: Self.refusalText,
            in: session
        )
        #expect(tool.callCount == 0)
    }

    @Test(arguments: ResponsesProvider.allCases, StreamRefusalVariant.allCases)
    func responsesStreamRefusalEventVariants(
        provider: ResponsesProvider,
        variant: StreamRefusalVariant
    ) async throws {
        let firstPart = "I'm sorry, "
        let secondPart = "I can't assist with that."
        let refusalOutput: [[String: Any]] = [
            [
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [
                    ["type": "refusal", "refusal": Self.refusalText]
                ],
            ]
        ]

        let events: [[String: Any]]
        switch variant {
        case .fullSequence:
            events = [
                ["type": "response.refusal.delta", "delta": firstPart],
                ["type": "response.refusal.delta", "delta": secondPart],
                ["type": "response.refusal.done", "refusal": Self.refusalText],
                ["type": "response.completed", "response": ["id": "resp_1", "output": refusalOutput]],
            ]
        case .doneWithoutCompletedOutput:
            events = [
                ["type": "response.refusal.delta", "delta": firstPart],
                ["type": "response.refusal.delta", "delta": secondPart],
                ["type": "response.refusal.done", "refusal": Self.refusalText],
                ["type": "response.completed", "response": ["id": "resp_1", "output": []]],
            ]
        case .deltasOnlyWithoutCompleted:
            events = [
                ["type": "response.refusal.delta", "delta": firstPart],
                ["type": "response.refusal.delta", "delta": secondPart],
            ]
        case .completedOutputOnly:
            events = [
                ["type": "response.completed", "response": ["id": "resp_1", "output": refusalOutput]]
            ]
        }

        let transport = FakeTransport(replies: [try Self.sseReply(events)])
        let session = LanguageModelSession(model: Self.model(provider.provider, transport: transport))

        let error = try await #require(throws: (any Error).self) {
            _ = try await session.streamResponse(to: "Question").collect()
        }
        try await Self.expectRefusal(
            error,
            provider: provider.provider,
            expectedMessage: Self.refusalText,
            in: session
        )
    }

    @Test(arguments: ResponsesProvider.allCases, [false, true])
    func responsesStreamCountsUsageOnceWhenRefusalFollowsAnswer(
        provider: ResponsesProvider,
        streamsAnswer: Bool
    ) async throws {
        let answer = #"{"response":42}"#
        var events: [[String: Any]] = [
            [
                "type": "response.completed",
                "response": [
                    "id": "resp_1",
                    "output": [
                        [
                            "type": "message",
                            "id": "msg_1",
                            "role": "assistant",
                            "status": "completed",
                            "content": [
                                ["type": "output_text", "text": answer],
                                ["type": "refusal", "refusal": Self.refusalText],
                            ],
                        ]
                    ],
                    "usage": ["input_tokens": 9, "output_tokens": 5],
                ],
            ]
        ]
        if streamsAnswer {
            events.insert(["type": "response.output_text.delta", "delta": answer], at: 0)
        }
        let transport = FakeTransport(replies: [try Self.sseReply(events)])
        let session = LanguageModelSession(model: Self.model(provider.provider, transport: transport))

        var contents: [Int] = []
        let error = try await #require(throws: (any Error).self) {
            for try await snapshot in session.streamResponse(to: "Question", generating: Int.self) {
                contents.append(snapshot.content)
            }
        }
        try await Self.expectRefusal(
            error,
            provider: provider.provider,
            expectedMessage: Self.refusalText,
            in: session
        )
        #expect(contents.allSatisfy { $0 == 42 })
        #expect(contents.isEmpty == !streamsAnswer)
        #expect(session.usage.input.totalTokenCount == 9)
        #expect(session.usage.output.totalTokenCount == 5)
    }

    @Test(arguments: Provider.allCases)
    func streamCountsUsageOfRefusalWithoutAnswer(provider: Provider) async throws {
        let reply = try Self.refusalReply(
            provider: provider,
            message: Self.refusalText,
            includesUsage: true,
            streaming: true
        )
        let session = LanguageModelSession(model: Self.model(provider, transport: FakeTransport(replies: [reply])))

        let error = try await #require(throws: (any Error).self) {
            _ = try await session.streamResponse(to: "Question", generating: Int.self).collect()
        }
        try await Self.expectRefusal(error, provider: provider, expectedMessage: Self.refusalText, in: session)
        #expect(session.usage.input.totalTokenCount == 9)
        #expect(session.usage.output.totalTokenCount == 5)
    }

    @Test(arguments: Provider.allCases, [false, true])
    func streamCountsEveryRequestWhenRefusedAfterToolRound(provider: Provider, handsOff: Bool) async throws {
        let transport = FakeTransport(replies: [
            try Self.toolCallReply(provider: provider, includesUsage: true, streaming: true),
            try Self.refusalReply(
                provider: provider,
                message: Self.refusalText,
                includesUsage: true,
                streaming: true
            ),
        ])
        let tool = RecordingWeatherTool()
        let first = Self.model(provider, transport: transport)
        let session = LanguageModelSession(
            profile: ToolRoundProfile(
                tool: tool,
                first: first,
                next: handsOff ? Self.model(provider, transport: transport) : first
            )
        )

        let error = try await #require(throws: (any Error).self) {
            _ = try await session.streamResponse(to: "Question", generating: Int.self).collect()
        }
        try await Self.expectRefusal(error, provider: provider, expectedMessage: Self.refusalText, in: session)
        #expect(tool.callCount == 1)
        #expect(transport.bodies.count == 2)
        #expect(session.usage.input.totalTokenCount == 18)
        #expect(session.usage.output.totalTokenCount == 10)
    }

    @Test(arguments: ResponsesProvider.allCases, [false, true])
    func responsesEmptyRefusalBlockThrowsWithoutExplanation(
        provider: ResponsesProvider,
        streaming: Bool
    ) async throws {
        let reply = try Self.refusalReply(
            provider: provider.provider,
            message: "",
            includesUsage: false,
            streaming: streaming
        )
        let session = LanguageModelSession(
            model: Self.model(provider.provider, transport: FakeTransport(replies: [reply]))
        )

        let error = try await #require(throws: (any Error).self) {
            try await Self.answer(from: session, streaming: streaming)
        }
        try await Self.expectRefusal(
            error,
            provider: provider.provider,
            expectedMessage: "",
            in: session
        )
    }

    @Test(arguments: [false, true])
    func chatCompletionsIgnoresEmptyRefusalString(streaming: Bool) async throws {
        let reply: FakeTransport.Reply
        if streaming {
            reply = try Self.sseReply([
                [
                    "id": "chatcmpl_1",
                    "choices": [["delta": ["role": "assistant", "content": "Hello", "refusal": ""]]],
                ],
                [
                    "id": "chatcmpl_1",
                    "choices": [["delta": ["refusal": ""], "finish_reason": "stop"]],
                ],
            ])
        } else {
            reply = try Self.jsonReply([
                "id": "chatcmpl_1",
                "choices": [
                    [
                        "message": ["role": "assistant", "content": "Hello", "refusal": ""],
                        "finish_reason": "stop",
                    ]
                ],
            ])
        }
        let session = LanguageModelSession(
            model: Self.model(.chatCompletions, transport: FakeTransport(replies: [reply]))
        )

        #expect(try await Self.answer(from: session, streaming: streaming) == "Hello")
    }

    // MARK: - Helpers

    private static func model(_ provider: Provider, transport: FakeTransport) -> any LanguageModel {
        switch provider {
        case .chatCompletions:
            OpenAILanguageModel(
                apiKey: "test",
                model: "test",
                apiVariant: .chatCompletions,
                transport: transport
            )
        case .responses:
            OpenAILanguageModel(
                apiKey: "test",
                model: "test",
                apiVariant: .responses,
                transport: transport
            )
        case .openResponses:
            OpenResponsesLanguageModel(
                baseURL: URL(string: "https://example.invalid/v1")!,
                apiKey: "test",
                model: "test",
                transport: transport
            )
        }
    }

    private static func answer(from session: LanguageModelSession, streaming: Bool) async throws -> String {
        if streaming {
            try await session.streamResponse(to: "Question").collect().content
        } else {
            try await session.respond(to: "Question").content
        }
    }

    private static func expectRefusal(
        _ error: any Error,
        provider: Provider,
        expectedMessage: String,
        in session: LanguageModelSession,
        sourceLocation: SourceLocation = #_sourceLocation
    ) async throws {
        guard case LanguageModelSession.GenerationError.refusal(let refusal, let context) = error else {
            Issue.record("Expected GenerationError.refusal, got \(error)", sourceLocation: sourceLocation)
            return
        }
        #expect(context.debugDescription.contains(provider.name), sourceLocation: sourceLocation)
        if expectedMessage.isEmpty {
            #expect(refusal.transcriptEntries.isEmpty, sourceLocation: sourceLocation)
            #expect(
                try await refusal.explanation.content == "No explanation available",
                sourceLocation: sourceLocation
            )
        } else {
            #expect(context.debugDescription.contains(expectedMessage), sourceLocation: sourceLocation)
            #expect(
                try await refusal.explanation.content == expectedMessage,
                sourceLocation: sourceLocation
            )
        }
        let savedResponse = session.transcript.contains { entry in
            if case .response = entry { true } else { false }
        }
        #expect(!savedResponse, sourceLocation: sourceLocation)
    }

    private static func refusalReply(
        provider: Provider,
        message: String,
        includesUsage: Bool,
        streaming: Bool
    ) throws -> FakeTransport.Reply {
        switch provider {
        case .chatCompletions:
            if streaming {
                let midpoint = message.index(message.startIndex, offsetBy: message.count / 2)
                var events: [[String: Any]] = [
                    [
                        "id": "chatcmpl_1",
                        "choices": [["delta": ["role": "assistant", "refusal": String(message[..<midpoint])]]],
                    ],
                    [
                        "id": "chatcmpl_1",
                        "choices": [["delta": ["refusal": String(message[midpoint...])], "finish_reason": "stop"]],
                    ],
                ]
                if includesUsage {
                    events.append([
                        "id": "chatcmpl_1",
                        "choices": [],
                        "usage": ["prompt_tokens": 9, "completion_tokens": 5],
                    ])
                }
                return try sseReply(events, trailingDone: true)
            } else {
                var body: [String: Any] = [
                    "id": "chatcmpl_1",
                    "choices": [
                        [
                            "message": ["role": "assistant", "content": NSNull(), "refusal": message],
                            "finish_reason": "stop",
                        ]
                    ],
                ]
                if includesUsage {
                    body["usage"] = ["prompt_tokens": 9, "completion_tokens": 5]
                }
                return try jsonReply(body)
            }

        case .responses, .openResponses:
            let output: [[String: Any]] = [
                [
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        ["type": "refusal", "refusal": message]
                    ],
                ]
            ]
            var response: [String: Any] = ["id": "resp_1", "output": output]
            if includesUsage {
                response["usage"] = ["input_tokens": 9, "output_tokens": 5]
            }
            if streaming {
                var events: [[String: Any]] = []
                if !message.isEmpty {
                    let midpoint = message.index(message.startIndex, offsetBy: message.count / 2)
                    events.append(["type": "response.refusal.delta", "delta": String(message[..<midpoint])])
                    events.append(["type": "response.refusal.delta", "delta": String(message[midpoint...])])
                }
                events.append(["type": "response.refusal.done", "refusal": message])
                events.append(["type": "response.completed", "response": response])
                return try sseReply(events)
            } else {
                return try jsonReply(response)
            }
        }
    }

    private static func toolCallReply(
        provider: Provider,
        includesUsage: Bool = false,
        streaming: Bool
    ) throws -> FakeTransport.Reply {
        switch provider {
        case .chatCompletions:
            if streaming {
                return try sseReply(
                    [
                        [
                            "id": "chatcmpl_tool",
                            "choices": [
                                [
                                    "delta": [
                                        "role": "assistant",
                                        "content": "Checking.",
                                        "tool_calls": [
                                            [
                                                "index": 0,
                                                "id": "call_1",
                                                "type": "function",
                                                "function": ["name": "getWeather", "arguments": #"{"city":"Paris"}"#],
                                            ]
                                        ],
                                    ],
                                    "finish_reason": "tool_calls",
                                ]
                            ],
                        ]
                    ]
                        + (includesUsage
                            ? [
                                [
                                    "id": "chatcmpl_tool",
                                    "choices": [],
                                    "usage": ["prompt_tokens": 9, "completion_tokens": 5],
                                ]
                            ] : []),
                    trailingDone: true
                )
            } else {
                return try jsonReply([
                    "id": "chatcmpl_tool",
                    "choices": [
                        [
                            "message": [
                                "role": "assistant",
                                "content": "Checking.",
                                "tool_calls": [
                                    [
                                        "id": "call_1",
                                        "type": "function",
                                        "function": ["name": "getWeather", "arguments": #"{"city":"Paris"}"#],
                                    ]
                                ],
                            ],
                            "finish_reason": "tool_calls",
                        ]
                    ],
                ])
            }

        case .responses, .openResponses:
            let output: [[String: Any]] = [
                [
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": "getWeather",
                    "arguments": #"{"city":"Paris"}"#,
                ]
            ]
            var response: [String: Any] = ["id": "resp_tool", "output": output]
            if includesUsage {
                response["usage"] = ["input_tokens": 9, "output_tokens": 5]
            }
            if streaming {
                return try sseReply([["type": "response.completed", "response": response]])
            } else {
                return try jsonReply(response)
            }
        }
    }

    private static func refusalWithToolCallReply(
        provider: Provider,
        message: String,
        streaming: Bool
    ) throws -> FakeTransport.Reply {
        switch provider {
        case .chatCompletions:
            if streaming {
                return try sseReply(
                    [
                        [
                            "id": "chatcmpl_mix",
                            "choices": [
                                [
                                    "delta": [
                                        "role": "assistant",
                                        "refusal": message,
                                        "tool_calls": [
                                            [
                                                "index": 0,
                                                "id": "call_1",
                                                "type": "function",
                                                "function": ["name": "getWeather", "arguments": #"{"city":"Paris"}"#],
                                            ]
                                        ],
                                    ],
                                    "finish_reason": "tool_calls",
                                ]
                            ],
                        ]
                    ],
                    trailingDone: true
                )
            } else {
                return try jsonReply([
                    "id": "chatcmpl_mix",
                    "choices": [
                        [
                            "message": [
                                "role": "assistant",
                                "content": NSNull(),
                                "refusal": message,
                                "tool_calls": [
                                    [
                                        "id": "call_1",
                                        "type": "function",
                                        "function": ["name": "getWeather", "arguments": #"{"city":"Paris"}"#],
                                    ]
                                ],
                            ],
                            "finish_reason": "stop",
                        ]
                    ],
                ])
            }

        case .responses, .openResponses:
            let output: [[String: Any]] = [
                [
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [["type": "refusal", "refusal": message]],
                ],
                [
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": "getWeather",
                    "arguments": #"{"city":"Paris"}"#,
                ],
            ]
            if streaming {
                return try sseReply([
                    ["type": "response.refusal.done", "refusal": message],
                    ["type": "response.completed", "response": ["id": "resp_mix", "output": output]],
                ])
            } else {
                return try jsonReply(["id": "resp_mix", "output": output])
            }
        }
    }

    private static func jsonReply(_ object: [String: Any]) throws -> FakeTransport.Reply {
        let data = try JSONSerialization.data(withJSONObject: object)
        return .init(chunks: [String(decoding: data, as: UTF8.self)])
    }

    private static func sseReply(_ events: [[String: Any]], trailingDone: Bool = false) throws -> FakeTransport.Reply {
        var body = try events.map { event in
            let data = try JSONSerialization.data(withJSONObject: event)
            return "data: \(String(decoding: data, as: UTF8.self))\n\n"
        }.joined()
        if trailingDone {
            body += "data: [DONE]\n\n"
        }
        return .init(chunks: [body])
    }
}
