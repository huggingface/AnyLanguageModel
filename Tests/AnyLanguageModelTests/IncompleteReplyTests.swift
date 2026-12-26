import Foundation
import Testing

@testable import AnyLanguageModel

/// Replies that a hosted provider cut off, for example at the token limit.
@Suite("Incomplete replies")
struct IncompleteReplyTests {
    enum Provider: CaseIterable, Sendable {
        case chatCompletions, responses, openResponses, anthropic, gemini

        /// The provider's reason for a reply that reached the token limit.
        var limitReason: String {
            switch self {
            case .chatCompletions: "length"
            case .responses, .openResponses: "max_output_tokens"
            case .anthropic: "max_tokens"
            case .gemini: "MAX_TOKENS"
            }
        }

        func model(_ transport: FakeTransport) -> any LanguageModel {
            switch self {
            case .chatCompletions:
                OpenAILanguageModel(apiKey: "test", model: "test", apiVariant: .chatCompletions, transport: transport)
            case .responses:
                OpenAILanguageModel(apiKey: "test", model: "test", apiVariant: .responses, transport: transport)
            case .openResponses:
                OpenResponsesLanguageModel(
                    baseURL: URL(string: "https://example.com/v1/")!,
                    apiKey: "test",
                    model: "test",
                    transport: transport
                )
            case .anthropic:
                AnthropicLanguageModel(apiKey: "test", model: "test", transport: transport)
            case .gemini:
                GeminiLanguageModel(apiKey: "test", model: "test", transport: transport)
            }
        }
    }

    struct SaveTool: Tool {
        let name = "save"
        let description = "Saves a note"
        let callCount = Locked(0)

        @Generable
        struct Arguments {
            var contents: String?
        }

        func call(arguments: Arguments) async throws -> String {
            callCount.withLock { $0 += 1 }
            return "Saved"
        }
    }

    private static func encode(_ object: [String: Any]) throws -> String {
        String(decoding: try JSONSerialization.data(withJSONObject: object), as: UTF8.self)
    }

    private static func jsonReply(_ object: [String: Any]) throws -> FakeTransport.Reply {
        .init(chunks: [try encode(object)])
    }

    private static func sseReply(_ events: [[String: Any]]) throws -> FakeTransport.Reply {
        .init(chunks: try events.map { "data: \(try encode($0))\n\n" })
    }

    private static func answer(from session: LanguageModelSession, streaming: Bool) async throws -> String {
        if streaming {
            try await session.streamResponse(to: "Hi").collect().content
        } else {
            try await session.respond(to: "Hi").content
        }
    }

    // MARK: - Tool calls

    private static func toolCallReply(
        _ provider: Provider,
        arguments: String,
        cutOffFor reason: String?,
        streaming: Bool
    ) throws -> FakeTransport.Reply {
        switch provider {
        case .chatCompletions:
            let calls: [[String: Any]] = [
                ["index": 0, "id": "call_1", "function": ["name": "save", "arguments": arguments]]
            ]
            let usage = ["prompt_tokens": 9, "completion_tokens": 5]
            let choice: [String: Any] = ["finish_reason": reason ?? "tool_calls"]
            if streaming {
                return try sseReply([
                    ["id": "1", "choices": [["delta": ["tool_calls": calls]]]],
                    ["id": "1", "choices": [choice.merging(["delta": [:]]) { $1 }]],
                    ["id": "1", "choices": [], "usage": usage],
                ])
            }
            let message: [String: Any] = ["role": "assistant", "tool_calls": calls]
            return try jsonReply([
                "id": "1", "choices": [choice.merging(["message": message]) { $1 }], "usage": usage,
            ])
        case .responses, .openResponses:
            var response: [String: Any] = [
                "id": "resp_1",
                "status": reason == nil ? "completed" : "incomplete",
                "output": [["type": "function_call", "call_id": "call_1", "name": "save", "arguments": arguments]],
                "usage": ["input_tokens": 9, "output_tokens": 5],
            ]
            if let reason { response["incomplete_details"] = ["reason": reason] }
            return try streaming
                ? sseReply([
                    ["type": reason == nil ? "response.completed" : "response.incomplete", "response": response]
                ])
                : jsonReply(response)
        case .anthropic:
            var message: [String: Any] = [
                "id": "msg_1", "type": "message", "role": "assistant", "model": "test", "content": [],
            ]
            var block: [String: Any] = ["type": "tool_use", "id": "toolu_1", "name": "save", "input": [:]]
            let usage = ["input_tokens": 9, "output_tokens": 5]
            let stopReason = reason ?? "tool_use"
            if streaming {
                var events: [[String: Any]] = [
                    ["type": "message_start", "message": message],
                    ["type": "content_block_start", "index": 0, "content_block": block],
                ]
                if !arguments.isEmpty {
                    events.append([
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": ["type": "input_json_delta", "partial_json": arguments],
                    ])
                }
                events.append(["type": "message_delta", "delta": ["stop_reason": stopReason], "usage": usage])
                events.append(["type": "message_stop"])
                return try sseReply(events)
            }
            // The API sends the input as an object, whatever was cut.
            block["input"] = [:] as [String: Any]
            message["content"] = [block]
            message["stop_reason"] = stopReason
            message["usage"] = usage
            return try jsonReply(message)
        case .gemini:
            let call = ["functionCall": ["name": "save", "args": [:] as [String: Any]]]
            let payload = ["candidates": [["content": ["role": "model", "parts": [call]]]]]
            return try streaming ? sseReply([payload]) : jsonReply(payload)
        }
    }

    /// A reply with `text` that ended for `reason`, or that is complete without one.
    private static func textReply(
        _ provider: Provider,
        _ text: String,
        cutOffFor reason: String? = nil,
        streaming: Bool
    ) throws -> FakeTransport.Reply {
        switch provider {
        case .chatCompletions:
            let message = ["role": "assistant", "content": text]
            let choice: [String: Any] = [streaming ? "delta" : "message": message, "finish_reason": reason ?? "stop"]
            let payload: [String: Any] = [
                "id": "2", "choices": [choice], "usage": ["prompt_tokens": 9, "completion_tokens": 5],
            ]
            return try streaming ? sseReply([payload]) : jsonReply(payload)
        case .responses, .openResponses:
            var response: [String: Any] = [
                "id": "resp_2", "status": reason == nil ? "completed" : "incomplete", "output_text": text,
                "usage": ["input_tokens": 9, "output_tokens": 5],
            ]
            if let reason { response["incomplete_details"] = ["reason": reason] }
            let event = reason == nil ? "response.completed" : "response.incomplete"
            return try streaming ? sseReply([["type": event, "response": response]]) : jsonReply(response)
        case .anthropic:
            let blocks = text.isEmpty ? [] : [["type": "text", "text": text]]
            let stopReason = reason ?? "end_turn"
            let usage = ["input_tokens": 9, "output_tokens": 5]
            guard streaming else {
                return try jsonReply([
                    "id": "msg_2", "type": "message", "role": "assistant", "model": "test", "content": blocks,
                    "stop_reason": stopReason, "usage": usage,
                ])
            }
            let starts = blocks.map { ["type": "content_block_start", "index": 0, "content_block": $0] }
            let end: [String: Any] = ["type": "message_delta", "delta": ["stop_reason": stopReason], "usage": usage]
            return try sseReply(starts + [end, ["type": "message_stop"]])
        case .gemini:
            let parts = text.isEmpty ? [] : [["text": text]]
            let payload: [String: Any] = [
                "candidates": [["content": ["role": "model", "parts": parts], "finishReason": reason ?? "STOP"]],
                "usageMetadata": ["promptTokenCount": 9, "candidatesTokenCount": 5],
            ]
            return try streaming ? sseReply([payload]) : jsonReply(payload)
        }
    }

    /// The arguments are cut before they start, inside a string, and between values.
    /// Gemini sends whole calls, so it isn't one of these providers.
    @Test(
        arguments: [Provider.chatCompletions, .responses, .openResponses, .anthropic],
        ["", #"{"contents":"line one\nline tw"#, #"{"contents":"line one""#]
    )
    func doesNotRunToolCallsThatWereCutOff(provider: Provider, arguments: String) async throws {
        let reason = provider.limitReason
        for streaming in [false, true] {
            let tool = spy(on: SaveTool())
            let transport = FakeTransport(replies: [
                try Self.toolCallReply(provider, arguments: arguments, cutOffFor: reason, streaming: streaming),
                try Self.textReply(provider, "Done", streaming: streaming),
            ])
            let session = LanguageModelSession(model: provider.model(transport), tools: [tool])

            let error = try await #require(throws: LanguageModelSession.IncompleteResponse.self) {
                try await Self.answer(from: session, streaming: streaming)
            }
            #expect(error.reason == reason)
            #expect(error.transcriptEntries.isEmpty)
            #expect(error.localizedDescription.contains("didn't run"))
            #expect(await tool.calls.isEmpty)
            #expect(transport.bodies.count == 1)
            #expect(session.usage.input.totalTokenCount == 9)
            #expect(session.usage.output.totalTokenCount == 5)
        }
    }

    /// A server may not say that it cut the reply off.
    @Test(arguments: [Provider.chatCompletions, .responses, .openResponses], [false, true])
    func doesNotRunToolCallsWithIncompleteJSON(provider: Provider, streaming: Bool) async throws {
        let tool = spy(on: SaveTool())
        let transport = FakeTransport(replies: [
            try Self.toolCallReply(
                provider,
                arguments: #"{"contents":"line one"#,
                cutOffFor: nil,
                streaming: streaming
            ),
            try Self.textReply(provider, "Done", streaming: streaming),
        ])
        let session = LanguageModelSession(model: provider.model(transport), tools: [tool])

        let error = try await #require(throws: LanguageModelSession.IncompleteResponse.self) {
            try await Self.answer(from: session, streaming: streaming)
        }
        #expect(error.reason.contains("'save'"))
        #expect(await tool.calls.isEmpty)
    }

    @Test(arguments: [false, true])
    func doesNotRunAnthropicToolCallsOfARefusal(streaming: Bool) async throws {
        let tool = spy(on: SaveTool())
        let transport = FakeTransport(replies: [
            try Self.toolCallReply(.anthropic, arguments: "", cutOffFor: "refusal", streaming: streaming),
            try Self.textReply(.anthropic, "Done", streaming: streaming),
        ])
        let session = LanguageModelSession(model: Provider.anthropic.model(transport), tools: [tool])

        let error = try await #require(throws: LanguageModelSession.IncompleteResponse.self) {
            try await Self.answer(from: session, streaming: streaming)
        }
        #expect(error.reason == "refusal")
        #expect(await tool.calls.isEmpty)
    }

    // MARK: - Responses API

    private static func responsesReply(
        status: String,
        text: String = "",
        error: [String: Any]? = nil,
        streaming: Bool
    ) throws -> FakeTransport.Reply {
        var output: [[String: Any]] = [["type": "reasoning", "id": "rs_1", "summary": []]]
        if !text.isEmpty {
            output.append([
                "type": "message", "role": "assistant", "content": [["type": "output_text", "text": text]],
            ])
        }
        var response: [String: Any] = [
            "id": "resp_1", "status": status, "output": output, "usage": ["input_tokens": 9, "output_tokens": 5],
        ]
        response["incomplete_details"] = status == "incomplete" ? ["reason": "max_output_tokens"] : NSNull()
        response["error"] = error ?? NSNull()
        guard streaming else { return try jsonReply(response) }
        var events: [[String: Any]] = [["type": "response.\(status)", "response": response]]
        if !text.isEmpty { events.insert(["type": "response.output_text.delta", "delta": text], at: 0) }
        return try sseReply(events)
    }

    @Test(arguments: [Provider.responses, .openResponses], [false, true])
    func throwsForAnIncompleteResponseWithoutText(provider: Provider, streaming: Bool) async throws {
        let reply = try Self.responsesReply(status: "incomplete", streaming: streaming)
        let session = LanguageModelSession(model: provider.model(FakeTransport(replies: [reply])))

        let error = try await #require(throws: (any Error).self) {
            try await Self.answer(from: session, streaming: streaming)
        }
        #expect(error.localizedDescription.contains("max_output_tokens"))
        #expect(session.usage.input.totalTokenCount == 9)
        #expect(session.usage.output.totalTokenCount == 5)
    }

    @Test(arguments: [Provider.responses, .openResponses], [false, true])
    func keepsTheTextAndUsageOfAnIncompleteResponse(provider: Provider, streaming: Bool) async throws {
        let reply = try Self.responsesReply(status: "incomplete", text: "Once upon", streaming: streaming)
        let session = LanguageModelSession(model: provider.model(FakeTransport(replies: [reply])))

        #expect(try await Self.answer(from: session, streaming: streaming) == "Once upon")
        #expect(session.usage.input.totalTokenCount == 9)
        #expect(session.usage.output.totalTokenCount == 5)
    }

    @Test(arguments: [Provider.responses, .openResponses])
    func throwsForAFailedResponse(provider: Provider) async throws {
        let reply = try Self.responsesReply(
            status: "failed",
            error: ["code": "server_error", "message": "Out of capacity"],
            streaming: false
        )
        let session = LanguageModelSession(model: provider.model(FakeTransport(replies: [reply])))

        let error = try await #require(throws: (any Error).self) {
            try await Self.answer(from: session, streaming: false)
        }
        #expect(error.localizedDescription.contains("the response failed (server_error): Out of capacity"))
    }

    // MARK: - Every provider

    @Generable
    struct Note: Equatable {
        let title: String
    }

    /// Selects the next model after the tool runs.
    private struct HandoffProfile: LanguageModelSession.DynamicProfile, @unchecked Sendable {
        let tool: SaveTool
        let first: any LanguageModel
        let next: any LanguageModel

        var body: some LanguageModelSession.DynamicProfile {
            LanguageModelSession.Profile { tool }
                .model(tool.callCount.withLock { $0 } == 0 ? first : next)
        }
    }

    /// The tool of the first round ran, so the error must say so, whatever cut off the second round.
    @Test(arguments: Provider.allCases, [false, true])
    func theErrorKeepsTheRoundsThatRan(provider: Provider, streaming: Bool) async throws {
        var secondReplies = [try Self.textReply(provider, "", cutOffFor: provider.limitReason, streaming: streaming)]
        if provider != .gemini {
            secondReplies.append(
                try Self.toolCallReply(
                    provider,
                    arguments: "",
                    cutOffFor: provider.limitReason,
                    streaming: streaming
                )
            )
        }
        for reply in secondReplies {
            let tool = spy(on: SaveTool())
            let transport = FakeTransport(replies: [
                try Self.toolCallReply(provider, arguments: "{}", cutOffFor: nil, streaming: streaming),
                reply,
                try Self.textReply(provider, "Done", streaming: streaming),
            ])
            let session = LanguageModelSession(model: provider.model(transport), tools: [tool])

            let error = try await #require(throws: LanguageModelSession.IncompleteResponse.self) {
                try await Self.answer(from: session, streaming: streaming)
            }
            #expect(await tool.calls.count == 1)
            #expect(error.reason == provider.limitReason)
            guard error.transcriptEntries.count == 2,
                case .toolCalls(let calls)? = error.transcriptEntries.first,
                case .toolOutput(let output)? = error.transcriptEntries.last
            else {
                Issue.record("Unexpected entries: \(error.transcriptEntries)")
                return
            }
            #expect(calls.first?.id == output.id)
            #expect(error.localizedDescription.contains("transcriptEntries"))
            #expect(session.transcript.count == 1)
        }
    }

    /// Without a finished round, a failed stream throws the provider's `streamFailed` error instead.
    @Test(arguments: [Provider.responses, .openResponses])
    func aFailedStreamKeepsTheRoundsThatRan(provider: Provider) async throws {
        let failure = ["code": "server_error", "message": "Out of capacity"]
        let transport = FakeTransport(replies: [
            try Self.toolCallReply(provider, arguments: "{}", cutOffFor: nil, streaming: true),
            try Self.sseReply([
                ["type": "response.output_text.delta", "delta": "Once upon"],
                ["type": "response.failed", "response": ["id": "2", "status": "failed", "error": failure]],
            ]),
        ])
        let tool = SaveTool()
        let session = LanguageModelSession(model: provider.model(transport), tools: [tool])

        let error = try await #require(throws: LanguageModelSession.IncompleteResponse.self) {
            try await Self.answer(from: session, streaming: true)
        }
        #expect(tool.callCount.withLock { $0 } == 1)
        #expect(error.reason == "the response failed (server_error): Out of capacity")
        #expect(error.partialText == "Once upon")
        #expect(error.transcriptEntries.count == 2)
        #expect(session.usage.input.totalTokenCount == 9)
    }

    /// A connection can close inside a call's arguments, before the event that has the stop reason.
    @Test func anAnthropicStreamThatEndsInsideAToolCallKeepsTheRoundsThatRan() async throws {
        let transport = FakeTransport(replies: [
            try Self.toolCallReply(.anthropic, arguments: "{}", cutOffFor: nil, streaming: true),
            try Self.sseReply([
                [
                    "type": "content_block_start", "index": 0,
                    "content_block": ["type": "tool_use", "id": "toolu_2", "name": "save", "input": [:]],
                ],
                [
                    "type": "content_block_delta", "index": 0,
                    "delta": ["type": "input_json_delta", "partial_json": #"{"contents":"Port"#],
                ],
            ]),
        ])
        let tool = SaveTool()
        let session = LanguageModelSession(model: Provider.anthropic.model(transport), tools: [tool])

        let error = try await #require(throws: LanguageModelSession.IncompleteResponse.self) {
            try await Self.answer(from: session, streaming: true)
        }
        #expect(tool.callCount.withLock { $0 } == 1)
        #expect(error.reason.contains("'save'"))
        #expect(error.defaultTokenLimit == nil)
        #expect(error.transcriptEntries.count == 2)
    }

    @Test(arguments: Provider.allCases, [false, true])
    func theErrorKeepsTheRoundsFromBeforeAHandoff(provider: Provider, streaming: Bool) async throws {
        let tool = SaveTool()
        let first = FakeTransport(replies: [
            try Self.toolCallReply(provider, arguments: "{}", cutOffFor: nil, streaming: streaming)
        ])
        let second = FakeTransport(replies: [
            try Self.textReply(provider, "", cutOffFor: provider.limitReason, streaming: streaming)
        ])
        let session = LanguageModelSession(
            profile: HandoffProfile(tool: tool, first: provider.model(first), next: provider.model(second))
        )

        let error = try await #require(throws: LanguageModelSession.IncompleteResponse.self) {
            try await Self.answer(from: session, streaming: streaming)
        }
        #expect(tool.callCount.withLock { $0 } == 1)
        #expect(error.transcriptEntries.count == 2)
    }

    @Test(arguments: Provider.allCases, [false, true])
    func throwsForAStructuredReplyThatWasCutOff(provider: Provider, streaming: Bool) async throws {
        var reasons = [provider.limitReason]
        switch provider {
        case .chatCompletions, .responses, .openResponses: reasons.append("content_filter")
        case .anthropic: reasons += ["refusal", "model_context_window_exceeded"]
        case .gemini: reasons.append("SAFETY")
        }
        let json = #"{"title":"Once up"#
        for reason in reasons {
            let transport = FakeTransport(replies: [
                try Self.textReply(provider, json, cutOffFor: reason, streaming: streaming)
            ])
            let session = LanguageModelSession(model: provider.model(transport))
            let options = GenerationOptions(maximumResponseTokens: 5)

            let error = try await #require(throws: LanguageModelSession.IncompleteResponse.self) {
                if streaming {
                    _ = try await session.streamResponse(to: "Hi", generating: Note.self, options: options).collect()
                } else {
                    _ = try await session.respond(to: "Hi", generating: Note.self, options: options)
                }
            }
            #expect(error.reason == reason)
            #expect(error.partialText == json)
            #expect(error.defaultTokenLimit == nil)
            #expect(session.usage.input.totalTokenCount == 9)
            #expect(session.usage.output.totalTokenCount == 5)
        }
    }

    @Test(arguments: [false, true], ["length", "content_filter"])
    func throwsForAnEmptyChatCompletionsReplyThatWasCutOff(streaming: Bool, reason: String) async throws {
        let transport = FakeTransport(replies: [
            try Self.textReply(.chatCompletions, "", cutOffFor: reason, streaming: streaming)
        ])
        let session = LanguageModelSession(model: Provider.chatCompletions.model(transport))

        let error = try await #require(throws: LanguageModelSession.IncompleteResponse.self) {
            try await Self.answer(from: session, streaming: streaming)
        }
        #expect(error.reason == reason)
        #expect(error.partialText.isEmpty)
        #expect(session.usage.input.totalTokenCount == 9)
    }

    @Test(arguments: Provider.allCases, [false, true])
    func keepsTextThatIsCutOffAtTheCallersLimit(provider: Provider, streaming: Bool) async throws {
        let transport = FakeTransport(replies: [
            try Self.textReply(provider, "Once upon", cutOffFor: provider.limitReason, streaming: streaming)
        ])
        let session = LanguageModelSession(model: provider.model(transport))
        let options = GenerationOptions(maximumResponseTokens: 5)
        let text =
            if streaming {
                try await session.streamResponse(to: "Hi", options: options).collect().content
            } else {
                try await session.respond(to: "Hi", options: options).content
            }
        #expect(text == "Once upon")
    }

    /// Only a string response includes the text of its earlier rounds.
    @Test(arguments: [false, true])
    func thePartialTextHasEarlierRoundsOnlyForAString(streaming: Bool) async throws {
        for structured in [false, true] {
            let call: [String: Any] = ["index": 0, "id": "call_1", "function": ["name": "save", "arguments": "{}"]]
            let message: [String: Any] = ["role": "assistant", "content": "Saving. ", "tool_calls": [call]]
            let payload: [String: Any] = ["id": "1", "choices": [[streaming ? "delta" : "message": message]]]
            let transport = FakeTransport(replies: [
                try streaming ? Self.sseReply([payload]) : Self.jsonReply(payload),
                try Self.textReply(.chatCompletions, "", cutOffFor: "length", streaming: streaming),
            ])
            let model = Provider.chatCompletions.model(transport)
            let session = LanguageModelSession(model: model, tools: [SaveTool()])

            let error = try await #require(throws: LanguageModelSession.IncompleteResponse.self) {
                if !structured {
                    _ = try await Self.answer(from: session, streaming: streaming)
                } else if streaming {
                    _ = try await session.streamResponse(to: "Hi", generating: Note.self).collect()
                } else {
                    _ = try await session.respond(to: "Hi", generating: Note.self)
                }
            }
            #expect(error.partialText == (structured ? "" : "Saving. "))
            #expect(error.transcriptEntries.count == 2)
        }
    }

    /// Whatever Anthropic's default limit cut, the error says that the caller didn't set it.
    @Test(arguments: [false, true])
    func namesTheDefaultTokenLimit(streaming: Bool) async throws {
        let replies = [
            try Self.textReply(.anthropic, "Once upon", cutOffFor: "max_tokens", streaming: streaming),
            try Self.textReply(.anthropic, "", cutOffFor: "max_tokens", streaming: streaming),
            try Self.toolCallReply(.anthropic, arguments: "", cutOffFor: "max_tokens", streaming: streaming),
        ]
        for (reply, text) in zip(replies, ["Once upon", "", ""]) {
            let model = Provider.anthropic.model(FakeTransport(replies: [reply]))
            let session = LanguageModelSession(model: model, tools: [SaveTool()])
            let error = try await #require(throws: LanguageModelSession.IncompleteResponse.self) {
                try await Self.answer(from: session, streaming: streaming)
            }
            #expect(error.defaultTokenLimit == 1024)
            #expect(error.partialText == text)
            #expect(error.localizedDescription.contains("default limit of 1024 tokens"))
            #expect(error.localizedDescription.contains("maximumResponseTokens"))
        }
    }
}
