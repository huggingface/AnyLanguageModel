import Foundation
import Testing

@testable import AnyLanguageModel

/// Replies that a hosted provider cut off, for example at the token limit.
@Suite("Incomplete replies")
struct IncompleteReplyTests {
    enum Provider: CaseIterable, Sendable {
        case chatCompletions, responses, openResponses, anthropic, gemini, ollama

        /// The provider's reason for a reply that reached the token limit.
        var limitReason: String {
            switch self {
            case .chatCompletions, .ollama: "length"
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
            case .ollama:
                OllamaLanguageModel(model: "test", transport: transport)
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

    /// A reply of Ollama, as one JSON object or as a stream of lines.
    /// Only the last line of a stream has the reason and the usage.
    private static func ollamaReply(
        _ message: [String: Any],
        doneReason: String?,
        streaming: Bool
    ) throws -> FakeTransport.Reply {
        func line(_ message: [String: Any], done: Bool) -> [String: Any] {
            [
                "model": "test", "created_at": "2026-12-31T00:00:00.000Z", "done": done,
                "message": message.merging(["role": "assistant"]) { $1 },
            ]
        }
        var end: [String: Any] = ["prompt_eval_count": 9, "eval_count": 5]
        end["done_reason"] = doneReason
        guard streaming else { return try jsonReply(line(message, done: true).merging(end) { $1 }) }
        let lines = [line(message, done: false), line(["content": ""], done: true).merging(end) { $1 }]
        return .init(chunks: try lines.map { try encode($0) + "\n" })
    }

    private static func answer(from session: LanguageModelSession, streaming: Bool) async throws -> String {
        if streaming {
            try await session.streamResponse(to: "Hi").collect().content
        } else {
            try await session.respond(to: "Hi").content
        }
    }

    /// The description of the `decodingFailure` that a reply that isn't complete throws.
    private static func decodingFailure(
        sourceLocation: SourceLocation = #_sourceLocation,
        _ operation: () async throws -> Void
    ) async throws -> String {
        let error = try await #require(
            throws: LanguageModelSession.GenerationError.self,
            sourceLocation: sourceLocation
        ) {
            try await operation()
        }
        guard case .decodingFailure(let context) = error else {
            Issue.record("Unexpected error: \(error)", sourceLocation: sourceLocation)
            return ""
        }
        #expect(error.localizedDescription == context.debugDescription, sourceLocation: sourceLocation)
        return context.debugDescription
    }

    private static func decodingFailure(
        from session: LanguageModelSession,
        streaming: Bool,
        sourceLocation: SourceLocation = #_sourceLocation
    ) async throws -> String {
        try await decodingFailure(sourceLocation: sourceLocation) {
            _ = try await answer(from: session, streaming: streaming)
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
            var candidate: [String: Any] = ["content": ["role": "model", "parts": [call]]]
            candidate["finishReason"] = reason
            let payload = ["candidates": [candidate]]
            return try streaming ? sseReply([payload]) : jsonReply(payload)
        case .ollama:
            let call = ["function": ["name": "save", "arguments": [:] as [String: Any]]]
            return try ollamaReply(
                ["content": "", "tool_calls": [call]],
                doneReason: reason ?? "stop",
                streaming: streaming
            )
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
        case .ollama:
            return try ollamaReply(["content": text], doneReason: reason ?? "stop", streaming: streaming)
        }
    }

    /// The arguments are cut before they start, inside a string, and between values.
    /// Gemini sends whole calls, and Ollama sends arguments that it made whole,
    /// so they aren't among these providers.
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

            let description = try await Self.decodingFailure(from: session, streaming: streaming)
            #expect(description.contains("(\(reason))"))
            #expect(description.contains("maximumResponseTokens"))
            #expect(!description.contains("num_ctx"))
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

        let description = try await Self.decodingFailure(from: session, streaming: streaming)
        #expect(description.contains("'save'"))
        #expect(await tool.calls.isEmpty)
    }

    /// An `Int` stream has no snapshot before its first digit, so nothing else reports the usage.
    @Test(arguments: [Provider.chatCompletions, .responses, .openResponses])
    func countsTheUsageOfAStreamWithIncompleteJSON(provider: Provider) async throws {
        let reply = try Self.toolCallReply(
            provider,
            arguments: #"{"contents":"line one"#,
            cutOffFor: nil,
            streaming: true
        )
        let model = provider.model(FakeTransport(replies: [reply]))
        let session = LanguageModelSession(model: model, tools: [SaveTool()])

        let description = try await Self.decodingFailure {
            _ = try await session.streamResponse(to: "Hi", generating: Int.self).collect()
        }
        #expect(description.contains("'save'"))
        #expect(session.usage.input.totalTokenCount == 9)
        #expect(session.usage.output.totalTokenCount == 5)
    }

    /// A connection can close before a call's arguments and the finish reason.
    /// With a finish reason, empty arguments are those of a tool without parameters.
    @Test(arguments: [nil, "tool_calls"])
    func doesNotRunAChatCompletionsToolCallThatTheStreamEndsBefore(finishReason: String?) async throws {
        let call: [String: Any] = ["index": 0, "id": "call_1", "function": ["name": "save", "arguments": ""]]
        var choice: [String: Any] = ["index": 0, "delta": ["tool_calls": [call]]]
        if let finishReason { choice["finish_reason"] = finishReason }
        let transport = FakeTransport(replies: [
            try Self.sseReply([["id": "1", "choices": [choice]]]),
            try Self.textReply(.chatCompletions, "Done", streaming: true),
        ])
        let tool = SaveTool()
        let session = LanguageModelSession(model: Provider.chatCompletions.model(transport), tools: [tool])

        if finishReason == nil {
            let description = try await Self.decodingFailure(from: session, streaming: true)
            #expect(description.contains("the stream ended early"))
        } else {
            #expect(try await Self.answer(from: session, streaming: true) == "Done")
        }
        #expect(tool.callCount.withLock { $0 } == (finishReason == nil ? 0 : 1))
    }

    @Test(arguments: [false, true])
    func doesNotRunAnthropicToolCallsOfARefusal(streaming: Bool) async throws {
        let tool = spy(on: SaveTool())
        let transport = FakeTransport(replies: [
            try Self.toolCallReply(.anthropic, arguments: "", cutOffFor: "refusal", streaming: streaming),
            try Self.textReply(.anthropic, "Done", streaming: streaming),
        ])
        let session = LanguageModelSession(model: Provider.anthropic.model(transport), tools: [tool])

        let error = try await #require(throws: LanguageModelSession.GenerationError.self) {
            try await Self.answer(from: session, streaming: streaming)
        }
        guard case .refusal = error else {
            Issue.record("Unexpected error: \(error)")
            return
        }
        #expect(await tool.calls.isEmpty)
    }

    /// DeepSeek, Mistral, and OpenRouter have reasons of their own for a reply that was cut off.
    @Test(
        arguments: ["insufficient_system_resource", "aborted", "model_length", "error"],
        [false, true]
    )
    func doesNotRunToolCallsThatACompatibleServerCutOff(reason: String, streaming: Bool) async throws {
        let tool = SaveTool()
        let transport = FakeTransport(replies: [
            try Self.toolCallReply(.chatCompletions, arguments: "", cutOffFor: reason, streaming: streaming),
            try Self.textReply(.chatCompletions, "Done", streaming: streaming),
        ])
        let session = LanguageModelSession(model: Provider.chatCompletions.model(transport), tools: [tool])

        let description = try await Self.decodingFailure(from: session, streaming: streaming)
        #expect(description.contains("(\(reason))"))
        #expect(tool.callCount.withLock { $0 } == 0)
    }

    @Test(arguments: ["schema_enforcement_failed", "stop_sequence", "pause_turn"], [false, true])
    func doesNotRunAnthropicToolCallsForAnotherStopReason(reason: String, streaming: Bool) async throws {
        let tool = SaveTool()
        let transport = FakeTransport(replies: [
            try Self.toolCallReply(.anthropic, arguments: "{}", cutOffFor: reason, streaming: streaming),
            try Self.textReply(.anthropic, "Done", streaming: streaming),
        ])
        let session = LanguageModelSession(model: Provider.anthropic.model(transport), tools: [tool])

        let description = try await Self.decodingFailure(from: session, streaming: streaming)
        #expect(description.contains("(\(reason))"))
        #expect(tool.callCount.withLock { $0 } == 0)
    }

    /// A compatible server may not send `tool_use`.
    @Test(arguments: [#""tool_use""#, #""end_turn""#, "null"], [false, true])
    func runsAnthropicToolCallsOfANormalReply(stopReason: String, streaming: Bool) async throws {
        let call = try Self.toolCallReply(.anthropic, arguments: "{}", cutOffFor: nil, streaming: streaming)
        let chunks = call.chunks.map {
            $0.replacingOccurrences(of: #""stop_reason":"tool_use""#, with: #""stop_reason":\#(stopReason)"#)
        }
        #expect(chunks.joined().contains(#""stop_reason":\#(stopReason)"#))
        let tool = SaveTool()
        let transport = FakeTransport(replies: [
            .init(chunks: chunks), try Self.textReply(.anthropic, "Done", streaming: streaming),
        ])
        let session = LanguageModelSession(model: Provider.anthropic.model(transport), tools: [tool])

        #expect(try await Self.answer(from: session, streaming: streaming) == "Done")
        #expect(tool.callCount.withLock { $0 } == 1)
    }

    /// Reasons that Google's reference describes as a block for policy or safety.
    private static let geminiBlockReasons = [
        "SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "MODEL_ARMOR", "PUP_LIMITED_DISABLED",
        "IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT",
    ]

    /// Reasons that say that the reply lost a call.
    private static let geminiLostCallReasons = [
        "MALFORMED_FUNCTION_CALL", "UNEXPECTED_TOOL_CALL", "TOO_MANY_TOOL_CALLS",
    ]

    private static let otherGeminiReasons = [
        "RECITATION", "LANGUAGE", "OTHER", "ESCALATION", "MALFORMED_RESPONSE", "MISSING_THOUGHT_SIGNATURE",
        "CONTINUATION", "unknown",
    ]

    @Test(arguments: geminiBlockReasons + geminiLostCallReasons + otherGeminiReasons, [false, true])
    func doesNotRunFunctionCallsThatGeminiStopped(reason: String, streaming: Bool) async throws {
        let tool = SaveTool()
        let transport = FakeTransport(replies: [
            try Self.toolCallReply(.gemini, arguments: "{}", cutOffFor: reason, streaming: streaming),
            try Self.textReply(.gemini, "Done", streaming: streaming),
        ])
        let session = LanguageModelSession(model: Provider.gemini.model(transport), tools: [tool])

        let error = try await #require(throws: LanguageModelSession.GenerationError.self) {
            try await Self.answer(from: session, streaming: streaming)
        }
        let isBlock = Self.geminiBlockReasons.contains(reason)
        switch error {
        case .guardrailViolation(let context) where isBlock, .decodingFailure(let context) where !isBlock:
            #expect(context.debugDescription.contains(reason))
        default:
            Issue.record("Unexpected error for \(reason): \(error)")
        }
        #expect(tool.callCount.withLock { $0 } == 0)
    }

    @Test(arguments: geminiLostCallReasons, [false, true])
    func throwsForTextBeforeAFunctionCallThatGeminiLost(reason: String, streaming: Bool) async throws {
        let reply = try Self.textReply(.gemini, "Let me save that.", cutOffFor: reason, streaming: streaming)
        let session = LanguageModelSession(model: Provider.gemini.model(FakeTransport(replies: [reply])))

        let description = try await Self.decodingFailure(from: session, streaming: streaming)
        #expect(description.contains("(\(reason))"))
        #expect(session.usage.input.totalTokenCount == 9)
    }

    @Test(arguments: geminiBlockReasons + otherGeminiReasons, [false, true])
    func keepsTheTextBeforeAnotherGeminiReason(reason: String, streaming: Bool) async throws {
        let reply = try Self.textReply(.gemini, "Once upon", cutOffFor: reason, streaming: streaming)
        let session = LanguageModelSession(model: Provider.gemini.model(FakeTransport(replies: [reply])))

        #expect(try await Self.answer(from: session, streaming: streaming) == "Once upon")
    }

    /// Gemini sends a function call whole, so the token limit doesn't cut it off.
    @Test(arguments: [false, true])
    func runsAWholeFunctionCallAtGeminisTokenLimit(streaming: Bool) async throws {
        let tool = SaveTool()
        let transport = FakeTransport(replies: [
            try Self.toolCallReply(.gemini, arguments: "{}", cutOffFor: "MAX_TOKENS", streaming: streaming),
            try Self.textReply(.gemini, "Done", streaming: streaming),
        ])
        let session = LanguageModelSession(model: Provider.gemini.model(transport), tools: [tool])

        #expect(try await Self.answer(from: session, streaming: streaming) == "Done")
        #expect(tool.callCount.withLock { $0 } == 1)
    }

    // MARK: - Ollama

    /// For some models, Ollama closes the string and the object of a call that the limit cut off,
    /// so the arguments are valid JSON with a value that lost its end.
    /// A stream has that call in its last line, here after a line with a whole call.
    @Test(arguments: [false, true])
    func doesNotRunOllamaToolCallsAtTheLimit(streaming: Bool) async throws {
        func line(_ contents: [String], done: Bool) -> [String: Any] {
            let calls = contents.map { ["function": ["name": "save", "arguments": ["contents": $0]]] }
            var line: [String: Any] = [
                "model": "test", "created_at": "2026-12-31T00:00:00.000Z", "done": done,
                "message": ["role": "assistant", "content": "", "tool_calls": calls] as [String: Any],
            ]
            if done { line.merge(["done_reason": "length", "prompt_eval_count": 9, "eval_count": 5]) { $1 } }
            return line
        }
        let whole = "line one", cutOff = "line one\nline tw"
        let lines =
            streaming
            ? [line([whole], done: false), line([cutOff], done: true)]
            : [line([whole, cutOff], done: true)]
        let transport = FakeTransport(replies: [
            .init(chunks: try lines.map { try Self.encode($0) + "\n" }),
            try Self.textReply(.ollama, "Done", streaming: streaming),
        ])
        let tool = spy(on: SaveTool())
        let session = LanguageModelSession(model: Provider.ollama.model(transport), tools: [tool])

        let description = try await Self.decodingFailure(from: session, streaming: streaming)
        #expect(description.contains("(length)"))
        #expect(await tool.calls.isEmpty)
        #expect(transport.bodies.count == 1)
        #expect(session.usage.input.totalTokenCount == 9)
        #expect(session.usage.output.totalTokenCount == 5)
    }

    /// Thinking counts toward the token limit but isn't an answer.
    /// A stream that throws without a snapshot still counts its usage.
    @Test(arguments: [false, true])
    func throwsForAnOllamaReplyThatOnlyThinksUntilTheLimit(streaming: Bool) async throws {
        func session() throws -> LanguageModelSession {
            let reply = try Self.ollamaReply(
                ["content": "", "thinking": "Let me think"],
                doneReason: "length",
                streaming: streaming
            )
            return LanguageModelSession(model: Provider.ollama.model(FakeTransport(replies: [reply])))
        }

        let text = try session()
        let description = try await Self.decodingFailure(from: text, streaming: streaming)
        #expect(description.contains("(length)"))
        #expect(description.contains("maximumResponseTokens"))
        #expect(description.contains("num_ctx"))

        let structured = try session()
        _ = try await Self.decodingFailure { _ = try await Self.note(from: structured, streaming: streaming) }

        for session in [text, structured] {
            #expect(session.usage.input.totalTokenCount == 9)
            #expect(session.usage.output.totalTokenCount == 5)
            #expect(session.transcript.count == 1)
        }
    }

    /// With JSON mode, a model can write blank space after its answer until the limit.
    @Test(arguments: [false, true])
    func returnsOllamasCompleteJSONBeforeBlankSpaceUntilTheLimit(streaming: Bool) async throws {
        let json = #"{"title":"Once"}"# + String(repeating: "\n ", count: 200)
        let reply = try Self.textReply(.ollama, json, cutOffFor: "length", streaming: streaming)
        let session = LanguageModelSession(model: Provider.ollama.model(FakeTransport(replies: [reply])))

        #expect(try await Self.note(from: session, streaming: streaming) == Note(title: "Once"))
    }

    /// Ollama can end a reply without an answer or a limit, which stays an empty reply.
    @Test(arguments: [nil, "stop"], [false, true])
    func keepsAnEmptyOllamaReplyThatWasNotCutOff(reason: String?, streaming: Bool) async throws {
        let reply = try Self.ollamaReply(["content": ""], doneReason: reason, streaming: streaming)
        let session = LanguageModelSession(model: Provider.ollama.model(FakeTransport(replies: [reply])))

        #expect(try await Self.answer(from: session, streaming: streaming) == "")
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

        let description = try await Self.decodingFailure(from: session, streaming: streaming)
        #expect(description.contains("max_output_tokens"))
        #expect(session.usage.input.totalTokenCount == 9)
        #expect(session.usage.output.totalTokenCount == 5)
    }

    /// A compatible server may give no reason besides the event's type.
    @Test(arguments: [Provider.responses, .openResponses])
    func doesNotRunToolCallsOfAnIncompleteEventWithoutAStatus(provider: Provider) async throws {
        let call = ["type": "function_call", "call_id": "call_1", "name": "save", "arguments": ""]
        let transport = FakeTransport(replies: [
            try Self.sseReply([["type": "response.incomplete", "response": ["id": "1", "output": [call]]]]),
            try Self.textReply(provider, "Done", streaming: true),
        ])
        let tool = SaveTool()
        let session = LanguageModelSession(model: provider.model(transport), tools: [tool])

        let description = try await Self.decodingFailure(from: session, streaming: true)
        #expect(description.contains("(incomplete)"))
        #expect(tool.callCount.withLock { $0 } == 0)
    }

    @Test(arguments: [Provider.responses, .openResponses], [false, true])
    func keepsTheTextAndUsageOfAnIncompleteResponse(provider: Provider, streaming: Bool) async throws {
        let reply = try Self.responsesReply(status: "incomplete", text: "Once upon", streaming: streaming)
        let session = LanguageModelSession(model: provider.model(FakeTransport(replies: [reply])))

        #expect(try await Self.answer(from: session, streaming: streaming) == "Once upon")
        #expect(session.usage.input.totalTokenCount == 9)
        #expect(session.usage.output.totalTokenCount == 5)
    }

    /// The Responses API sends the status in a response with the HTTP status 200.
    @Test(arguments: [Provider.responses, .openResponses], [false, true])
    func throwsForAFailedResponse(provider: Provider, streaming: Bool) async throws {
        // A compatible server may send a number as the code.
        for expectedCode in ["server_error", nil] {
            let reply = try Self.responsesReply(
                status: "failed",
                text: "Once upon",
                error: ["code": expectedCode ?? 503, "message": "Out of capacity"],
                streaming: streaming
            )
            let session = LanguageModelSession(model: provider.model(FakeTransport(replies: [reply])))

            do {
                _ = try await Self.answer(from: session, streaming: streaming)
                Issue.record("Expected an error")
            } catch OpenAILanguageModelError.streamFailed(let code, let message) where provider == .responses {
                #expect(code == expectedCode)
                #expect(message == "Out of capacity")
            } catch OpenResponsesLanguageModelError.streamFailed(let code, let message) where provider == .openResponses
            {
                #expect(code == expectedCode)
                #expect(message == "Out of capacity")
            }
            #expect(session.usage.input.totalTokenCount == 9)
            #expect(session.usage.output.totalTokenCount == 5)
        }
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

    /// The error doesn't have the tool rounds that ran, but a delegate hears about each call,
    /// and a stream keeps the rounds in the transcript if the session's policy asks for that.
    @Test(arguments: Provider.allCases, [false, true])
    func aStreamCanKeepTheRoundsThatRan(provider: Provider, handsOff: Bool) async throws {
        for streaming in [false, true] {
            let tool = SaveTool()
            let call = try Self.toolCallReply(provider, arguments: "{}", cutOffFor: nil, streaming: streaming)
            let cutOff = try Self.textReply(provider, "", cutOffFor: provider.limitReason, streaming: streaming)
            let session: LanguageModelSession
            if handsOff {
                let first = provider.model(FakeTransport(replies: [call]))
                let next = provider.model(FakeTransport(replies: [cutOff]))
                session = LanguageModelSession(profile: HandoffProfile(tool: tool, first: first, next: next))
            } else {
                let model = provider.model(FakeTransport(replies: [call, cutOff]))
                session = LanguageModelSession(model: model, tools: [tool])
            }
            let delegate = RecordingDelegate()
            session.toolExecutionDelegate = delegate
            session.transcriptErrorHandlingPolicy = .preserveTranscript

            let description = try await Self.decodingFailure(from: session, streaming: streaming)
            #expect(description.contains(provider.limitReason))
            #expect(tool.callCount.withLock { $0 } == 1)
            #expect(delegate.executedCalls.withLock { $0 } == ["save"])
            let history = session.transcript.filter { if case .instructions = $0 { false } else { true } }
            #expect(history.count == (streaming ? 3 : 1))
        }
    }

    private final class RecordingDelegate: ToolExecutionDelegate {
        let executedCalls = Locked<[String]>([])

        func didExecuteToolCall(
            _ toolCall: Transcript.ToolCall,
            output: Transcript.ToolOutput,
            in session: LanguageModelSession
        ) async {
            executedCalls.withLock { $0.append(toolCall.toolName) }
        }
    }

    /// A connection can close before or inside a call's arguments, before the event that has the stop reason.
    @Test(arguments: [[], [#"{"contents":"Port"#]])
    func doesNotRunAnAnthropicToolCallThatTheStreamEndsInside(fragments: [String]) async throws {
        let deltas: [[String: Any]] = fragments.map {
            [
                "type": "content_block_delta", "index": 0,
                "delta": ["type": "input_json_delta", "partial_json": $0],
            ]
        }
        let message: [String: Any] = [
            "id": "msg_1", "type": "message", "role": "assistant", "model": "test", "content": [],
            "usage": ["input_tokens": 9, "output_tokens": 0],
        ]
        let transport = FakeTransport(replies: [
            try Self.sseReply(
                [
                    ["type": "message_start", "message": message],
                    [
                        "type": "content_block_start", "index": 0,
                        "content_block": ["type": "tool_use", "id": "toolu_1", "name": "save", "input": [:]],
                    ],
                ] + deltas
            ),
            try Self.textReply(.anthropic, "Done", streaming: true),
        ])
        let tool = SaveTool()
        let session = LanguageModelSession(model: Provider.anthropic.model(transport), tools: [tool])

        let description = try await Self.decodingFailure(from: session, streaming: true)
        #expect(description.contains("the stream ended early"))
        #expect(tool.callCount.withLock { $0 } == 0)
        #expect(session.usage.input.totalTokenCount == 9)
    }

    @Test(arguments: Provider.allCases, [false, true])
    func throwsForAStructuredReplyThatWasCutOff(provider: Provider, streaming: Bool) async throws {
        var reasons = [provider.limitReason]
        switch provider {
        case .chatCompletions, .responses, .openResponses: reasons.append("content_filter")
        case .anthropic: reasons += ["refusal", "model_context_window_exceeded"]
        case .gemini: reasons.append("SAFETY")
        case .ollama: break
        }
        let json = #"{"title":"Once up"#
        for reason in reasons {
            let transport = FakeTransport(replies: [
                try Self.textReply(provider, json, cutOffFor: reason, streaming: streaming)
            ])
            let session = LanguageModelSession(model: provider.model(transport))
            let options = GenerationOptions(maximumResponseTokens: 5)

            let error = try await #require(throws: LanguageModelSession.GenerationError.self) {
                if streaming {
                    _ = try await session.streamResponse(to: "Hi", generating: Note.self, options: options).collect()
                } else {
                    _ = try await session.respond(to: "Hi", generating: Note.self, options: options)
                }
            }
            // A reason with an error of its own keeps that error.
            switch (reason, error) {
            case ("refusal", .refusal(_, let context)),
                ("model_context_window_exceeded", .exceededContextWindowSize(let context)),
                ("SAFETY", .guardrailViolation(let context)),
                ("content_filter", .decodingFailure(let context)),
                (provider.limitReason, .decodingFailure(let context)):
                #expect(context.debugDescription.contains(reason))
            default:
                Issue.record("Unexpected error for \(reason): \(error)")
            }
            #expect(session.usage.input.totalTokenCount == 9)
            #expect(session.usage.output.totalTokenCount == 5)
        }
    }

    /// Reasons that don't make a structured reply unusable by themselves.
    private static func otherReasons(_ provider: Provider) -> [String?] {
        [nil, "unknown"] + (provider == .anthropic ? ["stop_sequence", "pause_turn"] : [])
    }

    private static func note(from session: LanguageModelSession, streaming: Bool) async throws -> Note {
        if streaming {
            try await session.streamResponse(to: "Hi", generating: Note.self).collect().content
        } else {
            try await session.respond(to: "Hi", generating: Note.self).content
        }
    }

    @Test(arguments: Provider.allCases, [false, true])
    func throwsForIncompleteJSONWhateverTheReason(provider: Provider, streaming: Bool) async throws {
        for reason in Self.otherReasons(provider) {
            let reply = try Self.textReply(provider, #"{"title":"Once up"#, cutOffFor: reason, streaming: streaming)
            let session = LanguageModelSession(model: provider.model(FakeTransport(replies: [reply])))

            _ = try await Self.decodingFailure { _ = try await Self.note(from: session, streaming: streaming) }
            #expect(session.usage.input.totalTokenCount == 9)
        }
    }

    @Test(arguments: Provider.allCases, [false, true])
    func returnsCompleteJSONWhateverTheReason(provider: Provider, streaming: Bool) async throws {
        var reasons = Self.otherReasons(provider) + [provider.limitReason]
        if provider == .anthropic { reasons.append("model_context_window_exceeded") }
        for reason in reasons {
            for json in [#"{"title":"Once"}"#, "\n  {\"title\": \"Once\"}\n "] {
                let reply = try Self.textReply(provider, json, cutOffFor: reason, streaming: streaming)
                let session = LanguageModelSession(model: provider.model(FakeTransport(replies: [reply])))

                #expect(try await Self.note(from: session, streaming: streaming) == Note(title: "Once"))
            }
        }
    }

    private static func value<Content: Generable>(
        _ type: Content.Type,
        from reply: FakeTransport.Reply,
        _ provider: Provider,
        streaming: Bool
    ) async throws -> Content {
        let session = LanguageModelSession(model: provider.model(FakeTransport(replies: [reply])))
        return if streaming {
            try await session.streamResponse(to: "Hi", generating: type).collect().content
        } else {
            try await session.respond(to: "Hi", generating: type).content
        }
    }

    @Test(arguments: Provider.allCases, [false, true])
    func returnsBareValuesThatLackTheirLastCharacters(provider: Provider, streaming: Bool) async throws {
        func reply(_ text: String) throws -> FakeTransport.Reply {
            try Self.textReply(provider, text, streaming: streaming)
        }
        #expect(try await Self.value(Int.self, from: reply("42."), provider, streaming: streaming) == 42)
        #expect(try await Self.value(Double.self, from: reply(" 3."), provider, streaming: streaming) == 3)
        #expect(try await Self.value(Bool.self, from: reply("t"), provider, streaming: streaming) == true)
    }

    /// `12` can be the start of `1234`.
    @Test(arguments: Provider.allCases, [false, true])
    func throwsForABareNumberAtATokenLimit(provider: Provider, streaming: Bool) async throws {
        var reasons = [provider.limitReason]
        if provider == .chatCompletions { reasons.append("model_length") }
        if provider == .gemini { reasons.append("CONTINUATION") }
        for reason in reasons {
            for text in ["12", "1.5\n"] {
                let reply = try Self.textReply(provider, text, cutOffFor: reason, streaming: streaming)
                let description = try await Self.decodingFailure {
                    _ = try await Self.value(Double.self, from: reply, provider, streaming: streaming)
                }
                #expect(description.contains("(\(reason))"))
            }
        }
        // An unknown reason isn't a limit, and the end of an array shows that its numbers are whole.
        let unknown = try Self.textReply(provider, "12", cutOffFor: "unknown", streaming: streaming)
        #expect(try await Self.value(Int.self, from: unknown, provider, streaming: streaming) == 12)
        let array = try Self.textReply(provider, "[1,12]", cutOffFor: provider.limitReason, streaming: streaming)
        #expect(try await Self.value([Int].self, from: array, provider, streaming: streaming) == [1, 12])
    }

    @Test(arguments: [false, true])
    func throwsForABareNumberAtAnthropicsContextLimit(streaming: Bool) async throws {
        let reason = "model_context_window_exceeded"
        let reply = try Self.textReply(.anthropic, "12", cutOffFor: reason, streaming: streaming)
        let error = try await #require(throws: LanguageModelSession.GenerationError.self) {
            try await Self.value(Int.self, from: reply, .anthropic, streaming: streaming)
        }
        guard case .exceededContextWindowSize = error else {
            Issue.record("Unexpected error: \(error)")
            return
        }
    }

    /// A blocked reply isn't usable, and Anthropic says to discard one that doesn't match its schema.
    /// Ollama has no reason for a blocked reply.
    @Test(arguments: Provider.allCases.filter { $0 != .ollama }, [false, true])
    func throwsForCompleteJSONThatWasBlocked(provider: Provider, streaming: Bool) async throws {
        let reasons: [String] =
            switch provider {
            case .chatCompletions, .responses, .openResponses: ["content_filter"]
            case .anthropic: ["refusal", "schema_enforcement_failed"]
            case .gemini: ["SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII"]
            case .ollama: []
            }
        for reason in reasons {
            let reply = try Self.textReply(provider, #"{"title":"Once"}"#, cutOffFor: reason, streaming: streaming)
            let session = LanguageModelSession(model: provider.model(FakeTransport(replies: [reply])))

            let error = try await #require(throws: LanguageModelSession.GenerationError.self) {
                try await Self.note(from: session, streaming: streaming)
            }
            switch (reason, error) {
            case ("content_filter", .decodingFailure), ("schema_enforcement_failed", .decodingFailure),
                ("refusal", .refusal):
                break
            case (_, .guardrailViolation) where provider == .gemini:
                break
            default:
                Issue.record("Unexpected error for \(reason): \(error)")
            }
        }
    }

    /// A connection can close before the event that ends the reply.
    /// Ollama's model throws an error of its own for that.
    @Test(arguments: Provider.allCases.filter { $0 != .ollama })
    func judgesAStructuredStreamThatEndsEarlyByItsJSON(provider: Provider) async throws {
        func session(_ json: String) throws -> LanguageModelSession {
            let event: [String: Any] =
                switch provider {
                case .chatCompletions: ["id": "1", "choices": [["delta": ["content": json]]]]
                case .responses, .openResponses: ["type": "response.output_text.delta", "delta": json]
                case .anthropic:
                    ["type": "content_block_start", "index": 0, "content_block": ["type": "text", "text": json]]
                case .gemini: ["candidates": [["content": ["role": "model", "parts": [["text": json]]]]]]
                case .ollama: [:]
                }
            return LanguageModelSession(model: provider.model(FakeTransport(replies: [try Self.sseReply([event])])))
        }

        let description = try await Self.decodingFailure {
            _ = try await Self.note(from: session(#"{"title":"Once up"#), streaming: true)
        }
        #expect(description.contains("the JSON ends early"))
        #expect(try await Self.note(from: session(#"{"title":"Once"}"#), streaming: true) == Note(title: "Once"))
    }

    @Generable
    enum Sky: Equatable { case clear, cloudy }

    /// A server that doesn't apply the response schema can send the bare name of a case.
    @Test(arguments: Provider.allCases, [false, true])
    func returnsTheBareNameOfACase(provider: Provider, streaming: Bool) async throws {
        let reply = try Self.textReply(provider, "cloudy", streaming: streaming)
        let session = LanguageModelSession(model: provider.model(FakeTransport(replies: [reply])))
        let sky =
            if streaming {
                try await session.streamResponse(to: "Hi", generating: Sky.self).collect().content
            } else {
                try await session.respond(to: "Hi", generating: Sky.self).content
            }
        #expect(sky == .cloudy)
    }

    @Test(arguments: [false, true], ["length", "content_filter"])
    func throwsForAnEmptyChatCompletionsReplyThatWasCutOff(streaming: Bool, reason: String) async throws {
        let transport = FakeTransport(replies: [
            try Self.textReply(.chatCompletions, "", cutOffFor: reason, streaming: streaming)
        ])
        let session = LanguageModelSession(model: Provider.chatCompletions.model(transport))

        let description = try await Self.decodingFailure(from: session, streaming: streaming)
        #expect(description.contains(reason))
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
}
