import Foundation
import Testing

@testable import AnyLanguageModel

/// Replies that a hosted provider cut off, for example at the token limit.
@Suite("Incomplete replies")
struct IncompleteReplyTests {
    enum Provider: CaseIterable, Sendable {
        case chatCompletions, responses, openResponses, anthropic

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
            }
        }
    }

    struct SaveTool: Tool {
        let name = "save"
        let description = "Saves a note"

        @Generable
        struct Arguments {
            var contents: String?
        }

        func call(arguments: Arguments) async throws -> String { "Saved" }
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
        }
    }

    /// A second reply, so that a call that does run fails its test and not the process.
    private static func finalReply(_ provider: Provider, streaming: Bool) throws -> FakeTransport.Reply {
        switch provider {
        case .chatCompletions:
            let message = ["role": "assistant", "content": "Done"]
            let choice = [streaming ? "delta" : "message": message]
            let payload: [String: Any] = ["id": "2", "choices": [choice]]
            return try streaming ? sseReply([payload]) : jsonReply(payload)
        case .responses, .openResponses:
            let response = ["id": "resp_2", "output_text": "Done"]
            return try streaming
                ? sseReply([["type": "response.completed", "response": response]]) : jsonReply(response)
        case .anthropic:
            let block = ["type": "text", "text": "Done"]
            return try streaming
                ? sseReply([["type": "content_block_start", "index": 0, "content_block": block]])
                : jsonReply([
                    "id": "msg_2", "type": "message", "role": "assistant", "model": "test", "content": [block],
                ])
        }
    }

    /// The arguments are cut before they start, inside a string, and between values.
    @Test(arguments: Provider.allCases, ["", #"{"contents":"line one\nline tw"#, #"{"contents":"line one""#])
    func doesNotRunToolCallsThatWereCutOff(provider: Provider, arguments: String) async throws {
        let reason =
            switch provider {
            case .chatCompletions: "length"
            case .responses, .openResponses: "max_output_tokens"
            case .anthropic: "max_tokens"
            }
        for streaming in [false, true] {
            let tool = spy(on: SaveTool())
            let transport = FakeTransport(replies: [
                try Self.toolCallReply(provider, arguments: arguments, cutOffFor: reason, streaming: streaming),
                try Self.finalReply(provider, streaming: streaming),
            ])
            let session = LanguageModelSession(model: provider.model(transport), tools: [tool])

            let error = try await #require(throws: LanguageModelSession.GenerationError.self) {
                try await Self.answer(from: session, streaming: streaming)
            }
            guard case .decodingFailure(let context) = error else {
                Issue.record("Unexpected error: \(error)")
                return
            }
            #expect(context.debugDescription.contains(reason))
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
            try Self.finalReply(provider, streaming: streaming),
        ])
        let session = LanguageModelSession(model: provider.model(transport), tools: [tool])

        let error = try await #require(throws: LanguageModelSession.GenerationError.self) {
            try await Self.answer(from: session, streaming: streaming)
        }
        guard case .decodingFailure(let context) = error else {
            Issue.record("Unexpected error: \(error)")
            return
        }
        #expect(context.debugDescription.contains("'save'"))
        #expect(await tool.calls.isEmpty)
    }

    @Test(arguments: [false, true])
    func doesNotRunAnthropicToolCallsOfARefusal(streaming: Bool) async throws {
        let tool = spy(on: SaveTool())
        let transport = FakeTransport(replies: [
            try Self.toolCallReply(.anthropic, arguments: "", cutOffFor: "refusal", streaming: streaming),
            try Self.finalReply(.anthropic, streaming: streaming),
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
        #expect(error.localizedDescription == "The response failed (server_error): Out of capacity")
    }
}
