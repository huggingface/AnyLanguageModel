import Foundation
import HTTPTypes
import Testing

@testable import AnyLanguageModel

/// Requests that are too long for the model.
@Suite("Context size errors")
struct ContextSizeErrorTests {
    enum Provider: CaseIterable, Sendable {
        case chatCompletions, responses, openResponses, anthropic, gemini, ollama

        /// An error that the provider sends for a request that is too long.
        var tooLong: String {
            switch self {
            case .chatCompletions:
                #"""
                {"error":{"message":"This model's maximum context length is 128000 tokens. However, your messages resulted in 182723 tokens. Please reduce the length of the messages.","type":"invalid_request_error","param":"messages","code":"context_length_exceeded"}}
                """#
            case .responses, .openResponses:
                #"""
                {"error":{"message":"Your input exceeds the context window of this model. Please adjust your input and try again.","type":"invalid_request_error","param":"input","code":"context_length_exceeded"}}
                """#
            case .anthropic:
                #"""
                {"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 230024 tokens > 200000 maximum"},"request_id":"req_1"}
                """#
            case .gemini:
                #"""
                {"error":{"code":400,"message":"The input token count (860489) exceeds the maximum number of tokens allowed (131072).","status":"INVALID_ARGUMENT"}}
                """#
            case .ollama:
                #"{"error":"request (4166 tokens) exceeds the available context size (4096 tokens), try increasing it"}"#
            }
        }

        /// A part of ``tooLong``'s message.
        var message: String {
            switch self {
            case .chatCompletions: "182723 tokens"
            case .responses, .openResponses: "Your input exceeds the context window of this model."
            case .anthropic: "prompt is too long: 230024 tokens > 200000 maximum"
            case .gemini: "The input token count (860489)"
            case .ollama: "request (4166 tokens)"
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

        /// A reply that calls the tool `ping`.
        func toolCall(streaming: Bool) -> FakeTransport.Reply {
            switch self {
            case .chatCompletions:
                let function = #"{"name":"ping","arguments":"{}"}"#
                let call = #""tool_calls":[{"index":0,"id":"c1","type":"function","function":\#(function)}]"#
                guard streaming else {
                    return .init(chunks: [
                        #"{"id":"1","choices":[{"message":{"role":"assistant",\#(call)},"finish_reason":"tool_calls"}]}"#
                    ])
                }
                return .init(chunks: [
                    "data: {\"id\":\"1\",\"choices\":[{\"delta\":{\(call)},\"finish_reason\":\"tool_calls\"}]}\n\n"
                ])
            case .responses, .openResponses:
                let response = #"""
                    {"id":"r1","status":"completed","output":[{"type":"function_call","call_id":"c1","name":"ping","arguments":"{}"}]}
                    """#
                return .init(chunks: [
                    streaming ? "data: {\"type\":\"response.completed\",\"response\":\(response)}\n\n" : response
                ])
            case .anthropic:
                let block = #"{"type":"tool_use","id":"c1","name":"ping","input":{}}"#
                guard streaming else {
                    return .init(chunks: [
                        #"{"id":"m1","type":"message","role":"assistant","content":[\#(block)],"model":"test","stop_reason":"tool_use"}"#
                    ])
                }
                return .init(chunks: [
                    "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":\(block)}\n\n",
                    "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
                    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"}}\n\n",
                    "data: {\"type\":\"message_stop\"}\n\n",
                ])
            case .gemini:
                let response = #"""
                    {"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"ping","args":{}}}]},"finishReason":"STOP"}]}
                    """#
                return .init(chunks: [streaming ? "data: \(response)\n\n" : response])
            case .ollama:
                return .init(chunks: [
                    #"""
                    {"model":"test","created_at":"2026-01-01T00:00:00Z","message":{"role":"assistant","content":"","tool_calls":[{"function":{"name":"ping","arguments":{}}}]},"done":true}
                    """# + "\n"
                ])
            }
        }
    }

    struct Ping: Tool {
        let name = "ping"
        let description = "Pings"
        let callCount = Locked(0)

        @Generable
        struct Arguments {}

        func call(arguments: Arguments) async throws -> String {
            callCount.withLock { $0 += 1 }
            return "pong"
        }
    }

    private static func respond(in session: LanguageModelSession, streaming: Bool) async throws {
        if streaming {
            _ = try await session.streamResponse(to: "Hi").collect()
        } else {
            _ = try await session.respond(to: "Hi")
        }
    }

    /// The description of the context-size error that a session throws.
    private static func contextSizeError(
        from session: LanguageModelSession,
        streaming: Bool,
        sourceLocation: SourceLocation = #_sourceLocation
    ) async throws -> String {
        let error = try await #require(
            throws: LanguageModelSession.GenerationError.self,
            sourceLocation: sourceLocation
        ) {
            try await respond(in: session, streaming: streaming)
        }
        guard case .exceededContextWindowSize(let context) = error else {
            Issue.record("Unexpected error: \(error)", sourceLocation: sourceLocation)
            return ""
        }
        #expect(error.localizedDescription == context.debugDescription, sourceLocation: sourceLocation)
        return context.debugDescription
    }

    // MARK: - Each provider

    @Test(arguments: Provider.allCases, [false, true])
    func throwsBeforeTheFirstReply(provider: Provider, streaming: Bool) async throws {
        let transport = FakeTransport(replies: [.init(status: .badRequest, chunks: [provider.tooLong])])
        let session = LanguageModelSession(model: provider.model(transport))

        let description = try await Self.contextSizeError(from: session, streaming: streaming)
        #expect(description.contains("Status 400"))
        #expect(description.contains(provider.message))
        #expect(!description.contains("{"))
    }

    @Test(arguments: Provider.allCases, [false, true])
    func throwsDuringAToolRound(provider: Provider, streaming: Bool) async throws {
        let tool = Ping()
        let transport = FakeTransport(replies: [
            provider.toolCall(streaming: streaming),
            .init(status: .badRequest, chunks: [provider.tooLong]),
        ])
        let session = LanguageModelSession(model: provider.model(transport), tools: [tool])

        let description = try await Self.contextSizeError(from: session, streaming: streaming)
        #expect(description.contains(provider.message))
        #expect(tool.callCount.withLock { $0 } == 1)
        #expect(transport.requests.count == 2)
    }

    @Test(arguments: [Provider.chatCompletions, .responses, .openResponses, .anthropic, .gemini])
    func throwsForAnErrorEventInAStream(provider: Provider) async throws {
        let event =
            switch provider {
            case .responses:
                #"{"type":"error","code":"context_length_exceeded","message":"Too long","param":null,"sequence_number":2}"#
            case .openResponses:
                #"""
                {"type":"error","error":{"type":"invalid_request_error","code":"context_length_exceeded","message":"Too long","param":"input"},"sequence_number":2}
                """#
            default: provider.tooLong
            }
        let transport = FakeTransport(replies: [.init(chunks: ["data: \(event)\n\n"])])
        let session = LanguageModelSession(model: provider.model(transport))

        let description = try await Self.contextSizeError(from: session, streaming: true)
        #expect(description.contains("Provider error (Status 200)"))
        let isShort = provider == .responses || provider == .openResponses
        #expect(description.contains(isShort ? "Too long" : provider.message))
        #expect(!description.contains("{"))
    }

    @Test(arguments: [Provider.chatCompletions, .responses, .openResponses, .anthropic, .gemini])
    func throwsForASuccessfulReplyThatIsOnlyAnError(provider: Provider) async throws {
        let transport = FakeTransport(replies: [.init(chunks: [provider.tooLong])])
        let session = LanguageModelSession(model: provider.model(transport))

        let description = try await Self.contextSizeError(from: session, streaming: false)
        #expect(description.contains("Provider error (Status 200)"))
        #expect(description.contains(provider.message))
        #expect(!description.contains("{"))
    }

    /// OpenRouter gives its own code in the metadata, and the error comes with the choice that it ended.
    @Test func throwsForAnErrorInAChoice() async throws {
        let reply = #"""
            {"id":"gen-1","choices":[{"message":{"role":"assistant","content":"Partial"},"finish_reason":"error",\#
            "error":{"code":400,"message":"Too long","metadata":{"error_type":"context_length_exceeded"}}}]}
            """#
        let transport = FakeTransport(replies: [.init(chunks: [reply])])
        let session = LanguageModelSession(model: Provider.chatCompletions.model(transport))

        let description = try await Self.contextSizeError(from: session, streaming: false)
        #expect(description.contains("context_length_exceeded: Too long"))
        #expect(!description.contains("Partial"))
    }

    @Test(arguments: [
        #"request (4166 tokens) exceeds the available context size (4096 tokens), try increasing it"#,
        // Ollama 0.30 to 0.40.3
        #"{\"error\":{\"code\":400,\"message\":\"any text\",\"type\":\"exceed_context_size_error\"}}"#,
    ])
    func throwsForAnErrorLineInOllamasStream(error: String) async throws {
        let transport = FakeTransport(replies: [
            .init(chunks: [
                #"""
                {"model":"test","created_at":"2026-01-01T00:00:00Z","message":{"role":"assistant","content":"Hel"},"done":false}
                """# + "\n",
                #"{"error":"\#(error)"}"# + "\n",
            ])
        ])
        let session = LanguageModelSession(model: Provider.ollama.model(transport))

        let description = try await Self.contextSizeError(from: session, streaming: true)
        #expect(description.contains(" Ollama: "))
        #expect(!description.contains("{"))
    }

    @Test(arguments: [Provider.responses, .openResponses], [false, true])
    func throwsForAFailedResponse(provider: Provider, streaming: Bool) async throws {
        let errors = [
            #"{"code":"context_length_exceeded","message":"Your input is too long."}"#,
            #"{"code":"invalid_prompt","message":"Your input exceeds the context window\nof this model. Please try again."}"#,
        ]
        for error in errors {
            let response = #"{"id":"r1","status":"failed","error":\#(error),"output":[]}"#
            let reply = streaming ? "data: {\"type\":\"response.failed\",\"response\":\(response)}\n\n" : response
            let session = LanguageModelSession(model: provider.model(FakeTransport(replies: [.init(chunks: [reply])])))

            let description = try await Self.contextSizeError(from: session, streaming: streaming)
            #expect(description.contains("The response failed ("))
            #expect(description.contains("Your input"))
        }
    }

    @Test(arguments: [Provider.responses, .openResponses], [false, true])
    func readsOpenRoutersCodeOfAFailedResponse(provider: Provider, streaming: Bool) async throws {
        let response = #"""
            {"id":"r1","status":"failed","error_type":"context_length_exceeded","error":{"code":"invalid_prompt","message":"any text"},"output":[]}
            """#
        let reply = streaming ? "data: {\"type\":\"response.failed\",\"response\":\(response)}\n\n" : response
        for status in [HTTPResponse.Status.ok, .badRequest] {
            let chunk = status == .ok ? reply : response
            let transport = FakeTransport(replies: [.init(status: status, chunks: [chunk])])
            let session = LanguageModelSession(model: provider.model(transport))

            let description = try await Self.contextSizeError(from: session, streaming: streaming)
            #expect(description.contains("any text"))
        }
    }

    @Test(arguments: [Provider.responses, .openResponses], [false, true])
    func keepsTheErrorOfOtherFailedResponses(provider: Provider, streaming: Bool) async throws {
        let error = #"{"code":"rate_limit_exceeded","message":"Request too large: Limit 30000, Requested 40000."}"#
        let response = #"{"id":"r1","status":"failed","error":\#(error),"output":[]}"#
        let reply = streaming ? "data: {\"type\":\"response.failed\",\"response\":\(response)}\n\n" : response
        let session = LanguageModelSession(model: provider.model(FakeTransport(replies: [.init(chunks: [reply])])))

        let thrown = await #expect(throws: (any Error).self) {
            try await Self.respond(in: session, streaming: streaming)
        }
        #expect(thrown is OpenAILanguageModelError || thrown is OpenResponsesLanguageModelError)
    }

    // MARK: - Forms of the error

    private static func thrownError(status: Int, body: String) async throws -> any Error {
        let transport = FakeTransport(replies: [.init(status: .init(code: status), chunks: [body])])
        let session = LanguageModelSession(model: Provider.chatCompletions.model(transport))
        return try await #require(throws: (any Error).self) { try await session.respond(to: "Hi") }
    }

    private static func body(message: String) throws -> String {
        let error = ["message": message, "type": "BadRequestError"]
        return String(decoding: try JSONEncoder().encode(["error": error]), as: UTF8.self)
    }

    @Test(arguments: [
        "Your input exceeds the context window of this model. Please adjust your input and try again.",
        // vLLM
        "This model's maximum context length is 8192 tokens. However, your prompt contains 9000 input tokens, which exceeds this limit even without any output tokens. Please reduce the length of the input prompt. (parameter=input_tokens, value=9000)",
        "This model's maximum context length is 8192 tokens. However, your prompt fills it with 8192 input tokens, leaving no room for output tokens. Please reduce the length of the input prompt.",
        "This model's maximum context length is 4096 tokens. However, you requested 5000 tokens (4000 in the messages, 1000 in the completion). Please reduce the length of the messages or completion.",
        "'max_tokens' or 'max_completion_tokens' is too large: 1000. This model's maximum context length is 4096 tokens and your request has 4000 input tokens (1000 > 4096 - 4000).",
        "The decoder prompt (length 9000) is longer than the maximum model length of 8192. Make sure that `max_model_len` is no smaller than the number of text tokens.",
        "The engine prompt length 9000 exceeds the max_model_len 8192. Please reduce prompt.",
        "You passed 9000 input tokens and requested 100 output tokens. However, the model's context length is only 8192 tokens, resulting in a maximum input length of 8092 tokens. Please reduce the length of the input prompt.",
        "You passed 900000 input characters and requested 100 output tokens. However, the model's context length is only 8192 tokens, resulting in a maximum input length of 8092 tokens (at most 647360 characters). Please reduce the length of the input prompt.",
        // SGLang
        "Input length (9000 tokens) exceeds the maximum allowed length (8186 tokens). This model's maximum context length is 8192 tokens on this server.",
        "Requested token count exceeds the model's maximum context length. This model's maximum context length is 8192 tokens on this server.",
        "The input (9000 tokens) is longer than the model's context length (8192 tokens).",
        "Multimodal prompt is too long after expanding multimodal tokens. Input length (9000 tokens) exceeds the maximum allowed length (8186 tokens).",
        // LM Studio
        "The number of tokens to keep from the initial prompt is greater than the context length. Try to load the model with a larger context length, or provide a shorter input",
        "<LM Studio error> Trying to keep the first 15857 tokens when context the overflows. However, the model is loaded with context length of only 4096 tokens, which is not enough.",
        // llama-server before the code
        "the request exceeds the available context size. try increasing the context size or enable context shift",
        // Ollama
        "the prompt is longer than the context length currently available to the model; shorten the prompt, adjust the context length in settings, or use a model with a longer context length",
        "the input length exceeds the context length",
        "input length (628855 tokens) exceeds the model's maximum context length (262144 tokens)",
        "molmo3: input length (40000 tokens) exceeds the model's maximum context length (36864 tokens)",
        "The prompt is too long: 219245, model maximum context length: 196608 (ref: fdf245cd)",
        "prompt too long; exceeded max context length by 27323 tokens (ref: e7078ae9)",
        // Anthropic and Gemini
        "input length and `max_tokens` exceed context limit: 198882 + 21333 > 200000, decrease input length or `max_tokens` and try again",
        "The input token count exceeds the maximum number of tokens allowed (1048576).",
        "Unable to submit request because the input token count is 106244 but model only supports up to 65536. Reduce the input token count and try again.",
        // Gateways and other hosts
        "This endpoint's maximum context length is 131072 tokens. However, you requested about 135349 tokens (60662 of text input, 10687 of tool input, 64000 in the output).",
        "Prompt contains 277504 tokens and 0 draft tokens, too large for model with 131072 maximum context length",
        "This model's maximum prompt length is 131072 but the request contains 136973 tokens.",
    ])
    func recognizesTheMessage(message: String) async throws {
        let error = try await Self.thrownError(status: 400, body: Self.body(message: message))
        guard case LanguageModelSession.GenerationError.exceededContextWindowSize(let context) = error else {
            Issue.record("Unexpected error: \(error)")
            return
        }
        #expect(context.debugDescription.contains("Status 400"))
    }

    @Test(arguments: [
        // llama-server
        (
            400,
            #"""
            {"error":{"code":400,"message":"any text","type":"exceed_context_size_error","n_prompt_tokens":4166,"n_ctx":4096}}
            """#
        ),
        // vLLM before 0.11
        (
            400,
            #"""
            {"object":"error","message":"This model's maximum context length is 8192 tokens. However, you requested 9000 tokens in the messages, Please reduce the length of the messages.","type":"BadRequestError","param":null,"code":400}
            """#
        ),
        // OpenRouter
        (400, #"{"error":{"code":400,"message":"any text","metadata":{"error_type":"context_length_exceeded"}}}"#),
        // Ollama 0.30 to 0.40.3
        (
            400,
            #"{"error":"{\"error\":{\"code\":400,\"message\":\"any text\",\"type\":\"exceed_context_size_error\"}}"}"#
        ),
        // Gemini without server-sent events
        (
            400,
            #"""
            [{"error":{"code":400,"message":"The input token count exceeds the maximum number of tokens allowed 1048576.","status":"INVALID_ARGUMENT"}}]
            """#
        ),
        // Claude on Vertex AI
        (413, #"{"type":"error","error":{"type":"invalid_request_error","message":"Prompt is too long"}}"#),
    ])
    func recognizesTheBody(status: Int, body: String) async throws {
        let error = try await Self.thrownError(status: status, body: body)
        guard case LanguageModelSession.GenerationError.exceededContextWindowSize(let context) = error else {
            Issue.record("Unexpected error: \(error)")
            return
        }
        #expect(context.debugDescription.contains("Status \(status)"))
        #expect(!context.debugDescription.contains("{"))
    }

    @Test(arguments: [
        // OpenRouter sends the developer's ID next to the error.
        (
            #"""
            {"error":{"code":400,"message":"any text","metadata":{"error_type":"context_length_exceeded"}},"user_id":"user_1"}
            """#,
            "HTTP error (Status 400): context_length_exceeded: any text"
        ),
        // The body stays if it has no message.
        (
            #"{"error":{"code":"context_length_exceeded"}}"#,
            #"HTTP error (Status 400): {"error":{"code":"context_length_exceeded"}}"#
        ),
    ])
    func describesTheCodeAndTheMessage(body: String, details: String) async throws {
        let error = try await Self.thrownError(status: 400, body: body)
        #expect(error.localizedDescription == "The request doesn't fit in the model's context. \(details)")
    }

    // MARK: - Other errors

    @Test(arguments: [
        // Limits of the output
        "max_tokens is too large: 14817. This model supports at most 4096 completion tokens, whereas you provided 14817.",
        "max_tokens: 999999 > 64000, which is the maximum allowed number of output tokens for claude-sonnet-4-5",
        "max_tokens=65 cannot be greater than max_model_len=64. Please request fewer output tokens.",
        "max_tokens (90000) exceeds model's maximum output tokens (65536)",
        "Unable to submit request because it has a maxOutputTokens value of 131072 but the supported range is from 1 (inclusive) to 65537 (exclusive).",
        // Limits of other things
        "Request payload size exceeds the limit: 20971520 bytes.",
        "Unable to submit request because it has 12 video files but the model only supports up to 10.",
        "Invalid 'input': string too long. Expected a string with maximum length 256000, but got a string with length 351673 instead.",
        "input (541 tokens) is too large to process. increase the physical batch size (current batch size: 512)",
        // An unknown text, and one that quotes the prompt
        "The conversation is too long.",
        "Invalid message: 'prompt is too long: 230024 tokens > 200000 maximum'",
        "1 validation error: input_value=\"This model's maximum context length is 8192 tokens. However, your prompt\"",
        "",
    ])
    func keepsTheErrorOfOtherBadRequests(message: String) async throws {
        let body = try Self.body(message: message)
        let error = try #require(try await Self.thrownError(status: 400, body: body) as? HTTPTransportError)
        #expect(error.kind == .httpError)
        #expect(error.response?.status == .badRequest)
        #expect(error.body == Data(body.utf8))
    }

    @Test(arguments: [
        (400, "Bad Request"),
        (400, "[]"),
        (400, #"{"error":null}"#),
        // The prompt's text and codes outside the error's own fields
        (400, #"{"error":{"message":"Bad schema","code":"invalid_json_schema"},"input":"context_length_exceeded"}"#),
        (401, #"{"error":{"message":"prompt is too long"}}"#),
        // A limit of tokens for each minute
        (
            429,
            #"{"error":{"message":"Request too large on tokens per min (TPM)","code":"rate_limit_exceeded"}}"#
        ),
        (429, #"{"error":{"message":"prompt is too long","type":"rate_limit_error"}}"#),
        // Limits of the body's bytes
        (413, #"{"error":{"type":"request_too_large","message":"Request exceeds the maximum size"}}"#),
        // llama-server sends this to every request that shares a full cache.
        (500, #"{"error":{"code":500,"message":"Context size has been exceeded.","type":"server_error"}}"#),
    ])
    func keepsTheErrorOfOtherReplies(status: Int, body: String) async throws {
        let error = try #require(try await Self.thrownError(status: status, body: body) as? HTTPTransportError)
        #expect(error.response?.status.code == status)
        #expect(error.body == Data(body.utf8))
    }

    // MARK: - Local models

    @Test func localModelsGiveTheTokenCounts() throws {
        try requireRoomForResponse(promptTokenCount: 127, contextSize: 128)
        for count in [128, 130] {
            let error = try #require(throws: LanguageModelSession.GenerationError.self) {
                try requireRoomForResponse(promptTokenCount: count, contextSize: 128)
            }
            guard case .exceededContextWindowSize(let context) = error else {
                Issue.record("Unexpected error: \(error)")
                return
            }
            #expect(context.debugDescription == "The prompt has \(count) tokens, and the model's context holds 128.")
        }
    }

    #if Llama
        /// The check comes before the first use of the model, so the test needs none.
        @Test func llamaChecksThePromptBeforeItUsesTheModel() throws {
            let model = LlamaLanguageModel(modelPath: "/nonexistent.gguf")
            let pointer = try #require(OpaquePointer(bitPattern: 1))
            let error = try #require(throws: LanguageModelSession.GenerationError.self) {
                _ = try model.prepareInitialBatch(
                    batch: pointer,
                    promptTokens: Array(repeating: 1, count: 256),
                    model: pointer,
                    vocab: pointer,
                    context: pointer,
                    batchSize: 512,
                    contextSize: 256
                )
            }
            guard case .exceededContextWindowSize(let context) = error else {
                Issue.record("Unexpected error: \(error)")
                return
            }
            #expect(context.debugDescription.contains("256 tokens"))
        }
    #endif
}

// MARK: - README recipe

// The code of "Long Conversations" in the README.

extension Transcript {
    /// The transcript without the older half of its turns, or `nil` if only instructions are left.
    fileprivate func droppingOlderTurns() -> Transcript? {
        let instructions = prefix { entry in
            if case .instructions = entry { true } else { false }
        }
        guard count > instructions.count else { return nil }
        // Each turn ends with a response.
        let ends = indices.filter { index in
            if case .response = self[index] { true } else { false }
        }
        let start = ends.isEmpty ? endIndex : ends[(ends.count - 1) / 2] + 1
        return Transcript(entries: Array(instructions) + self[start...])
    }
}

private func respond(
    to prompt: String,
    in session: LanguageModelSession,
    model: any LanguageModel,
    options: GenerationOptions = GenerationOptions()
) async throws -> (answer: String, session: LanguageModelSession) {
    var attempt = session
    while true {
        // Without this policy, the history keeps the prompt that failed.
        attempt.transcriptErrorHandlingPolicy = .revertTranscript
        do {
            return (try await attempt.respond(to: prompt, options: options).content, attempt)
        } catch let error as LanguageModelSession.GenerationError {
            guard case .exceededContextWindowSize = error,
                let history = attempt.transcript.droppingOlderTurns()
            else { throw error }
            let shorter = LanguageModelSession(model: model, tools: attempt.tools, transcript: history)
            shorter.toolExecutionDelegate = attempt.toolExecutionDelegate
            attempt = shorter
        }
    }
}

@Suite("Long conversations recipe")
struct LongConversationsRecipeTests {
    private static let tooLong = FakeTransport.Reply(
        status: .badRequest,
        chunks: [ContextSizeErrorTests.Provider.chatCompletions.tooLong]
    )

    private static let done =
        #"{"id":"1","choices":[{"message":{"role":"assistant","content":"Done"},"finish_reason":"stop"}]}"#

    private static func session(_ model: any LanguageModel) -> LanguageModelSession {
        var entries: [Transcript.Entry] = [
            .instructions(.init(segments: [.text(.init(content: "Be brief."))], toolDefinitions: []))
        ]
        for turn in 1 ... 3 {
            entries.append(.prompt(.init(segments: [.text(.init(content: "Question \(turn)"))])))
            entries.append(.response(.init(assetIDs: [], segments: [.text(.init(content: "Answer \(turn)"))])))
        }
        return LanguageModelSession(model: model, transcript: Transcript(entries: entries))
    }

    /// The texts of the messages in each request.
    private static func messages(in transport: FakeTransport) throws -> [[String]] {
        try transport.bodies.map { body in
            let json = try JSONDecoder().decode(JSONValue.self, from: body)
            return try #require(json.objectValue?["messages"]?.arrayValue).map { message in
                let content = message.objectValue?["content"]
                return content?.stringValue ?? content?.arrayValue?.first?.objectValue?["text"]?.stringValue ?? ""
            }
        }
    }

    @Test func triesAgainWithAShorterHistory() async throws {
        let transport = FakeTransport(replies: [Self.tooLong, Self.tooLong, .init(chunks: [Self.done])])
        let model = ContextSizeErrorTests.Provider.chatCompletions.model(transport)
        let session = Self.session(model)

        let reply = try await respond(to: "Now", in: session, model: model)
        #expect(reply.answer == "Done")
        #expect(reply.session.transcript.count == 3)
        #expect(
            try Self.messages(in: transport) == [
                ["Be brief.", "Question 1", "Answer 1", "Question 2", "Answer 2", "Question 3", "Answer 3", "Now"],
                ["Be brief.", "Question 3", "Answer 3", "Now"],
                ["Be brief.", "Now"],
            ]
        )
    }

    @Test func throwsWhenThePromptDoesNotFitByItself() async throws {
        let transport = FakeTransport(replies: [Self.tooLong, Self.tooLong, Self.tooLong])
        let model = ContextSizeErrorTests.Provider.chatCompletions.model(transport)
        let session = Self.session(model)

        await #expect(throws: LanguageModelSession.GenerationError.self) {
            _ = try await respond(to: "Now", in: session, model: model)
        }
        #expect(transport.requests.count == 3)
        // The caller's session keeps its history, without the prompt that failed.
        #expect(session.transcript.count == 7)
    }

    @Test func dropsAPromptWithoutAResponse() async throws {
        let transport = FakeTransport(replies: [Self.tooLong, .init(chunks: [Self.done])])
        let model = ContextSizeErrorTests.Provider.chatCompletions.model(transport)
        let history: [Transcript.Entry] = [
            .instructions(.init(segments: [.text(.init(content: "Be brief."))], toolDefinitions: [])),
            .prompt(.init(segments: [.text(.init(content: "A long prompt that failed"))])),
        ]
        let session = LanguageModelSession(model: model, transcript: Transcript(entries: history))

        _ = try await respond(to: "Now", in: session, model: model)
        #expect(try Self.messages(in: transport).last == ["Be brief.", "Now"])
    }

    @Test func worksWithASessionOfAMainActorClass() async throws {
        @MainActor final class Chat {
            var session: LanguageModelSession
            let model: any LanguageModel

            init(session: LanguageModelSession, model: any LanguageModel) {
                self.session = session
                self.model = model
            }

            func send(_ prompt: String) async throws -> String {
                let reply = try await respond(to: prompt, in: session, model: model)
                session = reply.session
                return reply.answer
            }
        }

        let transport = FakeTransport(replies: [Self.tooLong, .init(chunks: [Self.done]), .init(chunks: [Self.done])])
        let model = ContextSizeErrorTests.Provider.chatCompletions.model(transport)
        let chat = await Chat(session: Self.session(model), model: model)

        #expect(try await chat.send("Now") == "Done")
        #expect(try await chat.send("Next") == "Done")
        #expect(
            try Self.messages(in: transport).last == ["Be brief.", "Question 3", "Answer 3", "Now", "Done", "Next"]
        )
    }

    @Test func keepsWholeTurnsTheToolsAndTheDelegate() async throws {
        final class Delegate: ToolExecutionDelegate {}

        func text(_ text: String) -> [Transcript.Segment] { [.text(.init(content: text))] }
        let call = Transcript.ToolCall(id: "c1", toolName: "ping", arguments: GeneratedContent(properties: [:]))
        // The second prompt is a message that a delegate added in the middle of the first turn.
        let history: [Transcript.Entry] = [
            .prompt(.init(segments: text("Question 1"))),
            .toolCalls(.init([call])),
            .toolOutput(.init(id: "c1", toolName: "ping", segments: text("pong"))),
            .prompt(.init(segments: text("Be quick"))),
            .response(.init(assetIDs: [], segments: text("Answer 1"))),
            .prompt(.init(segments: text("Question 2"))),
            .response(.init(assetIDs: [], segments: text("Answer 2"))),
        ]
        let transport = FakeTransport(replies: [Self.tooLong, .init(chunks: [Self.done])])
        let model = ContextSizeErrorTests.Provider.chatCompletions.model(transport)
        let session = LanguageModelSession(
            model: model,
            tools: [ContextSizeErrorTests.Ping()],
            transcript: Transcript(entries: history)
        )
        let delegate = Delegate()
        session.toolExecutionDelegate = delegate

        let options = GenerationOptions(temperature: 0.5)
        let reply = try await respond(to: "Now", in: session, model: model, options: options)
        #expect(try Self.messages(in: transport).last == ["Question 2", "Answer 2", "Now"])
        #expect(
            try transport.bodies.allSatisfy { body in
                let json = try JSONDecoder().decode(JSONValue.self, from: body).objectValue
                return json?["tools"]?.arrayValue?.count == 1 && json?["temperature"] == .double(0.5)
            }
        )
        #expect(reply.session !== session)
        #expect(reply.session.toolExecutionDelegate as? Delegate === delegate)
    }
}
