import Foundation
import HTTPTypes
import Testing

// Exercise the public error surface through each provider's actual stream decoder.
import AnyLanguageModel

@Suite("Provider stream errors")
struct ProviderStreamErrorTests {
    enum Provider: CaseIterable, Sendable {
        case anthropic, chatCompletions, responses, openResponses, gemini

        var partial: String {
            switch self {
            case .anthropic:
                return
                    #"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Partial answer"}}"#
            case .chatCompletions:
                return #"{"id":"fixture","choices":[{"delta":{"content":"Partial answer"}}]}"#
            case .responses, .openResponses:
                return #"{"type":"response.output_text.delta","delta":"Partial answer","sequence_number":0}"#
            case .gemini:
                return #"{"candidates":[{"content":{"role":"model","parts":[{"text":"Partial answer"}]}}]}"#
            }
        }

        var failure: String {
            switch self {
            case .anthropic:
                return #"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#
            case .chatCompletions:
                return #"{"error":{"type":"server_error","code":"fixture_error","message":"Fixture failure"}}"#
            case .responses, .openResponses:
                return
                    #"{"type":"error","code":"fixture_error","message":"Fixture failure","param":null,"sequence_number":1}"#
            case .gemini:
                return #"{"error":{"code":500,"status":"INTERNAL","message":"Fixture failure"}}"#
            }
        }

        func model(transport: any HTTPTransport) -> any LanguageModel {
            switch self {
            case .anthropic:
                return AnthropicLanguageModel(apiKey: "fixture", model: "fixture", transport: transport)
            case .chatCompletions:
                return OpenAILanguageModel(
                    apiKey: "fixture",
                    model: "fixture",
                    apiVariant: .chatCompletions,
                    transport: transport
                )
            case .responses:
                return OpenAILanguageModel(
                    apiKey: "fixture",
                    model: "fixture",
                    apiVariant: .responses,
                    transport: transport
                )
            case .openResponses:
                return OpenResponsesLanguageModel(
                    baseURL: URL(string: "https://fixture.invalid")!,
                    apiKey: "fixture",
                    model: "fixture",
                    transport: transport
                )
            case .gemini:
                return GeminiLanguageModel(apiKey: "fixture", model: "fixture", transport: transport)
            }
        }
    }

    @Test(arguments: Provider.allCases, [false, true])
    func knownFailureTerminatesTheStream(provider: Provider, includePartial: Bool) async throws {
        let events = (includePartial ? [provider.partial] : []) + [provider.failure]
        let body = events.map { "data: \($0)\n\n" }.joined()
        let requestID = HTTPField.Name("X-Request-ID")!
        // Split the failure across transport chunks as well as SSE events.
        let middle = body.index(body.startIndex, offsetBy: body.count / 2)
        let transport = FakeTransport(replies: [
            .init(
                headerFields: [requestID: "fixture-request"],
                chunks: [String(body[..<middle]), String(body[middle...])]
            )
        ])
        let session = LanguageModelSession(model: provider.model(transport: transport))
        var snapshots: [String] = []
        let error = try await #require(throws: HTTPTransportError.self) {
            for try await snapshot in session.streamResponse(to: "Question") {
                snapshots.append(snapshot.content)
            }
        }
        #expect(snapshots == (includePartial ? ["Partial answer"] : []))
        #expect(error.kind == .providerError)
        #expect(error.response?.status == .ok)
        #expect(error.response?.headerFields[requestID] == "fixture-request")
        #expect(error.body == Data(provider.failure.utf8))
        #expect(error.underlyingError == nil)
        #expect(error.description.contains(provider.failure))
    }

    /// The whole body of a successful response is the provider's error.
    @Test(arguments: Provider.allCases)
    func aReplyThatIsOnlyAnErrorThrowsIt(provider: Provider) async throws {
        let requestID = HTTPField.Name("X-Request-ID")!
        // A request without streaming gets the same body from the Responses API as from Chat Completions.
        let failure =
            switch provider {
            case .responses, .openResponses: Provider.chatCompletions.failure
            default: provider.failure
            }
        let transport = FakeTransport(replies: [
            .init(headerFields: [requestID: "fixture-request"], chunks: [failure])
        ])
        let session = LanguageModelSession(model: provider.model(transport: transport))

        let error = try await #require(throws: HTTPTransportError.self) {
            try await session.respond(to: "Question")
        }

        #expect(error.kind == .providerError)
        #expect(error.response?.status == .ok)
        #expect(error.response?.headerFields[requestID] == "fixture-request")
        #expect(error.body == Data(failure.utf8))
        #expect(error.underlyingError == nil)
        #expect(error.description.contains(failure))
    }

    /// OpenRouter's code is a number, and a failed reply can have an empty list of choices.
    @Test(arguments: [
        #"{"error":{"code":502,"message":"Provider returned error","metadata":{"provider_name":"Fixture"}},"user_id":"u"}"#,
        #"{"id":"gen-1","choices":[],"error":{"code":502,"message":"Provider returned error"}}"#,
        #"{"status":502,"error":{"code":502,"message":"Provider returned error"}}"#,
        #"""
        {"id":"gen-1","choices":[{"message":{"role":"assistant","content":"Partial"},"finish_reason":"error",\#
        "error":{"code":502,"message":"Provider disconnected","metadata":{"error_type":"provider_unavailable"}}}]}
        """#,
    ])
    func openRoutersErrorIsTheSameWithAndWithoutStreaming(body: String) async throws {
        var descriptions: [String] = []
        for chunk in [body, "data: \(body)\n\n"] {
            let transport = FakeTransport(replies: [.init(chunks: [chunk])])
            let session = LanguageModelSession(model: Provider.chatCompletions.model(transport: transport))
            let error = try await #require(throws: HTTPTransportError.self) {
                if chunk == body {
                    _ = try await session.respond(to: "Question")
                } else {
                    _ = try await session.streamResponse(to: "Question").collect()
                }
            }
            #expect(error.kind == .providerError)
            descriptions.append(error.description)
        }
        #expect(descriptions.first == "Provider error (Status 200): \(body)")
        #expect(descriptions.first == descriptions.last)
    }

    /// Only the status of a Responses API reply says that it failed.
    @Test(
        arguments: [Provider.responses, .openResponses],
        [
            #""output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Answer"}]}]"#,
            #""output_text":"Answer""#,
        ]
    )
    func aResponsesReplyWithOutputIsAnAnswer(provider: Provider, output: String) async throws {
        for status in ["", #""status":"completed","#] {
            let body = #"{"id":"1",\#(status)\#(output),"error":{"code":"server_error","message":"Fixture failure"}}"#
            let transport = FakeTransport(replies: [.init(chunks: [body])])
            let session = LanguageModelSession(model: provider.model(transport: transport))

            #expect(try await session.respond(to: "Question").content == "Answer")
        }
    }

    /// `error` is `null`, or has no message, in the reply or in its choice.
    @Test(arguments: ["null", #"{"type":"metadata"}"#])
    func aReplyWithoutAnErrorMessageIsAnAnswer(error: String) async throws {
        let message = #""message":{"role":"assistant","content":"Answer"}"#
        for body in [
            #"{"id":"1","choices":[{\#(message)}],"error":\#(error)}"#,
            #"{"id":"1","choices":[{\#(message),"error":\#(error)}]}"#,
        ] {
            let transport = FakeTransport(replies: [.init(chunks: [body])])
            let session = LanguageModelSession(model: Provider.chatCompletions.model(transport: transport))

            #expect(try await session.respond(to: "Question").content == "Answer")
        }
    }

    @Test(arguments: [false, true])
    func anthropicCountsUsageBeforeStreamError(includePartial: Bool) async throws {
        let provider = Provider.anthropic
        let start = """
            {"type":"message_start","message":{"id":"fixture","type":"message","role":"assistant",\
            "model":"fixture","content":[],"usage":{"input_tokens":13,"output_tokens":1}}}
            """
        let events = [start] + (includePartial ? [provider.partial] : []) + [provider.failure]
        let chunks = events.map { "data: \($0)\n\n" }
        let transport = FakeTransport(replies: [.init(chunks: chunks)])
        let session = LanguageModelSession(model: provider.model(transport: transport))
        var snapshots: [String] = []
        let error = try await #require(throws: HTTPTransportError.self) {
            for try await snapshot in session.streamResponse(to: "Question") {
                snapshots.append(snapshot.content)
            }
        }
        #expect(error.kind == .providerError)
        #expect(snapshots == (includePartial ? ["Partial answer"] : []))
        #expect(session.usage.input.totalTokenCount == 13)
        #expect(session.usage.output.totalTokenCount == 1)
    }

    @Test(arguments: Provider.allCases)
    func informationalAndUnknownEventsStillAllowNormalCompletion(provider: Provider) async throws {
        let events = [
            #"{"type":"ping"}"#,
            #"{"type":"future.event","message":"informational"}"#,
            #"{"type":"future.event","error":{"message":"metadata"}}"#,
            #"{"error":null}"#,
            #"{"error":{"type":"metadata"}}"#,
            "not-json",
            provider.partial,
            "[DONE]",
        ]
        let body = events.map { "data: \($0)\n\n" }.joined()
        let transport = FakeTransport(replies: [.init(chunks: [body])])
        let session = LanguageModelSession(model: provider.model(transport: transport))
        let response = try await session.streamResponse(to: "Question").collect()
        #expect(response.content == "Partial answer")
    }
}
