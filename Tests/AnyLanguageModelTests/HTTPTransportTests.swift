import Foundation
import HTTPTypes
import HTTPTypesFoundation
import Testing

#if canImport(AsyncHTTPClient)
    import AsyncHTTPClient
#endif

@testable import AnyLanguageModel

@Suite("HTTPTransport")
struct HTTPTransportTests {
    static let ollama = URL(string: "http://localhost:11434")!

    @Test func modelSendsItsRequestThroughTheTransport() async throws {
        let transport = FakeTransport(replies: [
            .init(chunks: [
                #"{"model":"m","created_at":"2026-10-18T10:00:00.000Z","mess"#,
                #"age":{"role":"assistant","content":"Hello"},"done":true}"#,
            ])
        ])
        let model = OllamaLanguageModel(baseURL: Self.ollama, model: "m", transport: transport)
        let response = try await LanguageModelSession(model: model).respond(to: "Hi")

        #expect(response.content == "Hello")
        let request = try #require(transport.requests.first)
        #expect(request.method == .post)
        #expect(request.path == "/api/chat")
        #expect(request.headerFields[.contentType] == "application/json")
        #expect(String(decoding: try #require(transport.bodies.first), as: UTF8.self).contains(#""model":"m""#))
        #expect(transport.handled == 1)
    }

    @Test func streamedLinesSplitAcrossChunksAreRead() async throws {
        let transport = FakeTransport(replies: [
            .init(chunks: [
                #"{"model":"m","created_at":"2026-10-18T10:00:00.000Z","message":{"role":"assistant","content":"Hel"},"done":false}"#
                    + "\n" + #"{"model":"m","created_at":"2026-10-18T10:00:00.000Z","message":{"role":"ass"#,
                #"istant","content":"lo"},"done":false}"# + "\n",
                #"{"model":"m","created_at":"2026-10-18T10:00:00.000Z","message":{"role":"assistant","content":""},"done":true}"#,
            ])
        ])
        let model = OllamaLanguageModel(baseURL: Self.ollama, model: "m", transport: transport)
        let response = try await LanguageModelSession(model: model).streamResponse(to: "Hi").collect()

        #expect(response.content == "Hello")
    }

    @Test func streamedEmptyCRLFLinesAreSkipped() async throws {
        let transport = FakeTransport(replies: [
            .init(chunks: [
                "\r\n"
                    + #"{"model":"m","created_at":"2026-10-18T10:00:00.000Z","message":{"role":"assistant","content":"Hel"},"done":false}"#
                    + "\r\n\r\n",
                #"{"model":"m","created_at":"2026-10-18T10:00:00.000Z","message":{"role":"assistant","content":"lo"},"done":true}"#
                    + "\r\n\r\n",
            ])
        ])
        let model = OllamaLanguageModel(baseURL: Self.ollama, model: "m", transport: transport)
        let response = try await LanguageModelSession(model: model).streamResponse(to: "Hi").collect()

        #expect(response.content == "Hello")
    }

    @Test(arguments: [false, true])
    func incompleteOllamaTextThrows(streaming: Bool) async throws {
        let partial =
            #"{"model":"m","created_at":"2026-10-18T10:00:00.000Z","message":{"role":"assistant","content":"Hel"},"done":false}"#
        let transport = FakeTransport(replies: [.init(chunks: [partial])])
        let model = OllamaLanguageModel(baseURL: Self.ollama, model: "m", transport: transport)
        let session = LanguageModelSession(model: model)

        await #expect(throws: OllamaError.self) {
            if streaming {
                _ = try await session.streamResponse(to: "Hi").collect()
            } else {
                _ = try await session.respond(to: "Hi")
            }
        }
    }

    @Test(arguments: [false, true])
    func incompleteOllamaToolCallDoesNotRun(streaming: Bool) async throws {
        let call =
            #"{"model":"m","created_at":"2026-10-18T10:00:00.000Z","message":{"role":"assistant","tool_calls":[{"function":{"name":"getWeather","arguments":{"city":"Paris"}}}]},"done":false}"#
        let answer =
            #"{"model":"m","created_at":"2026-10-18T10:00:01.000Z","message":{"role":"assistant","content":"Sunny"},"done":true}"#
        let transport = FakeTransport(replies: [.init(chunks: [call]), .init(chunks: [answer])])
        let model = OllamaLanguageModel(baseURL: Self.ollama, model: "m", transport: transport)
        let tool = spy(on: WeatherTool())
        let session = LanguageModelSession(model: model, tools: [tool])

        await #expect(throws: OllamaError.self) {
            if streaming {
                _ = try await session.streamResponse(to: "Weather?").collect()
            } else {
                _ = try await session.respond(to: "Weather?")
            }
        }
        #expect(await tool.calls.isEmpty)
        #expect(transport.requests.count == 1)
    }

    @Test func eventsSplitAcrossChunksAreRead() async throws {
        func event(_ content: String) -> String {
            #"data: {"id":"c","object":"chat.completion.chunk","created":0,"model":"m","choices":[{"index":0,"delta":{"content":"\#(content)"},"finish_reason":null}]}"#
                + "\n\n"
        }
        let events = event("Hel") + event("lo") + "data: [DONE]\n\n"
        let middle = events.index(events.startIndex, offsetBy: events.count / 2)
        let transport = FakeTransport(replies: [.init(chunks: [String(events[..<middle]), String(events[middle...])])])
        let model = OpenAILanguageModel(apiKey: "k", model: "m", transport: transport)
        let response = try await LanguageModelSession(model: model).streamResponse(to: "Hi").collect()

        #expect(response.content == "Hello")
    }

    @Test func errorResponseKeepsItsHeadersAndBody() async throws {
        let transport = FakeTransport(replies: [
            .init(status: .tooManyRequests, headerFields: [.retryAfter: "20"], chunks: [#"{"error":"slow down"}"#])
        ])
        let model = OllamaLanguageModel(baseURL: Self.ollama, model: "m", transport: transport)
        let error = try await #require(throws: HTTPTransportError.self) {
            try await LanguageModelSession(model: model).respond(to: "Hi")
        }
        #expect(error.kind == .httpError)
        #expect(error.response?.status == .tooManyRequests)
        #expect(error.response?.headerFields[.retryAfter] == "20")
        #expect(error.body == Data(#"{"error":"slow down"}"#.utf8))
    }

    /// A transport whose body ends quietly when it's cancelled, as an `AsyncStream` does: what
    /// arrived isn't read as a whole answer.
    @Test func aBodyCutShortByCancellingIsntDecoded() async throws {
        let transport = StalledTransport(sent: #"{"model":"#)
        let model = OllamaLanguageModel(baseURL: Self.ollama, model: "m", transport: transport)
        let task = Task { try await LanguageModelSession(model: model).respond(to: "Hi") }
        await transport.stalled.wait()
        task.cancel()
        await #expect(throws: CancellationError.self) { try await task.value }
    }

    @Test func aStreamedLineThatDoesntDecodeIsADecodingError() async throws {
        let transport = FakeTransport(replies: [.init(chunks: ["not json\n"])])
        let model = OllamaLanguageModel(baseURL: Self.ollama, model: "m", transport: transport)
        let error = try await #require(throws: HTTPTransportError.self) {
            try await LanguageModelSession(model: model).streamResponse(to: "Hi").collect()
        }
        #expect(error.kind == .decodingError)
        #expect(error.underlyingError is DecodingError)
    }

    #if canImport(AsyncHTTPClient)
        /// A timeout too long to count in nanoseconds means no limit, rather than a trap
        /// or a deadline that has already passed.
        @Test(arguments: [
            Duration.seconds(Int64.max),
            .seconds(9_223_372_036) + .milliseconds(900),
        ])
        func aHugeTimeoutHasNoLimit(timeout: Duration) async throws {
            let server = try LoopbackServer(.partial(contentLength: 2, body: "{}"))
            defer { server.stop() }
            let body = try await HTTPClient.shared.send(
                request: HTTPRequest(url: server.url),
                body: nil,
                timeout: timeout
            ) { _, body in try await body.collect() }
            #expect(body == Data("{}".utf8))
        }
    #endif
}

/// A transport that sends the start of a body and then nothing, until it's cancelled, when its
/// body ends quietly, as an `AsyncStream`'s does.
private struct StalledTransport: HTTPTransport {
    let sent: String
    /// Sent when the reader has what arrived and asks for more.
    let stalled = Signal()

    func send<Return>(
        request: HTTPRequest,
        body: Data?,
        timeout: Duration?,
        responseHandler: (HTTPResponse, HTTPResponseBody) async throws -> Return
    ) async throws -> Return {
        let isSent = Locked(false)
        let chunks = AsyncStream<Data> { [sent, stalled] in
            let isFirst = isSent.withLock { isSent in
                defer { isSent = true }
                return !isSent
            }
            if isFirst { return Data(sent.utf8) }
            stalled.send()
            try? await Task.sleep(for: .seconds(3600))
            return nil
        }
        return try await responseHandler(HTTPResponse(status: .ok), HTTPResponseBody(chunks))
    }
}
