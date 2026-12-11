import Foundation
import Testing

@testable import AnyLanguageModel

#if canImport(Darwin) && !canImport(AsyncHTTPClient)
    @Suite("Ollama request history", .serialized)
    struct OllamaRequestHistoryTests {
        private func response(_ content: String) -> String {
            """
            {"model": "test", "created_at": "2026-10-03T00:00:00.000Z",
             "message": {"role": "assistant", "content": "\(content)"}, "done": true}
            """
        }

        @Test func nonstreamingRequestsSendInstructionsAndHistory() async throws {
            OllamaHistoryURLProtocol.reset(responses: [response("Hi"), response("Hi again")])

            let model = OllamaLanguageModel(model: "test", session: OllamaHistoryURLProtocol.makeSession())
            let session = LanguageModelSession(model: model, instructions: "Be brief.")
            _ = try await session.respond(to: "Hello")
            _ = try await session.respond(to: "Again")

            let body = try #require(OllamaHistoryURLProtocol.recordedBodies.last)
            let json = try #require(try JSONSerialization.jsonObject(with: body) as? [String: Any])
            let messages = try #require(json["messages"] as? [[String: Any]])
            #expect(messages.map { $0["role"] as? String } == ["system", "user", "assistant", "user"])
            #expect(messages.map { $0["content"] as? String } == ["Be brief.", "Hello", "Hi", "Again"])
        }

        @Test func aStructuredRequestSaysItsSchemaAfterThePrompt() async throws {
            OllamaHistoryURLProtocol.reset(responses: [response(#"{\"text\": \"Hi\"}"#)])

            let model = OllamaLanguageModel(model: "test", session: OllamaHistoryURLProtocol.makeSession())
            let session = LanguageModelSession(model: model, instructions: "Be brief.")
            let reply = try await session.respond(to: "Hello", generating: Greeting.self)

            #expect(reply.content.text == "Hi")
            let json = try Self.lastBody()
            let messages = try #require(json["messages"] as? [[String: Any]])
            #expect(messages.map { $0["role"] as? String } == ["system", "user"])
            #expect(messages.first?["content"] as? String == "Be brief.")
            let prompt = try #require(messages.last?["content"] as? String)
            #expect(prompt.hasPrefix("Hello\nRespond with valid JSON matching this object schema"))
            #expect(prompt.contains(#""text""#))
            // The server is still asked for the schema too, for runners that enforce it.
            #expect(json["format"] != nil)
        }

        @Test func aStructuredRequestWithoutInstructionsSaysItsSchemaAfterThePrompt() async throws {
            OllamaHistoryURLProtocol.reset(responses: [response(#"{\"text\": \"Hi\"}"#)])

            let model = OllamaLanguageModel(model: "test", session: OllamaHistoryURLProtocol.makeSession())
            let session = LanguageModelSession(model: model)
            _ = try await session.respond(to: "Hello", generating: Greeting.self)

            let messages = try #require(try Self.lastBody()["messages"] as? [[String: Any]])
            #expect(messages.map { $0["role"] as? String } == ["user"])
            let prompt = try #require(messages.first?["content"] as? String)
            #expect(prompt.hasPrefix("Hello\nRespond with valid JSON matching this object schema"))
        }

        @Test func aStructuredStreamSaysItsSchemaAfterThePrompt() async throws {
            // A stream is one JSON object a line.
            OllamaHistoryURLProtocol.reset(responses: [
                #"{"model": "test", "created_at": "2026-10-03T00:00:00.000Z", "message": {"role": "assistant", "content": "{\"text\": \"Hi\"}"}, "done": true}"#
                    + "\n"
            ])

            let model = OllamaLanguageModel(model: "test", session: OllamaHistoryURLProtocol.makeSession())
            let session = LanguageModelSession(model: model, instructions: "Be brief.")
            let reply = try await session.streamResponse(to: "Hello", generating: Greeting.self).collect()

            #expect(reply.content.text == "Hi")
            let messages = try #require(try Self.lastBody()["messages"] as? [[String: Any]])
            #expect(messages.first?["content"] as? String == "Be brief.")
            let prompt = try #require(messages.last?["content"] as? String)
            #expect(prompt.hasPrefix("Hello\nRespond with valid JSON matching this object schema"))
        }

        @Test func aStructuredRequestLeavesTheSchemaOutWhenAskedTo() async throws {
            OllamaHistoryURLProtocol.reset(responses: [response(#"{\"text\": \"Hi\"}"#)])

            let model = OllamaLanguageModel(model: "test", session: OllamaHistoryURLProtocol.makeSession())
            let session = LanguageModelSession(model: model, instructions: "Be brief.")
            _ = try await session.respond(to: "Hello", generating: Greeting.self, includeSchemaInPrompt: false)

            let json = try Self.lastBody()
            let messages = try #require(json["messages"] as? [[String: Any]])
            #expect(messages.map { $0["content"] as? String } == ["Be brief.", "Hello"])
            #expect(json["format"] != nil)
        }

        @Test func aTextRequestHasNoSchemaInItsPrompt() async throws {
            OllamaHistoryURLProtocol.reset(responses: [response("Hi")])

            let model = OllamaLanguageModel(model: "test", session: OllamaHistoryURLProtocol.makeSession())
            let session = LanguageModelSession(model: model, instructions: "Be brief.")
            _ = try await session.respond(to: "Hello")

            let json = try Self.lastBody()
            let messages = try #require(json["messages"] as? [[String: Any]])
            #expect(messages.map { $0["content"] as? String } == ["Be brief.", "Hello"])
            #expect(json["format"] == nil)
        }

        private static func lastBody() throws -> [String: Any] {
            let body = try #require(OllamaHistoryURLProtocol.recordedBodies.last)
            return try #require(try JSONSerialization.jsonObject(with: body) as? [String: Any])
        }

        /// Hands over one message, once.
        private final class SteeringDelegate: ToolExecutionDelegate, @unchecked Sendable {
            private let lock = NSLock()
            private var pending = [AnyLanguageModel.Prompt("Skip the umbrella advice.")]

            func pendingMessages(in session: LanguageModelSession) async -> [AnyLanguageModel.Prompt] {
                lock.withLock {
                    defer { pending = [] }
                    return pending
                }
            }
        }

        @Test(arguments: [false, true])
        func pendingMessagesJoinTheResponseAfterTheToolRound(streaming: Bool) async throws {
            let call = #""tool_calls": [{"function": {"name": "getWeather", "arguments": {"city": "Paris"}}}]"#
            if streaming {
                // A stream is one JSON object a line.
                let toolCall = """
                    {"model": "test", "created_at": "2026-10-03T00:00:00.000Z", "message": {"role": "assistant", "content": "", \(call)}, "done": false}
                    {"model": "test", "created_at": "2026-10-03T00:00:00.000Z", "message": {"role": "assistant", "content": ""}, "done": true}

                    """
                let text = """
                    {"model": "test", "created_at": "2026-10-03T00:00:00.000Z", "message": {"role": "assistant", "content": "Sunny."}, "done": true}

                    """
                OllamaHistoryURLProtocol.reset(responses: [toolCall, text, text])
            } else {
                let toolCall = """
                    {"model": "test", "created_at": "2026-10-03T00:00:00.000Z", "message": {"role": "assistant", "content": "", \(call)}, "done": true}
                    """
                OllamaHistoryURLProtocol.reset(responses: [toolCall, response("Sunny."), response("Sunny.")])
            }

            let model = OllamaLanguageModel(model: "test", session: OllamaHistoryURLProtocol.makeSession())
            let session = LanguageModelSession(model: model, tools: [WeatherTool()])
            session.toolExecutionDelegate = SteeringDelegate()
            if streaming {
                for try await _ in session.streamResponse(to: "Weather in Paris?") {}
            } else {
                _ = try await session.respond(to: "Weather in Paris?")
            }
            _ = try await session.respond(to: "And tomorrow?")

            let bodies = OllamaHistoryURLProtocol.recordedBodies
            try #require(bodies.count == 3)
            func messages(_ body: Data) throws -> [[String: Any]] {
                let json = try #require(try JSONSerialization.jsonObject(with: body) as? [String: Any])
                return try #require(json["messages"] as? [[String: Any]])
            }
            let inFlight = try messages(bodies[1])
            #expect(inFlight.suffix(3).map { $0["role"] as? String } == ["assistant", "tool", "user"])
            #expect(inFlight.last?["content"] as? String == "Skip the umbrella advice.")
            // The next turn replays it from the transcript as it was sent.
            let replayed = try messages(bodies[2])
            #expect(replayed.map { $0["role"] as? String }.contains("user"))
            let replayedNote = try #require(replayed.first { $0["content"] as? String == "Skip the umbrella advice." })
            let sentNote = try #require(inFlight.last)
            #expect(NSDictionary(dictionary: sentNote).isEqual(to: replayedNote))
        }

        @Test func anErrorReplyIsThrownWithOllamasMessage() async throws {
            OllamaHistoryURLProtocol.reset(responses: [#"{"error": "model requires more system memory"}"#])

            let model = OllamaLanguageModel(model: "test", session: OllamaHistoryURLProtocol.makeSession())
            let session = LanguageModelSession(model: model)
            await #expect {
                _ = try await session.respond(to: "Hello")
            } throws: { error in
                String(describing: error).contains("model requires more system memory")
            }
        }

        private static let weatherCall =
            #""tool_calls": [{"id": "call_1", "function": {"name": "getWeather", "arguments": {"city": "Paris"}}}]"#

        @Test(arguments: [false, true])
        func toolRoundTextReplaysOnTheToolCallMessageWithoutDuplication(streaming: Bool) async throws {
            let call = Self.weatherCall
            if streaming {
                let toolCall = """
                    {"model": "test", "created_at": "2026-10-03T00:00:00.000Z", "message": {"role": "assistant", "content": "Checking. "}, "done": false}
                    {"model": "test", "created_at": "2026-10-03T00:00:00.000Z", "message": {"role": "assistant", "content": "", \(call)}, "done": false}
                    {"model": "test", "created_at": "2026-10-03T00:00:00.000Z", "message": {"role": "assistant", "content": ""}, "done": true}

                    """
                let sunny = """
                    {"model": "test", "created_at": "2026-10-03T00:00:00.000Z", "message": {"role": "assistant", "content": "Sunny."}, "done": true}

                    """
                let bye = """
                    {"model": "test", "created_at": "2026-10-03T00:00:00.000Z", "message": {"role": "assistant", "content": "Bye."}, "done": true}

                    """
                OllamaHistoryURLProtocol.reset(responses: [toolCall, sunny, bye])
            } else {
                let toolCall = """
                    {"model": "test", "created_at": "2026-10-03T00:00:00.000Z", "message": {"role": "assistant", "content": "Checking. ", \(call)}, "done": true}
                    """
                OllamaHistoryURLProtocol.reset(responses: [toolCall, response("Sunny."), response("Bye.")])
            }

            let model = OllamaLanguageModel(model: "test", session: OllamaHistoryURLProtocol.makeSession())
            let session = LanguageModelSession(model: model, tools: [WeatherTool()])
            let first =
                if streaming {
                    try await session.streamResponse(to: "Weather?").collect().content
                } else {
                    try await session.respond(to: "Weather?").content
                }
            _ = try await session.respond(to: "Thanks")

            #expect(first == "Checking. Sunny.")
            let bodies = OllamaHistoryURLProtocol.recordedBodies
            try #require(bodies.count == 3)
            func messages(_ body: Data) throws -> [[String: Any]] {
                let json = try #require(try JSONSerialization.jsonObject(with: body) as? [String: Any])
                return try #require(json["messages"] as? [[String: Any]])
            }
            let inFlight = try messages(bodies[1])
            let replayed = try messages(bodies[2])
            #expect(inFlight.map { $0["role"] as? String } == ["user", "assistant", "tool"])
            #expect(inFlight[1]["content"] as? String == "Checking. ")
            #expect(replayed.map { $0["role"] as? String } == ["user", "assistant", "tool", "assistant", "user"])
            #expect(replayed[1]["content"] as? String == "Checking. ")
            #expect(replayed[3]["content"] as? String == "Sunny.")
        }

        @Test func editedResponseReplaysCallerTextAndClearsToolRoundText() async throws {
            let call = Self.weatherCall
            let toolCall = """
                {"model": "test", "created_at": "2026-10-03T00:00:00.000Z", "message": {"role": "assistant", "content": "Checking. ", \(call)}, "done": true}
                """
            OllamaHistoryURLProtocol.reset(responses: [toolCall, response("Sunny."), response("Bye.")])

            let model = OllamaLanguageModel(model: "test", session: OllamaHistoryURLProtocol.makeSession())
            let firstSession = LanguageModelSession(model: model, tools: [WeatherTool()])
            _ = try await firstSession.respond(to: "Weather?")

            let editedEntries = firstSession.transcript.map { entry -> Transcript.Entry in
                guard case .response(var response) = entry else { return entry }
                response.segments = [.text(.init(content: "Summary: sunny."))]
                return .response(response)
            }
            let secondSession = LanguageModelSession(
                model: model,
                tools: [WeatherTool()],
                transcript: Transcript(entries: editedEntries)
            )
            _ = try await secondSession.respond(to: "Thanks")

            let bodies = OllamaHistoryURLProtocol.recordedBodies
            try #require(bodies.count == 3)
            let json = try #require(try JSONSerialization.jsonObject(with: bodies[2]) as? [String: Any])
            let messages = try #require(json["messages"] as? [[String: Any]])
            #expect(messages.map { $0["role"] as? String } == ["user", "assistant", "tool", "assistant", "user"])
            #expect(messages[1]["content"] as? String == "")
            #expect(messages[3]["content"] as? String == "Summary: sunny.")
        }

        @Test(arguments: [false, true])
        func stoppedToolRoundReplaysRoundTextWithoutEmptyAssistantMessage(streaming: Bool) async throws {
            let call = Self.weatherCall
            if streaming {
                let toolCall = """
                    {"model": "test", "created_at": "2026-10-03T00:00:00.000Z", "message": {"role": "assistant", "content": "Checking. "}, "done": false}
                    {"model": "test", "created_at": "2026-10-03T00:00:00.000Z", "message": {"role": "assistant", "content": "", \(call)}, "done": true}

                    """
                let bye = """
                    {"model": "test", "created_at": "2026-10-03T00:00:00.000Z", "message": {"role": "assistant", "content": "Bye."}, "done": true}

                    """
                OllamaHistoryURLProtocol.reset(responses: [toolCall, bye])
            } else {
                let toolCall = """
                    {"model": "test", "created_at": "2026-10-03T00:00:00.000Z", "message": {"role": "assistant", "content": "Checking. ", \(call)}, "done": true}
                    """
                OllamaHistoryURLProtocol.reset(responses: [toolCall, response("Bye.")])
            }

            let model = OllamaLanguageModel(model: "test", session: OllamaHistoryURLProtocol.makeSession())
            let session = LanguageModelSession(model: model, tools: [WeatherTool()])
            session.toolExecutionDelegate = StopToolExecutionDelegate()
            if streaming {
                for try await _ in session.streamResponse(to: "Weather?") {}
            } else {
                _ = try await session.respond(to: "Weather?")
            }
            _ = try await session.respond(to: "Thanks")

            let bodies = OllamaHistoryURLProtocol.recordedBodies
            try #require(bodies.count == 2)
            let json = try #require(try JSONSerialization.jsonObject(with: bodies[1]) as? [String: Any])
            let messages = try #require(json["messages"] as? [[String: Any]])
            #expect(messages.map { $0["role"] as? String } == ["user", "assistant", "tool", "user"])
            #expect(messages[1]["content"] as? String == "Checking. ")
        }
    }

    @Generable
    private struct Greeting {
        let text: String
    }

    /// A `URLProtocol` with its own queue of JSON responses,
    /// so this suite doesn't share state with suites that run in parallel.
    private final class OllamaHistoryURLProtocol: URLProtocol {
        private struct State: Sendable {
            var pending: [String] = []
            var recordedBodies: [Data] = []
        }

        private static let state = Locked(State())

        static func reset(responses: [String]) {
            state.withLock { $0 = State(pending: responses) }
        }

        static var recordedBodies: [Data] {
            state.withLock { $0.recordedBodies }
        }

        static func makeSession() -> URLSession {
            let configuration = URLSessionConfiguration.ephemeral
            configuration.protocolClasses = [OllamaHistoryURLProtocol.self]
            return URLSession(configuration: configuration)
        }

        override class func canInit(with request: URLRequest) -> Bool { true }

        override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

        override func startLoading() {
            // URLSession moves `httpBody` to `httpBodyStream` before the protocol sees the request.
            let body = request.httpBody ?? request.httpBodyStream.map(Self.readAll) ?? Data()
            let next = Self.state.withLock { state -> String? in
                state.recordedBodies.append(body)
                return state.pending.isEmpty ? nil : state.pending.removeFirst()
            }
            guard let next, let url = request.url else {
                client?.urlProtocol(self, didFailWithError: URLError(.resourceUnavailable))
                return
            }
            let response = HTTPURLResponse(
                url: url,
                statusCode: 200,
                httpVersion: "HTTP/1.1",
                headerFields: ["Content-Type": "application/json"]
            )!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: Data(next.utf8))
            client?.urlProtocolDidFinishLoading(self)
        }

        override func stopLoading() {}

        private static func readAll(_ stream: InputStream) -> Data {
            stream.open()
            defer { stream.close() }
            var data = Data()
            var buffer = [UInt8](repeating: 0, count: 4096)
            while true {
                let read = stream.read(&buffer, maxLength: buffer.count)
                if read <= 0 { break }
                data.append(buffer, count: read)
            }
            return data
        }
    }
#endif
