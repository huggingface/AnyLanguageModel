import Foundation
import Testing

@testable import AnyLanguageModel

private let anthropicAPIKey: String? = ProcessInfo.processInfo.environment["ANTHROPIC_API_KEY"]

@Generable
private struct AnthropicStructuredForecast {
    var summary: String
    var temperatureCelsius: Int
}

@Suite("AnthropicLanguageModel", .serialized, .enabled(if: anthropicAPIKey?.isEmpty == false))
struct AnthropicLanguageModelTests {
    let model = AnthropicLanguageModel(
        apiKey: anthropicAPIKey!,
        model: "claude-sonnet-4-5"
    )

    @Test func customHost() throws {
        let customURL = URL(string: "https://example.com")!
        let model = AnthropicLanguageModel(baseURL: customURL, apiKey: "test", model: "test-model")
        #expect(model.baseURL.absoluteString.hasSuffix("/"))
    }

    @Test func basicResponse() async throws {
        let session = LanguageModelSession(model: model)
        let response = try await session.respond(to: "Say hello")
        attachResponse(response)
        #expect(!response.content.isEmpty)
    }

    @Test func withInstructions() async throws {
        let session = LanguageModelSession(
            model: model,
            instructions: "You are a helpful assistant. Be concise."
        )

        let response = try await session.respond(to: "What is 2+2?")
        attachResponse(response)
        #expect(!response.content.isEmpty)
    }

    @Test func streaming() async throws {
        let session = LanguageModelSession(model: model)

        let stream = session.streamResponse(to: "Count to 5")
        var chunks: [String] = []

        for try await response in stream {
            chunks.append(response.content)
        }

        #expect(!chunks.isEmpty)
    }

    @Test func streamingString() async throws {
        let session = LanguageModelSession(model: model)

        let stream = session.streamResponse(to: "Say 'Hello' slowly")

        var snapshots: [LanguageModelSession.ResponseStream<String>.Snapshot] = []
        for try await snapshot in stream {
            snapshots.append(snapshot)
        }

        #expect(!snapshots.isEmpty)
        #expect(!snapshots.last!.rawContent.jsonString.isEmpty)
    }

    @Test func streamingStructured() async throws {
        let session = LanguageModelSession(model: model)

        let stream = session.streamResponse(
            to: "Provide a short weather forecast summary and a celsius temperature.",
            generating: AnthropicStructuredForecast.self
        )

        var snapshots: [LanguageModelSession.ResponseStream<AnthropicStructuredForecast>.Snapshot] = []
        for try await snapshot in stream {
            snapshots.append(snapshot)
        }

        #expect(!snapshots.isEmpty)
        #expect(!snapshots.last!.rawContent.jsonString.isEmpty)
        #expect(!(snapshots.last!.content.summary ?? "").isEmpty)
    }

    @Test func withGenerationOptions() async throws {
        let session = LanguageModelSession(model: model)

        let options = GenerationOptions(
            temperature: 0.7,
            maximumResponseTokens: 50
        )

        let response = try await session.respond(
            to: "Tell me a fact",
            options: options
        )
        attachResponse(response)
        #expect(!response.content.isEmpty)
    }

    @Test func structuredResponse() async throws {
        let session = LanguageModelSession(model: model)

        let response = try await session.respond(
            to: "Summarize the weather with a short summary and a celsius temperature.",
            generating: AnthropicStructuredForecast.self
        )
        attachResponse(response)

        #expect(!response.content.summary.isEmpty)
        #expect(response.rawContent.jsonString.contains("summary"))
    }

    @Test func conversationContext() async throws {
        let session = LanguageModelSession(model: model)

        let firstResponse = try await session.respond(to: "My favorite color is blue")
        attachResponse(firstResponse, "firstResponse")
        #expect(!firstResponse.content.isEmpty)

        let secondResponse = try await session.respond(to: "What did I just tell you?")
        attachResponse(secondResponse, "secondResponse")
        #expect(secondResponse.content.contains("color"))
    }

    @Test func withTools() async throws {
        let weatherTool = WeatherTool()
        let session = LanguageModelSession(model: model, tools: [weatherTool])

        let response = try await session.respond(to: "How's the weather in San Francisco?")
        attachResponse(response)

        var foundToolOutput = false
        for case let .toolOutput(toolOutput) in response.transcriptEntries {
            #expect(!toolOutput.id.isEmpty)
            #expect(toolOutput.toolName == "getWeather")
            foundToolOutput = true
        }
        #expect(foundToolOutput)
    }

    @Test func multimodalWithImageURL() async throws {
        let session = LanguageModelSession(model: model)
        let response = try await session.respond(
            to: "Describe this image",
            image: .init(url: testImageURL)
        )
        attachResponse(response)
        #expect(!response.content.isEmpty)
    }

    @Test func multimodalWithImageData() async throws {
        let session = LanguageModelSession(model: model)
        let response = try await session.respond(
            to: "Describe this image",
            image: .init(data: testImageData, mimeType: "image/png")
        )
        attachResponse(response)
        #expect(!response.content.isEmpty)
    }
}

@Suite("Anthropic streamed content_block_start")
struct AnthropicStreamedContentBlockStartTests {
    private static func encode(_ object: [String: Any]) throws -> String {
        String(decoding: try JSONSerialization.data(withJSONObject: object), as: UTF8.self)
    }

    private static func eventStream(_ events: [[String: Any]]) throws -> FakeTransport.Reply {
        .init(chunks: try events.map { "data: \(try encode($0))\n\n" })
    }

    private static func startMessage(usage: [String: Any]? = nil) -> [String: Any] {
        var message: [String: Any] = [
            "id": "msg_1", "type": "message", "role": "assistant", "model": "test", "content": [],
        ]
        if let usage { message["usage"] = usage }
        return ["type": "message_start", "message": message]
    }

    private static func messages(in body: Data) throws -> [JSONValue] {
        let json = try JSONDecoder().decode(JSONValue.self, from: body)
        return try #require(json.objectValue?["messages"]?.arrayValue)
    }

    @Test func initialTextInContentBlockStartIsYieldedAndCombinedWithDeltas() async throws {
        let transport = FakeTransport(replies: [
            try Self.eventStream([
                Self.startMessage(),
                ["type": "content_block_start", "index": 0, "content_block": ["type": "text", "text": "Hello"]],
                ["type": "content_block_delta", "index": 0, "delta": ["type": "text_delta", "text": " world"]],
                ["type": "content_block_stop", "index": 0],
                ["type": "message_stop"],
            ])
        ])
        let model = AnthropicLanguageModel(apiKey: "test", model: "test", transport: transport)
        let session = LanguageModelSession(model: model)

        var snapshots: [String] = []
        for try await snapshot in session.streamResponse(to: "Greet") {
            snapshots.append(snapshot.content)
        }

        #expect(snapshots == ["Hello", "Hello world"])
    }

    @Test func initialTextInContentBlockStartWithoutDeltasIsYieldedWithUsage() async throws {
        let transport = FakeTransport(replies: [
            try Self.eventStream([
                Self.startMessage(usage: ["input_tokens": 11, "output_tokens": 0]),
                ["type": "content_block_start", "index": 0, "content_block": ["type": "text", "text": "Hello"]],
                ["type": "content_block_stop", "index": 0],
                [
                    "type": "message_delta",
                    "delta": ["stop_reason": "end_turn"],
                    "usage": ["output_tokens": 5],
                ],
                ["type": "message_stop"],
            ])
        ])
        let model = AnthropicLanguageModel(apiKey: "test", model: "test", transport: transport)
        let session = LanguageModelSession(model: model)

        let response = try await session.streamResponse(to: "Greet").collect()

        #expect(response.content == "Hello")
        #expect(response.requests.total.input.totalTokenCount == 11)
        #expect(response.requests.total.output.totalTokenCount == 5)
    }

    @Test func emptyTextInContentBlockStartDoesNotYieldEmptySnapshot() async throws {
        let transport = FakeTransport(replies: [
            try Self.eventStream([
                Self.startMessage(),
                ["type": "content_block_start", "index": 0, "content_block": ["type": "text", "text": ""]],
                ["type": "content_block_delta", "index": 0, "delta": ["type": "text_delta", "text": "Hello"]],
                ["type": "content_block_stop", "index": 0],
                ["type": "message_stop"],
            ])
        ])
        let model = AnthropicLanguageModel(apiKey: "test", model: "test", transport: transport)
        let session = LanguageModelSession(model: model)

        var snapshots: [String] = []
        for try await snapshot in session.streamResponse(to: "Greet") {
            snapshots.append(snapshot.content)
        }

        #expect(snapshots == ["Hello"])
    }

    @Test(arguments: [false, true])
    func initialTextInContentBlockStartWorksForStructuredStreaming(withDelta: Bool) async throws {
        var events: [[String: Any]] = [Self.startMessage()]
        if withDelta {
            events.append([
                "type": "content_block_start", "index": 0,
                "content_block": ["type": "text", "text": #"{"summary":"Sun"#],
            ])
            events.append([
                "type": "content_block_delta", "index": 0,
                "delta": ["type": "text_delta", "text": #"ny","temperatureCelsius":22}"#],
            ])
        } else {
            events.append([
                "type": "content_block_start", "index": 0,
                "content_block": ["type": "text", "text": #"{"summary":"Sunny","temperatureCelsius":22}"#],
            ])
        }
        events.append(["type": "content_block_stop", "index": 0])
        events.append(["type": "message_stop"])

        let transport = FakeTransport(replies: [try Self.eventStream(events)])
        let model = AnthropicLanguageModel(apiKey: "test", model: "test", transport: transport)
        let session = LanguageModelSession(model: model)

        let response = try await session.streamResponse(
            to: "Forecast",
            generating: AnthropicStructuredForecast.self
        ).collect()

        #expect(response.content.summary == "Sunny")
        #expect(response.content.temperatureCelsius == 22)
    }

    @Test func initialTextBeforeStreamedToolCallMatchesInFlightAndReplayedTranscript() async throws {
        let transport = FakeTransport(replies: [
            try Self.eventStream([
                Self.startMessage(),
                ["type": "content_block_start", "index": 0, "content_block": ["type": "text", "text": "Let me "]],
                ["type": "content_block_delta", "index": 0, "delta": ["type": "text_delta", "text": "check."]],
                ["type": "content_block_stop", "index": 0],
                [
                    "type": "content_block_start", "index": 1,
                    "content_block": ["type": "tool_use", "id": "call_1", "name": "getWeather", "input": [:]],
                ],
                [
                    "type": "content_block_delta", "index": 1,
                    "delta": ["type": "input_json_delta", "partial_json": #"{"city":"Paris"}"#],
                ],
                ["type": "content_block_stop", "index": 1],
                ["type": "message_stop"],
            ]),
            try Self.eventStream([
                Self.startMessage(),
                ["type": "content_block_start", "index": 0, "content_block": ["type": "text", "text": "Sunny."]],
                ["type": "content_block_stop", "index": 0],
                ["type": "message_stop"],
            ]),
            try Self.eventStream([
                Self.startMessage(),
                ["type": "content_block_start", "index": 0, "content_block": ["type": "text", "text": "Done."]],
                ["type": "content_block_stop", "index": 0],
                ["type": "message_stop"],
            ]),
        ])
        let model = AnthropicLanguageModel(apiKey: "test", model: "test", transport: transport)
        let session = LanguageModelSession(model: model, tools: [WeatherTool()])

        let first = try await session.streamResponse(to: "Weather in Paris?").collect().content
        _ = try await session.streamResponse(to: "Thanks").collect()

        #expect(first == "Let me check.Sunny.")
        try #require(transport.bodies.count == 3)
        let inFlight = try Self.messages(in: transport.bodies[1])
        let replayed = try Self.messages(in: transport.bodies[2])
        let inFlightAssistant = try #require(inFlight.first { $0.objectValue?["role"] == .string("assistant") })
        let replayedAssistant = try #require(replayed.first { $0.objectValue?["role"] == .string("assistant") })
        let inFlightBlocks = try #require(inFlightAssistant.objectValue?["content"]?.arrayValue)
        let replayedBlocks = try #require(replayedAssistant.objectValue?["content"]?.arrayValue)
        #expect(inFlightBlocks.first?.objectValue?["text"] == .string("Let me check."))
        #expect(replayedBlocks.first?.objectValue?["text"] == .string("Let me check."))
        #expect(inFlightAssistant == replayedAssistant)
    }
}

#if canImport(Darwin) && !canImport(AsyncHTTPClient)

    @Generable
    private struct AnthropicRequestAnswer {
        var answer: String
    }

    @Suite("Anthropic request encoding", .serialized)
    struct AnthropicRequestTests {
        private func makeSession(transcript: Transcript = Transcript()) -> LanguageModelSession {
            let configuration = URLSessionConfiguration.ephemeral
            configuration.protocolClasses = [AnthropicRequestURLProtocol.self]
            let model = AnthropicLanguageModel(
                apiKey: "test-key",
                model: "test-model",
                session: URLSession(configuration: configuration)
            )
            return LanguageModelSession(model: model, transcript: transcript)
        }

        private func requestBody() throws -> [String: JSONValue] {
            let body = try #require(AnthropicRequestURLProtocol.body.withLock { $0 })
            return try JSONDecoder().decode([String: JSONValue].self, from: body)
        }

        @Test(arguments: [false, true], [false, true])
        func invalidThinkingFailsBeforeSending(adaptive: Bool, streaming: Bool) async throws {
            AnthropicRequestURLProtocol.body.withLock { $0 = nil }
            var thinking = AnthropicLanguageModel.CustomGenerationOptions.Thinking.enabled(budgetTokens: 2048)
            if adaptive {
                thinking.type = .adaptive
            } else {
                thinking.budgetTokens = nil
            }
            var options = GenerationOptions(maximumResponseTokens: 4096)
            options[custom: AnthropicLanguageModel.self] = .init(thinking: thinking)
            let session = makeSession()

            do {
                if streaming {
                    for try await _ in session.streamResponse(to: "Answer", options: options) {}
                } else {
                    _ = try await session.respond(to: "Answer", options: options)
                }
                Issue.record("Expected invalid thinking configuration to fail before sending")
            } catch EncodingError.invalidValue(_, let context) {
                #expect(context.debugDescription.contains("token budget"))
            }
            #expect(AnthropicRequestURLProtocol.body.withLock { $0 } == nil)
        }

        @Test(arguments: [
            AnthropicLanguageModel.CustomGenerationOptions.Effort.low, .medium, .high, .extraHigh, .max,
        ])
        func effortPreservesStructuredOutput(effort: AnthropicLanguageModel.CustomGenerationOptions.Effort) async throws
        {
            var options = GenerationOptions(maximumResponseTokens: 4096)
            options[custom: AnthropicLanguageModel.self] = .init(
                thinking: .adaptive(display: .omitted),
                serviceTier: .standard,
                effort: effort
            )
            let response = try await makeSession().respond(
                to: "Answer",
                generating: AnthropicRequestAnswer.self,
                options: options
            )
            #expect(response.content.answer == "Hello")
            let body = try requestBody()
            #expect(body["thinking"] == .object(["type": .string("adaptive"), "display": .string("omitted")]))
            #expect(body["service_tier"] == .string("standard"))
            #expect(body["max_tokens"] == .int(4096))
            #expect(body["effort"] == nil)
            let outputConfig = try #require(body["output_config"]?.objectValue)
            #expect(outputConfig["effort"] == .string(effort == .extraHigh ? "xhigh" : effort.rawValue))
            let format = try #require(outputConfig["format"]?.objectValue)
            #expect(format["type"] == .string("json_schema"))
            #expect(format["schema"]?.objectValue?["properties"]?.objectValue?["answer"] != nil)
        }

        @Test func enabledThinkingAndEffortWithoutSchema() async throws {
            var options = GenerationOptions(maximumResponseTokens: 4096)
            options[custom: AnthropicLanguageModel.self] = .init(
                thinking: .enabled(budgetTokens: 2048, display: .summarized),
                effort: .medium
            )
            let response = try await makeSession().respond(to: "Answer", options: options)
            #expect(response.content == "Hello")
            let body = try requestBody()
            #expect(
                body["thinking"]
                    == .object([
                        "type": .string("enabled"), "budget_tokens": .int(2048), "display": .string("summarized"),
                    ])
            )
            #expect(body["output_config"] == .object(["effort": .string("medium")]))
            #expect(body["stream"] == nil)
        }

        @Test func defaultsOmitThinkingAndEffort() async throws {
            _ = try await makeSession().respond(to: "Answer")
            let body = try requestBody()
            #expect(body["thinking"] == nil)
            #expect(body["output_config"] == nil)
        }

        @Test(arguments: ["", " \n"])
        func blankResponseIsOmittedFromHistory(responseText: String) async throws {
            let arguments = try GeneratedContent(json: #"{"city":"Cupertino"}"#)
            let transcript = Transcript(entries: [
                .prompt(Transcript.Prompt(segments: [.text(.init(content: "Weather?"))])),
                .toolCalls(
                    Transcript.ToolCalls([
                        Transcript.ToolCall(id: "call-1", toolName: "getWeather", arguments: arguments)
                    ])
                ),
                .toolOutput(
                    Transcript.ToolOutput(
                        id: "call-1",
                        toolName: "getWeather",
                        segments: [.text(.init(content: "Sunny"))]
                    )
                ),
                .response(Transcript.Response(assetIDs: [], segments: [.text(.init(content: responseText))])),
            ])
            _ = try await makeSession(transcript: transcript).respond(to: "Thanks")

            let messages = try #require(requestBody()["messages"]?.arrayValue)
            let roles = messages.map { $0.objectValue?["role"]?.stringValue }
            #expect(roles == ["user", "assistant", "user", "user"])
            let texts = messages.flatMap { $0.objectValue?["content"]?.arrayValue ?? [] }
                .compactMap { $0.objectValue?["text"]?.stringValue }
            #expect(texts == ["Weather?", "Thanks"])
        }

        @Test func extraBodyOverridesCustomOptions() async throws {
            var options = GenerationOptions()
            options[custom: AnthropicLanguageModel.self] = .init(
                thinking: .adaptive(),
                extraBody: ["output_config": .object(["effort": .string("low")])],
                effort: .high
            )
            _ = try await makeSession().respond(to: "Answer", options: options)
            let body = try requestBody()
            #expect(body["thinking"] == .object(["type": .string("adaptive")]))
            #expect(body["output_config"] == .object(["effort": .string("low")]))
        }

        @Test(arguments: [
            AnthropicLanguageModel.CustomGenerationOptions.Thinking.ThinkingDisplay.omitted, .summarized,
        ])
        func streamingIgnoresThinkingAndSignatureDeltas(
            display: AnthropicLanguageModel.CustomGenerationOptions.Thinking.ThinkingDisplay
        ) async throws {
            var options = GenerationOptions()
            options[custom: AnthropicLanguageModel.self] = .init(thinking: .adaptive(display: display), effort: .low)
            var text = ""
            for try await snapshot in makeSession().streamResponse(to: "Answer", options: options) {
                text = snapshot.content
            }
            #expect(text == "Hello")
            let body = try requestBody()
            #expect(body["stream"] == .bool(true))
            #expect(body["thinking"] == .object(["type": .string("adaptive"), "display": .string(display.rawValue)]))
            #expect(body["output_config"] == .object(["effort": .string("low")]))
        }
    }

    /// Separate state from other providers' fixtures so suites can run concurrently.
    private final class AnthropicRequestURLProtocol: URLProtocol {
        static let body = Locked<Data?>(nil)

        override class func canInit(with request: URLRequest) -> Bool { true }
        override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
        override func stopLoading() {}

        override func startLoading() {
            do {
                var data = request.httpBody ?? Data()
                if let stream = request.httpBodyStream {
                    stream.open()
                    defer { stream.close() }
                    var buffer = [UInt8](repeating: 0, count: 4096)
                    while true {
                        let count = stream.read(&buffer, maxLength: buffer.count)
                        if count < 0 { throw stream.streamError ?? URLError(.cannotDecodeContentData) }
                        if count == 0 { break }
                        data.append(buffer, count: count)
                    }
                }
                Self.body.withLock { $0 = data }
                let json = try JSONDecoder().decode([String: JSONValue].self, from: data)
                let streaming = json["stream"] == .bool(true)
                let responseText: String
                if streaming {
                    let thinkingDelta =
                        json["thinking"]?.objectValue?["display"] == .string("summarized")
                        ? """
                        event: content_block_delta
                        data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Considering"}}


                        """ : ""
                    responseText =
                        thinkingDelta + """
                            event: content_block_delta
                            data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"test-signature"}}

                            event: content_block_delta
                            data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Hello"}}

                            event: message_stop
                            data: {"type":"message_stop"}


                            """
                } else {
                    let structured = json["output_config"]?.objectValue?["format"] != nil
                    let text = structured ? #"{\"answer\":\"Hello\"}"# : "Hello"
                    responseText = """
                        {"id":"test","type":"message","role":"assistant","model":"test-model","stop_reason":"end_turn",
                         "content":[{"type":"thinking","thinking":"","signature":"test-signature"},{"type":"text","text":"\(text)"}]}
                        """
                }
                let response = HTTPURLResponse(
                    url: request.url!,
                    statusCode: 200,
                    httpVersion: "HTTP/1.1",
                    headerFields: ["Content-Type": streaming ? "text/event-stream" : "application/json"]
                )!
                client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
                client?.urlProtocol(self, didLoad: Data(responseText.utf8))
                client?.urlProtocolDidFinishLoading(self)
            } catch {
                client?.urlProtocol(self, didFailWithError: error)
            }
        }
    }

#endif
