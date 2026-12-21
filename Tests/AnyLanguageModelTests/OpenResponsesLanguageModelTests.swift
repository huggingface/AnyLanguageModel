import Foundation
import Testing

@testable import AnyLanguageModel

private let openResponsesAPIKey: String? = ProcessInfo.processInfo.environment["OPEN_RESPONSES_API_KEY"]
private let openResponsesBaseURL: URL? = ProcessInfo.processInfo.environment["OPEN_RESPONSES_BASE_URL"].flatMap {
    URL(string: $0)
}

@Suite("OpenResponsesLanguageModel")
struct OpenResponsesLanguageModelTests {
    @Test func customHost() throws {
        let customURL = URL(string: "https://example.com")!
        let model = OpenResponsesLanguageModel(baseURL: customURL, apiKey: "test", model: "test-model")
        #expect(model.baseURL.absoluteString.hasSuffix("/"))
    }

    @Test func modelParameter() throws {
        let baseURL = URL(string: "https://api.example.com/v1/")!
        let model = OpenResponsesLanguageModel(baseURL: baseURL, apiKey: "test-key", model: "my-model")
        #expect(model.model == "my-model")
    }

    @Suite("Tool call extraction")
    struct ToolCallExtractionTests {
        struct RecordingTool: Tool {
            let name: String
            let description = "Records calls"
            let cities: Locked<[String]>

            @Generable
            struct Arguments {
                var city: String
            }

            func call(arguments: Arguments) async throws -> String {
                cities.withLock { $0.append(arguments.city) }
                return "recorded:\(arguments.city)"
            }
        }

        struct EventTool: Tool {
            let name = "recordEvent"
            let description = "Records an event payload"
            let calls: Locked<[String]>

            @Generable
            struct Arguments {
                var label: String
            }

            func call(arguments: Arguments) async throws -> String {
                calls.withLock { $0.append(arguments.label) }
                return "saved:\(arguments.label)"
            }
        }

        private static func makeReply(output: [[String: Any]], streaming: Bool) throws -> FakeTransport.Reply {
            let response: [String: Any] = ["id": "resp_1", "output": output]
            if !streaming {
                let data = try JSONSerialization.data(withJSONObject: response)
                return .init(chunks: [String(decoding: data, as: UTF8.self)])
            }
            var chunks: [String] = []
            for item in output {
                guard item["type"] as? String == "message",
                    let content = item["content"] as? [[String: Any]]
                else { continue }
                for block in content {
                    guard block["type"] as? String == "output_text",
                        let text = block["text"] as? String,
                        !text.isEmpty
                    else { continue }
                    let delta = try JSONSerialization.data(withJSONObject: [
                        "type": "response.output_text.delta",
                        "delta": text,
                    ])
                    chunks.append("data: \(String(decoding: delta, as: UTF8.self))\n\n")
                }
            }
            let completed = try JSONSerialization.data(withJSONObject: [
                "type": "response.completed",
                "response": response,
            ])
            chunks.append("data: \(String(decoding: completed, as: UTF8.self))\n\n")
            return .init(chunks: chunks)
        }

        private static func finalMessage(_ text: String) -> [String: Any] {
            [
                "type": "message",
                "id": "msg_done",
                "role": "assistant",
                "status": "completed",
                "content": [["type": "output_text", "text": text, "annotations": []]],
            ]
        }

        private static func run(
            _ session: LanguageModelSession,
            prompt: String,
            streaming: Bool
        ) async throws -> String {
            if streaming {
                return try await session.streamResponse(to: prompt).collect().content
            }
            return try await session.respond(to: prompt).content
        }

        @Test(arguments: [false, true])
        func ignoresNestedToolLikeObjectsInsideArguments(streaming: Bool) async throws {
            let events = Locked<[String]>([])
            let weatherCities = Locked<[String]>([])
            let transport = FakeTransport(replies: [
                try Self.makeReply(
                    output: [
                        [
                            "type": "function_call",
                            "call_id": "call_event",
                            "name": "recordEvent",
                            "arguments": [
                                "label": "audit",
                                "payload": [
                                    "type": "tool_use",
                                    "id": "phantom_1",
                                    "name": "getWeather",
                                    "arguments": ["city": "Paris"],
                                ],
                            ],
                        ]
                    ],
                    streaming: streaming
                ),
                try Self.makeReply(output: [Self.finalMessage("Saved.")], streaming: streaming),
            ])
            let model = OpenResponsesLanguageModel(
                baseURL: URL(string: "https://example.com/v1/")!,
                apiKey: "test",
                model: "test",
                transport: transport
            )
            let session = LanguageModelSession(
                model: model,
                tools: [
                    EventTool(calls: events),
                    RecordingTool(name: "getWeather", cities: weatherCities),
                ]
            )

            let answer = try await Self.run(session, prompt: "Record the event", streaming: streaming)

            #expect(answer == "Saved.")
            #expect(events.withLock { $0 } == ["audit"])
            #expect(weatherCities.withLock { $0 }.isEmpty)
        }

        @Test(arguments: [false, true])
        func ignoresNestedToolLikeObjectsInsideNonCallOutputItems(streaming: Bool) async throws {
            let weatherCities = Locked<[String]>([])
            let transport = FakeTransport(replies: [
                try Self.makeReply(
                    output: [
                        [
                            "type": "reasoning",
                            "id": "rs_1",
                            "metadata": [
                                "example": [
                                    "type": "function_call",
                                    "call_id": "phantom_reasoning",
                                    "name": "getWeather",
                                    "arguments": ["city": "Paris"],
                                ]
                            ],
                        ],
                        [
                            "type": "message",
                            "id": "msg_1",
                            "role": "assistant",
                            "status": "completed",
                            "content": [
                                [
                                    "type": "output_text",
                                    "text": "Done.",
                                    "annotations": [
                                        [
                                            "type": "tool_call",
                                            "id": "phantom_annotation",
                                            "name": "getWeather",
                                            "arguments": ["city": "Rome"],
                                        ]
                                    ],
                                ]
                            ],
                        ],
                    ],
                    streaming: streaming
                ),
                try Self.makeReply(output: [Self.finalMessage("Unexpected second round.")], streaming: streaming),
            ])
            let model = OpenResponsesLanguageModel(
                baseURL: URL(string: "https://example.com/v1/")!,
                apiKey: "test",
                model: "test",
                transport: transport
            )
            let session = LanguageModelSession(
                model: model,
                tools: [RecordingTool(name: "getWeather", cities: weatherCities)]
            )

            let answer = try await Self.run(session, prompt: "Hi", streaming: streaming)

            #expect(answer == "Done.")
            #expect(weatherCities.withLock { $0 }.isEmpty)
            #expect(transport.handled == 1)
        }

        @Test(arguments: [false, true])
        func extractsToolUseInputAndNullCallIDFallback(streaming: Bool) async throws {
            let weatherCities = Locked<[String]>([])
            let transport = FakeTransport(replies: [
                try Self.makeReply(
                    output: [
                        [
                            "type": "message",
                            "id": "msg_1",
                            "role": "assistant",
                            "status": "completed",
                            "content": [
                                [
                                    "type": "tool_use",
                                    "id": "call_1",
                                    "name": "getWeather",
                                    "input": ["city": "Tokyo"],
                                ]
                            ],
                        ],
                        [
                            "type": "tool_use",
                            "call_id": NSNull(),
                            "id": "call_2",
                            "name": "getWeather",
                            "arguments": NSNull(),
                            "input": [
                                "city": "Osaka",
                                "nested": [
                                    "type": "function_call",
                                    "call_id": "phantom_input",
                                    "name": "getWeather",
                                    "arguments": ["city": "Kyoto"],
                                ],
                            ],
                        ],
                    ],
                    streaming: streaming
                ),
                try Self.makeReply(output: [Self.finalMessage("Both checked.")], streaming: streaming),
            ])
            let model = OpenResponsesLanguageModel(
                baseURL: URL(string: "https://example.com/v1/")!,
                apiKey: "test",
                model: "test",
                transport: transport
            )
            let session = LanguageModelSession(
                model: model,
                tools: [RecordingTool(name: "getWeather", cities: weatherCities)]
            )

            let answer = try await Self.run(session, prompt: "Check both", streaming: streaming)

            #expect(answer == "Both checked.")
            #expect(weatherCities.withLock { $0.sorted() } == ["Osaka", "Tokyo"])
            let recordedCalls = session.transcript.compactMap { entry -> [Transcript.ToolCall]? in
                guard case .toolCalls(let calls) = entry else { return nil }
                return Array(calls)
            }.flatMap { $0 }
            #expect(recordedCalls.map(\.id) == ["call_1", "call_2"])
            #expect(
                try recordedCalls.map { try $0.arguments.value(String.self, forProperty: "city") }
                    == ["Tokyo", "Osaka"]
            )
        }
    }

    @Suite(
        "OpenResponsesLanguageModel API",
        .enabled(if: openResponsesAPIKey?.isEmpty == false && openResponsesBaseURL != nil)
    )
    struct APITests {
        private let apiKey = openResponsesAPIKey!
        private var baseURL: URL { openResponsesBaseURL! }

        private var model: OpenResponsesLanguageModel {
            OpenResponsesLanguageModel(
                baseURL: baseURL,
                apiKey: apiKey,
                model: "gpt-4o-mini"
            )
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

        @Test func withCustomGenerationOptions() async throws {
            let session = LanguageModelSession(model: model)
            var options = GenerationOptions(
                temperature: 0.7,
                maximumResponseTokens: 50
            )
            options[custom: OpenResponsesLanguageModel.self] = .init(
                extraBody: ["user": .string("test-user-id")]
            )
            let response = try await session.respond(
                to: "Say hello",
                options: options
            )
            attachResponse(response)
            #expect(!response.content.isEmpty)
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
                #expect(toolOutput.toolName == "getWeather")
                foundToolOutput = true
            }
            #expect(foundToolOutput)
        }

        @Suite("Structured Output")
        struct StructuredOutputTests {
            @Generable
            struct Person {
                @Guide(description: "The person's full name")
                var name: String

                @Guide(description: "The person's age in years")
                var age: Int

                @Guide(description: "The person's email address")
                var email: String?
            }

            @Generable
            struct Book {
                @Guide(description: "The book's title")
                var title: String

                @Guide(description: "The book's author")
                var author: String

                @Guide(description: "The publication year")
                var year: Int
            }

            private var model: OpenResponsesLanguageModel {
                OpenResponsesLanguageModel(
                    baseURL: openResponsesBaseURL!,
                    apiKey: openResponsesAPIKey!,
                    model: "gpt-4o-mini"
                )
            }

            @Test func basicStructuredOutput() async throws {
                let session = LanguageModelSession(model: model)
                let response = try await session.respond(
                    to: "Generate a person named John Doe, age 30, email john@example.com",
                    generating: Person.self
                )
                attachResponse(response)
                #expect(!response.content.name.isEmpty)
                #expect(response.content.name.contains("John") || response.content.name.contains("Doe"))
                #expect(response.content.age > 0)
                #expect(response.content.age <= 100)
                #expect(response.content.email != nil)
            }

            @Test func structuredOutputWithOptionalField() async throws {
                let session = LanguageModelSession(model: model)
                let response = try await session.respond(
                    to: "Generate a person named Jane Smith, age 25, with no email",
                    generating: Person.self
                )
                attachResponse(response)
                #expect(!response.content.name.isEmpty)
                #expect(response.content.email == nil || response.content.email?.isEmpty == true)
            }

            @Test func structuredOutputWithNestedTypes() async throws {
                let session = LanguageModelSession(model: model)
                let response = try await session.respond(
                    to: "Generate a book titled 'The Swift Programming Language' by 'Apple Inc.' published in 2024",
                    generating: Book.self
                )
                attachResponse(response)
                #expect(!response.content.title.isEmpty)
                #expect(!response.content.author.isEmpty)
                #expect(response.content.year >= 2020)
            }

            @Test func streamingStructuredOutput() async throws {
                let session = LanguageModelSession(model: model)
                let stream = session.streamResponse(
                    to: "Generate a person named Alice, age 28, email alice@example.com",
                    generating: Person.self
                )
                var snapshots: [LanguageModelSession.ResponseStream<Person>.Snapshot] = []
                for try await snapshot in stream {
                    snapshots.append(snapshot)
                }
                #expect(!snapshots.isEmpty)
                let finalSnapshot = snapshots.last!
                #expect((finalSnapshot.content.name?.isEmpty ?? true) == false)
                #expect((finalSnapshot.content.age ?? 0) > 0)
            }
        }
    }
}
