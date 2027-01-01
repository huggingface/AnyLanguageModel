import Foundation
import Testing

@testable import AnyLanguageModel

/// Output text extraction for OpenAI Responses and Open Responses across non-streaming and streaming replies.
@Suite("Responses output text extraction")
struct ResponsesOutputTextTests {
    enum Provider: CaseIterable, Sendable {
        case openAIResponses
        case openResponses
    }

    @Generable
    struct Answer: Equatable {
        let value: String
    }

    struct WeatherTool: Tool {
        let name = "getWeather"
        let description = "Returns weather for a city"

        @Generable
        struct Arguments {
            var city: String
        }

        func call(arguments: Arguments) async throws -> String {
            "Sunny in \(arguments.city)"
        }
    }

    @Test(arguments: Provider.allCases)
    func structuredOutputUsesTopLevelOutputTextWhenOutputIsOmitted(provider: Provider) async throws {
        let reply = try Self.jsonReply(["id": "resp_1", "output_text": #"{"value":"Hi"}"#])
        let transport = FakeTransport(replies: [reply])
        let session = LanguageModelSession(model: Self.model(provider, transport: transport))

        let response = try await session.respond(to: "Hello", generating: Answer.self)

        #expect(response.content == Answer(value: "Hi"))
    }

    @Test(arguments: Provider.allCases)
    func structuredOutputJoinsMultipleOutputTextBlocks(provider: Provider) async throws {
        let reply = try Self.jsonReply([
            "id": "resp_1",
            "output": [
                [
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        ["type": "output_text", "text": "", "annotations": []],
                        ["type": "output_text", "text": #"{"value":"#, "annotations": []],
                    ],
                ],
                [
                    "type": "message",
                    "id": "msg_2",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        ["type": "output_text", "text": #""Hi"}"#, "annotations": []]
                    ],
                ],
            ],
        ])
        let transport = FakeTransport(replies: [reply])
        let session = LanguageModelSession(model: Self.model(provider, transport: transport))

        let response = try await session.respond(to: "Hello", generating: Answer.self)

        #expect(response.content == Answer(value: "Hi"))
    }

    @Test(
        arguments: Provider.allCases,
        [
            // An answer before commentary.
            [#"{"value":"Hi"}"#, "I kept it short."],
            // Commentary before an answer.
            ["Here is the answer.", #"{"value":"Hi"}"#],
            // Two complete answers.
            [#"{"value":"Hi"}"#, #"{"value":"Bye"}"#],
            // Commentary that is itself a JSON value.
            ["42", #"{"value":"Hi"}"#],
            ["[1]", #"{"value":"Hi"}"#],
            // An answer split so that one part is a JSON value.
            [#"{"value":"#, #""Hi""#, "}"],
        ]
    )
    func structuredOutputSelectsAnswerAmongMessages(provider: Provider, texts: [String]) async throws {
        let reply = try Self.jsonReply(["id": "resp_1", "output": texts.map { Self.message($0) }])
        let transport = FakeTransport(replies: [reply])
        let session = LanguageModelSession(model: Self.model(provider, transport: transport))

        let response = try await session.respond(to: "Hello", generating: Answer.self)

        #expect(response.content == Answer(value: "Hi"))
    }

    /// The commentary is complete JSON, and the answer isn't.
    ///
    /// When the commentary comes after the answer, this holds only if the two together still read as cut-off JSON,
    /// as they do here, where the answer ends inside a string.
    @Test(
        arguments: Provider.allCases,
        [
            ["[1]", #"{"value":"Hi"#], ["42", #"{"value":"Hi"#], [#""Checking""#, #"{"value":"Hi"#],
            [#"{"value":"Hi"#, "[1]"], ["Here is the answer.", "[1]", #"{"value":"Hi"#],
        ]
    )
    func structuredOutputThrowsForACutOffAnswerBesideAJSONValue(provider: Provider, texts: [String]) async throws {
        for blocksAreInOneMessage in [false, true] {
            var body: [String: Any] = [
                "id": "resp_1",
                "output": blocksAreInOneMessage ? [Self.message(texts)] : texts.map { Self.message($0) },
            ]
            // A server might not say that it cut the reply off.
            for reason in [nil, "max_output_tokens"] {
                if let reason {
                    body["status"] = "incomplete"
                    body["incomplete_details"] = ["reason": reason]
                }
                let transport = FakeTransport(replies: [try Self.jsonReply(body)])
                let session = LanguageModelSession(model: Self.model(provider, transport: transport))

                let error = await #expect(throws: LanguageModelSession.GenerationError.self) {
                    try await session.respond(to: "Hello", schema: Answer.generationSchema)
                }
                #expect(error?.localizedDescription.contains("(\(reason ?? "the JSON ends early"))") == true)
            }
        }
    }

    /// What the limit cut off is the commentary.
    @Test(arguments: Provider.allCases, ["I kept", "[Sear", "[1, 2", #"{"note":"I ke"#])
    func structuredOutputKeepsAnAnswerBeforeCutOffCommentary(provider: Provider, commentary: String) async throws {
        let reply = try Self.jsonReply([
            "id": "resp_1", "status": "incomplete", "incomplete_details": ["reason": "max_output_tokens"],
            "output": [Self.message(#"{"value":"Hi"}"#), Self.message(commentary)],
        ])
        let transport = FakeTransport(replies: [reply])
        let session = LanguageModelSession(model: Self.model(provider, transport: transport))

        let response = try await session.respond(to: "Hello", generating: Answer.self)

        #expect(response.content == Answer(value: "Hi"))
    }

    /// A server that doesn't apply the schema can send an array without the object around it.
    @Test(arguments: Provider.allCases, ["I kept it short.", "[Searching the web]", "{Thinking}"])
    func structuredOutputKeepsAnArrayBesideCommentary(provider: Provider, commentary: String) async throws {
        for texts in [[#"["a","b"]"#, commentary], [commentary, #"["a","b"]"#]] {
            let reply = try Self.jsonReply(["id": "resp_1", "output": texts.map { Self.message($0) }])
            let transport = FakeTransport(replies: [reply])
            let session = LanguageModelSession(model: Self.model(provider, transport: transport))

            let response = try await session.respond(to: "Hello", generating: [String].self)

            #expect(response.content == ["a", "b"])
        }
    }

    @Test(arguments: Provider.allCases)
    func structuredOutputSelectsAnswerBeforeCommentaryInOneMessage(provider: Provider) async throws {
        let reply = try Self.jsonReply([
            "id": "resp_1",
            "output": [Self.message(#"{"value":"Hi"}"#, "I kept it short.")],
        ])
        let transport = FakeTransport(replies: [reply])
        let session = LanguageModelSession(model: Self.model(provider, transport: transport))

        let response = try await session.respond(to: "Hello", generating: Answer.self)

        #expect(response.content == Answer(value: "Hi"))
    }

    @Test(arguments: Provider.allCases, [#"{"value":"Bye"}"#, "Here is the answer."])
    func structuredOutputPrefersItemsToConflictingTopLevelText(
        provider: Provider,
        outputText: String
    ) async throws {
        let reply = try Self.jsonReply([
            "id": "resp_1",
            "output_text": outputText,
            "output": [Self.message(#"{"value":"Hi"}"#)],
        ])
        let transport = FakeTransport(replies: [reply])
        let session = LanguageModelSession(model: Self.model(provider, transport: transport))

        let response = try await session.respond(to: "Hello", generating: Answer.self)

        #expect(response.content == Answer(value: "Hi"))
    }

    /// A provider that doesn't apply the schema can return an array without its wrapper object.
    @Test(
        arguments: Provider.allCases,
        [
            [#"[{"value":"Hi"}]"#, "I kept it short."],
            ["[", #"{"value":"Hi"}"#, "]"],
            [#"{"response":[{"value":"Hi"}]}"#, "I kept it short."],
        ]
    )
    func structuredOutputSelectsArrayAnswer(provider: Provider, texts: [String]) async throws {
        let reply = try Self.jsonReply(["id": "resp_1", "output": texts.map { Self.message($0) }])
        let transport = FakeTransport(replies: [reply])
        let session = LanguageModelSession(model: Self.model(provider, transport: transport))

        let response = try await session.respond(to: "Hello", generating: [Answer].self)

        #expect(response.content == [Answer(value: "Hi")])
    }

    @Test(arguments: Provider.allCases)
    func structuredOutputReplaysSelectedAnswerAfterToolRound(provider: Provider) async throws {
        let transport = FakeTransport(replies: [
            try Self.jsonReply([
                "id": "resp_1",
                "output": [
                    Self.message(#"{"value":"Draft"}"#),
                    Self.message("Checking."),
                    [
                        "type": "function_call",
                        "id": "fc_1",
                        "call_id": "call_1",
                        "name": "getWeather",
                        "arguments": #"{"city":"Paris"}"#,
                    ],
                ],
            ]),
            try Self.jsonReply([
                "id": "resp_2",
                "output_text": "Done.",
                "output": [Self.message(#"{"value":"Sunny"}"#), Self.message("Done.")],
            ]),
            try Self.jsonReply(["id": "resp_3", "output_text": "Bye."]),
        ])
        let session = LanguageModelSession(
            model: Self.model(provider, transport: transport),
            tools: [WeatherTool()]
        )

        let response = try await session.respond(to: "Weather?", generating: Answer.self)
        _ = try await session.respond(to: "Thanks")

        #expect(response.content == Answer(value: "Sunny"))
        #expect(response.rawContent.jsonString == #"{"value":"Sunny"}"#)
        // The tool round replays all of its text, and the response replays only the answer.
        #expect(
            try Self.assistantTexts(in: transport.bodies[2])
                == [#"{"value":"Draft"}Checking."#, #"{"value":"Sunny"}"#]
        )
    }

    @Test(arguments: Provider.allCases)
    func emptyTopLevelOutputTextFallsBackToOutputItems(provider: Provider) async throws {
        let transport = FakeTransport(replies: [
            try Self.jsonReply([
                "id": "resp_1",
                "output_text": "",
                "output": [Self.message("Hello")],
            ]),
            try Self.jsonReply([
                "id": "resp_2",
                "output_text": "",
                "output": [Self.message(#"{"value":"Hi"}"#)],
            ]),
        ])
        let session = LanguageModelSession(model: Self.model(provider, transport: transport))

        let text = try await session.respond(to: "First")
        let structured = try await session.respond(to: "Second", generating: Answer.self)

        #expect(text.content == "Hello")
        #expect(structured.content == Answer(value: "Hi"))
    }

    @Test(arguments: Provider.allCases, [nil, ""])
    func structuredOutputThrowsNoResponseWhenOutputIsEmpty(
        provider: Provider,
        outputText: String?
    ) async throws {
        var payload: [String: Any] = ["id": "resp_1", "output": []]
        if let outputText {
            payload["output_text"] = outputText
        }
        let transport = FakeTransport(replies: [try Self.jsonReply(payload)])
        let session = LanguageModelSession(model: Self.model(provider, transport: transport))

        switch provider {
        case .openAIResponses:
            do {
                _ = try await session.respond(to: "Hello", generating: Answer.self)
                Issue.record("Expected OpenAILanguageModelError.noResponseGenerated")
            } catch OpenAILanguageModelError.noResponseGenerated {
                // Expected.
            }
        case .openResponses:
            do {
                _ = try await session.respond(to: "Hello", generating: Answer.self)
                Issue.record("Expected OpenResponsesLanguageModelError.noResponseGenerated")
            } catch OpenResponsesLanguageModelError.noResponseGenerated {
                // Expected.
            }
        }
    }

    @Test(arguments: Provider.allCases)
    func streamRecoversTextFromCompletedEventWithoutDeltas(provider: Provider) async throws {
        let transport = FakeTransport(replies: [
            try Self.streamReply([
                [
                    "type": "response.completed",
                    "response": ["id": "resp_1", "output_text": "Hello"],
                ]
            ]),
            try Self.streamReply([
                [
                    "type": "response.completed",
                    "response": [
                        "id": "resp_2",
                        "output": [
                            [
                                "type": "message",
                                "id": "msg_1",
                                "role": "assistant",
                                "status": "completed",
                                "content": [
                                    ["type": "output_text", "text": #"{"value":"#, "annotations": []],
                                    ["type": "output_text", "text": #""Hi"}"#, "annotations": []],
                                ],
                            ]
                        ],
                    ],
                ]
            ]),
        ])
        let session = LanguageModelSession(model: Self.model(provider, transport: transport))

        let text = try await session.streamResponse(to: "First").collect()
        #expect(text.content == "Hello")

        let structured = try await session.streamResponse(to: "Second", generating: Answer.self).collect()
        #expect(structured.content == Answer(value: "Hi"))
    }

    @Test(arguments: Provider.allCases)
    func streamDoesNotDuplicateCompletedTextAfterDeltas(provider: Provider) async throws {
        let transport = FakeTransport(replies: [
            try Self.streamReply([
                ["type": "response.output_text.delta", "delta": "Hel"],
                ["type": "response.output_text.delta", "delta": "lo"],
                [
                    "type": "response.completed",
                    "response": [
                        "id": "resp_1",
                        "output_text": "Hello",
                        "output": [Self.message("Hello")],
                    ],
                ],
            ]),
            try Self.streamReply([
                ["type": "response.output_text.delta", "delta": #"{"value":"#],
                ["type": "response.output_text.delta", "delta": #""Hi"}"#],
                [
                    "type": "response.completed",
                    "response": [
                        "id": "resp_2",
                        "output_text": #"{"value":"Hi"}"#,
                        "output": [Self.message(#"{"value":"Hi"}"#)],
                    ],
                ],
            ]),
        ])
        let session = LanguageModelSession(model: Self.model(provider, transport: transport))

        let text = try await session.streamResponse(to: "First").collect()
        #expect(text.content == "Hello")

        let structured = try await session.streamResponse(to: "Second", generating: Answer.self).collect()
        #expect(structured.content == Answer(value: "Hi"))
    }

    @Test(arguments: Provider.allCases)
    func streamToolRoundRecoversCompletedTextWithoutDeltas(provider: Provider) async throws {
        let transport = FakeTransport(replies: [
            try Self.streamReply([
                [
                    "type": "response.completed",
                    "response": [
                        "id": "resp_1",
                        "output": [
                            Self.message("Checking."),
                            [
                                "type": "function_call",
                                "id": "fc_1",
                                "call_id": "call_1",
                                "name": "getWeather",
                                "arguments": #"{"city":"Paris"}"#,
                            ],
                        ],
                    ],
                ]
            ]),
            try Self.streamReply([
                [
                    "type": "response.completed",
                    "response": ["id": "resp_2", "output_text": "Sunny."],
                ]
            ]),
            try Self.streamReply([
                [
                    "type": "response.completed",
                    "response": ["id": "resp_3", "output_text": "Bye."],
                ]
            ]),
        ])
        let session = LanguageModelSession(
            model: Self.model(provider, transport: transport),
            tools: [WeatherTool()]
        )

        let first = try await session.streamResponse(to: "Weather?").collect()
        let second = try await session.streamResponse(to: "Thanks").collect()

        #expect(first.content == "Checking.Sunny.")
        #expect(second.content == "Bye.")
        #expect(try Self.assistantTexts(in: transport.bodies[2]) == ["Checking.", "Sunny."])
    }

    // MARK: - Commentary in a stream

    /// The messages of a reply, and which of them is the answer. The other messages are commentary.
    struct Reply: Sendable, CustomTestStringConvertible {
        let texts: [String]
        var answer = #"{"value":"Hi"}"#

        var testDescription: String { texts.joined(separator: " | ") }
    }

    private static let repliesWithCommentary = [
        Reply(texts: ["Here is the answer.", #"{"value":"Hi"}"#]),
        Reply(texts: [#"{"value":"Hi"}"#, "I kept it short."]),
        Reply(texts: ["Here is the answer.", #"{"value":"Hi"}"#, "I kept it short."]),
        // Two complete answers.
        Reply(texts: [#"{"value":"Hi"}"#, #"{"value":"Bye"}"#]),
        // Commentary that is itself a JSON value.
        Reply(texts: ["42", #"{"value":"Hi"}"#]),
        Reply(texts: ["[1]", #"{"value":"Hi"}"#]),
        // Commentary that starts as JSON does.
        Reply(texts: ["[Searching the web]", #"{"value":"Hi"}"#]),
        Reply(texts: ["{Thinking}", #"{"value":"Hi"}"#]),
        // An answer split so that one part is a JSON value.
        Reply(texts: [#"{"value":"#, #""Hi""#, "}"]),
    ]

    private static var weatherCall: [String: Any] {
        [
            "type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "getWeather",
            "arguments": #"{"city":"Paris"}"#,
        ]
    }

    /// How the event that ends a stream repeats the messages.
    enum Completion: CaseIterable, Sendable {
        case output, emptyOutput, outputWithoutText, outputTextOnly, missing
    }

    /// The events of a reply that streams each message in two deltas.
    ///
    /// - Parameter indexed: Whether the deltas say which message they belong to.
    private static func events(
        _ texts: [String],
        completion: Completion,
        indexed: Bool = true,
        calls: [[String: Any]] = []
    ) -> [[String: Any]] {
        var events: [[String: Any]] = texts.enumerated().flatMap { index, text in
            let half = text.index(text.startIndex, offsetBy: text.count / 2)
            return [text[..<half], text[half...]].map { part in
                var event: [String: Any] = ["type": "response.output_text.delta", "delta": String(part)]
                if indexed {
                    // The reply's first item is its reasoning.
                    event["output_index"] = index + 1
                    event["content_index"] = 0
                }
                return event
            }
        }
        let reasoning: [String: Any] = ["type": "reasoning", "id": "rs_1", "summary": []]
        var response: [String: Any] = ["id": "resp_1", "output": [[String: Any]]()]
        switch completion {
        case .output: response["output"] = [reasoning] + texts.map { message($0) } + calls
        case .emptyOutput: break
        case .outputWithoutText: response["output"] = [reasoning] + texts.map { _ in message("") }
        case .outputTextOnly:
            response["output"] = nil
            response["output_text"] = texts.joined()
        case .missing: return events
        }
        events.append(["type": "response.completed", "response": response])
        return events
    }

    @Test(arguments: Provider.allCases, repliesWithCommentary)
    func streamSelectsAnswerAmongMessages(provider: Provider, reply: Reply) async throws {
        for completion in Completion.allCases {
            let transport = FakeTransport(replies: [
                try Self.streamReply(Self.events(reply.texts, completion: completion)),
                try Self.streamReply([
                    ["type": "response.completed", "response": ["id": "resp_2", "output_text": "Bye."]]
                ]),
            ])
            let session = LanguageModelSession(model: Self.model(provider, transport: transport))

            let response = try await session.streamResponse(to: "Hello", generating: Answer.self).collect()
            _ = try await session.streamResponse(to: "Thanks").collect()

            #expect(response.content == Answer(value: "Hi"), "\(completion)")
            #expect(response.rawContent.jsonString == reply.answer, "\(completion)")
            // As without streaming, the response replays only the answer.
            #expect(try Self.assistantTexts(in: transport.bodies[1]) == [reply.answer], "\(completion)")
        }
    }

    /// A compatible server may leave out `output_index`, but the completed output still has the messages.
    @Test(arguments: Provider.allCases, repliesWithCommentary)
    func streamWithoutIndexesSelectsAnswerInCompletedOutput(provider: Provider, reply: Reply) async throws {
        let events = Self.events(reply.texts, completion: .output, indexed: false)
        let transport = FakeTransport(replies: [try Self.streamReply(events)])
        let session = LanguageModelSession(model: Self.model(provider, transport: transport))

        let response = try await session.streamResponse(to: "Hello", generating: Answer.self).collect()

        #expect(response.content == Answer(value: "Hi"))
    }

    @Test(arguments: Provider.allCases, [Completion.output, .emptyOutput])
    func streamSelectsAnswerBeforeCommentaryInOneMessage(
        provider: Provider,
        completion: Completion
    ) async throws {
        let texts = [#"{"value":"Hi"}"#, "I kept it short."]
        let deltas: [[String: Any]] = texts.enumerated().map { index, text in
            ["type": "response.output_text.delta", "output_index": 0, "content_index": index, "delta": text]
        }
        let output = completion == .output ? [Self.message(texts[0], texts[1])] : []
        let end: [String: Any] = ["type": "response.completed", "response": ["id": "resp_1", "output": output]]
        let transport = FakeTransport(replies: [try Self.streamReply(deltas + [end])])
        let session = LanguageModelSession(model: Self.model(provider, transport: transport))

        let response = try await session.streamResponse(to: "Hello", generating: Answer.self).collect()

        #expect(response.content == Answer(value: "Hi"))
    }

    /// The answer keeps growing in the snapshots, and commentary after it changes nothing.
    @Test(arguments: Provider.allCases)
    func snapshotsHaveTheAnswerWithoutCommentary(provider: Provider) async throws {
        let texts = ["Here is the answer.", #"{"value":"Hi there"}"#, "I kept it short."]
        let transport = FakeTransport(replies: [
            try Self.streamReply(Self.events(texts, completion: .output))
        ])
        let session = LanguageModelSession(model: Self.model(provider, transport: transport))

        var snapshots: [String] = []
        for try await snapshot in session.streamResponse(to: "Hello", schema: Answer.generationSchema) {
            let json = snapshot.rawContent.jsonString
            if snapshots.last != json { snapshots.append(json) }
        }

        // Before the answer starts, content without a type of its own has the text itself.
        #expect(
            snapshots == [
                #""Here is t""#, #""Here is the answer.""#, #"{"value":""}"#, #"{"value":"Hi there"}"#,
            ]
        )
    }

    /// A server that doesn't apply the schema can send an array without the object around it.
    @Test(arguments: Provider.allCases)
    func snapshotsHaveAnArrayWithoutCommentary(provider: Provider) async throws {
        let transport = FakeTransport(replies: [
            try Self.streamReply(Self.events([#"["a","b"]"#, "I kept it short."], completion: .output))
        ])
        let session = LanguageModelSession(model: Self.model(provider, transport: transport))

        var snapshots: [String] = []
        for try await snapshot in session.streamResponse(to: "Hello", schema: [String].generationSchema) {
            let json = snapshot.rawContent.jsonString
            if snapshots.last != json { snapshots.append(json) }
        }

        #expect(snapshots.last == #"["a","b"]"#)
        #expect(!snapshots.contains { $0.contains("short") }, "\(snapshots)")
    }

    /// The snapshots of a tool round keep its draft, also after the tool ran.
    @Test(arguments: Provider.allCases)
    func snapshotsOfAToolRoundHaveTheDraftWithoutCommentary(provider: Provider) async throws {
        let draft = [#"{"value":"Draft"}"#, "Checking."]
        let transport = FakeTransport(replies: [
            try Self.streamReply(Self.events(draft, completion: .output, calls: [Self.weatherCall])),
            try Self.streamReply(Self.events([#"{"value":"Sunny"}"#], completion: .output)),
        ])
        let session = LanguageModelSession(
            model: Self.model(provider, transport: transport),
            tools: [WeatherTool()]
        )

        var snapshots: [String] = []
        var afterTool: String?
        for try await snapshot in session.streamResponse(to: "Weather?", schema: Answer.generationSchema) {
            let json = snapshot.rawContent.jsonString
            snapshots.append(json)
            if afterTool == nil, !snapshot.transcriptEntries.isEmpty { afterTool = json }
        }

        #expect(afterTool == draft[0])
        #expect(snapshots.last == #"{"value":"Sunny"}"#)
        #expect(!snapshots.contains { $0.contains("Checking") }, "\(snapshots)")
    }

    /// The server doesn't say that it cut the reply off.
    @Test(arguments: Provider.allCases, [Completion.output, .emptyOutput, .missing])
    func streamThrowsForACutOffAnswerAfterCommentary(provider: Provider, completion: Completion) async throws {
        let texts = ["Here is the list.", #"{"response":["a","b"#]
        let transport = FakeTransport(replies: [try Self.streamReply(Self.events(texts, completion: completion))])
        let session = LanguageModelSession(model: Self.model(provider, transport: transport))

        let error = await #expect(throws: LanguageModelSession.GenerationError.self) {
            try await session.streamResponse(to: "Hello", generating: [String].self).collect()
        }
        #expect(error?.localizedDescription.contains("the JSON ends early") == true)
    }

    /// Commentary that is itself a JSON value doesn't take the place of the answer that the limit cut off.
    @Test(arguments: Provider.allCases, ["[1]", #""Checking""#, "null"])
    func streamThrowsForACutOffAnswerAfterAJSONValue(provider: Provider, commentary: String) async throws {
        func session(_ answer: String, hasOutput: Bool) throws -> LanguageModelSession {
            let texts = [commentary, answer]
            let end: [String: Any] = [
                "type": "response.incomplete",
                "response": [
                    "id": "resp_1", "status": "incomplete",
                    "incomplete_details": ["reason": "max_output_tokens"],
                    "output": hasOutput ? texts.map { Self.message($0) } : [],
                ] as [String: Any],
            ]
            let reply = try Self.streamReply(Self.events(texts, completion: .missing) + [end])
            return LanguageModelSession(model: Self.model(provider, transport: FakeTransport(replies: [reply])))
        }

        for hasOutput in [true, false] {
            let list = try session(#"{"response":["a","b"#, hasOutput: hasOutput)
            let listError = await #expect(throws: LanguageModelSession.GenerationError.self) {
                try await list.streamResponse(to: "Hello", generating: [String].self).collect()
            }
            #expect(listError?.localizedDescription.contains("(max_output_tokens)") == true)

            let object = try session(#"{"value":"Hi"#, hasOutput: hasOutput)
            let objectError = await #expect(throws: LanguageModelSession.GenerationError.self) {
                try await object.streamResponse(to: "Hello", generating: Answer.self).collect()
            }
            #expect(objectError?.localizedDescription.contains("(max_output_tokens)") == true)
        }
    }

    /// The final round has no answer, so the draft in the tool round's snapshots must not become the response.
    @Test(arguments: Provider.allCases)
    func streamDoesNotReturnTheDraftOfAToolRound(provider: Provider) async throws {
        let transport = FakeTransport(replies: [
            try Self.streamReply(
                Self.events(
                    ["Here is a draft.", #"{"response":["draft"]}"#],
                    completion: .output,
                    calls: [Self.weatherCall]
                )
            ),
            try Self.streamReply(Self.events(["Done."], completion: .output)),
        ])
        let session = LanguageModelSession(
            model: Self.model(provider, transport: transport),
            tools: [WeatherTool()]
        )

        await #expect(throws: (any Error).self) {
            try await session.streamResponse(to: "Weather?", generating: [String].self).collect()
        }
        #expect(transport.bodies.count == 2)
    }

    /// Without indexes and without a completed output, nothing separates the commentary from the answer.
    /// The response is then the last snapshot from before the commentary.
    @Test(arguments: Provider.allCases)
    func streamKeepsTheAnswerBeforeCommentaryThatNothingSeparates(provider: Provider) async throws {
        let texts = [#"{"response":["a"]}"#, "I kept it short."]
        let events = Self.events(texts, completion: .emptyOutput, indexed: false)
        let transport = FakeTransport(replies: [try Self.streamReply(events)])
        let session = LanguageModelSession(model: Self.model(provider, transport: transport))

        let response = try await session.streamResponse(to: "Hello", generating: [String].self).collect()

        #expect(response.content == ["a"])
    }

    /// The text of a tool round goes back whole, with the commentary.
    @Test(arguments: Provider.allCases)
    func streamReplaysAllTextOfAToolRound(provider: Provider) async throws {
        let draft = [#"{"value":"Draft"}"#, "Checking."]
        let transport = FakeTransport(replies: [
            try Self.streamReply(Self.events(draft, completion: .output, calls: [Self.weatherCall])),
            try Self.streamReply(Self.events([#"{"value":"Sunny"}"#, "Done."], completion: .output)),
            try Self.streamReply([
                ["type": "response.completed", "response": ["id": "resp_3", "output_text": "Bye."]]
            ]),
        ])
        let session = LanguageModelSession(
            model: Self.model(provider, transport: transport),
            tools: [WeatherTool()]
        )

        let response = try await session.streamResponse(to: "Weather?", generating: Answer.self).collect()
        _ = try await session.streamResponse(to: "Thanks").collect()

        #expect(response.content == Answer(value: "Sunny"))
        #expect(try Self.assistantTexts(in: transport.bodies[2]) == [draft.joined(), #"{"value":"Sunny"}"#])
    }

    /// The text also goes back whole when a delegate stops the round, which ends the response.
    @Test(arguments: Provider.allCases)
    func streamReplaysAllTextOfAStoppedToolRound(provider: Provider) async throws {
        let draft = [#"{"response":["draft"]}"#, "Checking."]
        let transport = FakeTransport(replies: [
            try Self.streamReply(Self.events(draft, completion: .output, calls: [Self.weatherCall])),
            try Self.streamReply([
                ["type": "response.completed", "response": ["id": "resp_2", "output_text": "Bye."]]
            ]),
        ])
        let session = LanguageModelSession(
            model: Self.model(provider, transport: transport),
            tools: [WeatherTool()]
        )
        let delegate = StoppingDelegate()
        session.toolExecutionDelegate = delegate

        _ = try await session.streamResponse(to: "Weather?", generating: [String].self).collect()
        session.toolExecutionDelegate = nil
        _ = try await session.streamResponse(to: "Thanks").collect()

        #expect(try Self.assistantTexts(in: transport.bodies[1]).first == draft.joined())
    }

    /// Text responses still have every message.
    @Test(arguments: Provider.allCases)
    func textStreamKeepsEveryMessage(provider: Provider) async throws {
        let texts = ["Let me see. ", #"{"value":"Hi"}"#, " Done."]
        let transport = FakeTransport(replies: [
            try Self.streamReply(Self.events(texts, completion: .output)),
            try Self.streamReply([["type": "response.completed", "response": ["id": "resp_2", "output_text": "Bye."]]]),
        ])
        let session = LanguageModelSession(model: Self.model(provider, transport: transport))

        let response = try await session.streamResponse(to: "Hello").collect()
        _ = try await session.streamResponse(to: "Thanks").collect()

        #expect(response.content == texts.joined())
        #expect(try Self.assistantTexts(in: transport.bodies[1]) == [texts.joined()])
    }

    private final class StoppingDelegate: ToolExecutionDelegate {
        func toolCallDecision(
            for toolCall: Transcript.ToolCall,
            in session: LanguageModelSession
        ) async -> ToolExecutionDecision { .stop }
    }

    // MARK: - Fixtures

    private static func model(_ provider: Provider, transport: FakeTransport) -> any LanguageModel {
        switch provider {
        case .openAIResponses:
            OpenAILanguageModel(apiKey: "test", model: "test", apiVariant: .responses, transport: transport)
        case .openResponses:
            OpenResponsesLanguageModel(
                baseURL: URL(string: "https://example.com/v1/")!,
                apiKey: "test",
                model: "test",
                transport: transport
            )
        }
    }

    /// The text of each assistant message in a request body.
    private static func assistantTexts(in body: Data) throws -> [String] {
        let object = try #require(try JSONSerialization.jsonObject(with: body) as? [String: Any])
        let input = try #require(object["input"] as? [[String: Any]])
        return input.compactMap { item -> String? in
            guard item["type"] as? String == "message", item["role"] as? String == "assistant" else {
                return nil
            }
            if let text = item["content"] as? String { return text }
            return (item["content"] as? [[String: Any]] ?? []).compactMap { $0["text"] as? String }.joined()
        }
    }

    private static func message(_ texts: String...) -> [String: Any] { message(texts) }

    private static func message(_ texts: [String]) -> [String: Any] {
        [
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": texts.map { ["type": "output_text", "text": $0, "annotations": []] as [String: Any] },
        ]
    }

    private static func encode(_ object: [String: Any]) throws -> String {
        String(decoding: try JSONSerialization.data(withJSONObject: object), as: UTF8.self)
    }

    private static func jsonReply(_ object: [String: Any]) throws -> FakeTransport.Reply {
        .init(chunks: [try encode(object)])
    }

    private static func streamReply(_ events: [[String: Any]]) throws -> FakeTransport.Reply {
        .init(chunks: try events.map { "data: \(try encode($0))\n\n" })
    }
}
