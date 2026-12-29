import Foundation
import Testing

@testable import AnyLanguageModel

/// Response decoding for Anthropic server-tool/unknown content blocks and unknown `stop_reason` values.
@Suite("Anthropic response decoding")
struct AnthropicResponseDecodingTests {
    @Generable
    struct SearchSummary: Equatable {
        let title: String
    }

    private static func model(_ transport: FakeTransport) -> AnthropicLanguageModel {
        AnthropicLanguageModel(apiKey: "test", model: "claude-sonnet-4-5", transport: transport)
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

    private static func message(
        content: [[String: Any]],
        stopReason: String? = "end_turn",
        usage: [String: Any]? = nil
    ) -> [String: Any] {
        var payload: [String: Any] = [
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-5",
            "content": content,
        ]
        if let stopReason { payload["stop_reason"] = stopReason }
        if let usage { payload["usage"] = usage }
        return payload
    }

    @Test(arguments: [false, true])
    func decodesServerToolBlocksAlongsideTextAndStructuredOutput(streaming: Bool) async throws {
        let serverUse: [String: Any] = [
            "type": "server_tool_use",
            "id": "srvtoolu_1",
            "name": "web_search",
            "input": ["query": "Swift 6"],
        ]
        let serverResult: [String: Any] = [
            "type": "web_search_tool_result",
            "tool_use_id": "srvtoolu_1",
            "content": [["type": "web_search_result", "url": "https://swift.org", "title": "Swift.org"]],
        ]

        let replies: [FakeTransport.Reply] =
            if streaming {
                [
                    try Self.sseReply([
                        ["type": "message_start", "message": Self.message(content: [], stopReason: nil)],
                        [
                            "type": "content_block_start",
                            "index": 0,
                            "content_block": [
                                "type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": [:],
                            ],
                        ],
                        [
                            "type": "content_block_delta",
                            "index": 0,
                            "delta": ["type": "input_json_delta", "partial_json": #"{"query":"Swift 6"}"#],
                        ],
                        ["type": "content_block_stop", "index": 0],
                        ["type": "content_block_start", "index": 1, "content_block": serverResult],
                        ["type": "content_block_stop", "index": 1],
                        [
                            "type": "content_block_start",
                            "index": 2,
                            "content_block": ["type": "text", "text": "Swift 6 is out."],
                        ],
                        ["type": "content_block_stop", "index": 2],
                        ["type": "message_delta", "delta": ["stop_reason": "end_turn"]],
                        ["type": "message_stop"],
                    ]),
                    try Self.sseReply([
                        ["type": "message_start", "message": Self.message(content: [], stopReason: nil)],
                        ["type": "content_block_start", "index": 0, "content_block": serverResult],
                        ["type": "content_block_stop", "index": 0],
                        [
                            "type": "content_block_start",
                            "index": 1,
                            "content_block": ["type": "text", "text": #"{"title":"Swift.org"}"#],
                        ],
                        ["type": "content_block_stop", "index": 1],
                        ["type": "message_stop"],
                    ]),
                ]
            } else {
                [
                    try Self.jsonReply(
                        Self.message(content: [serverUse, serverResult, ["type": "text", "text": "Swift 6 is out."]])
                    ),
                    try Self.jsonReply(
                        Self.message(content: [
                            serverUse, serverResult, ["type": "text", "text": #"{"title":"Swift.org"}"#],
                        ])
                    ),
                ]
            }

        let transport = FakeTransport(replies: replies)
        let session = LanguageModelSession(model: Self.model(transport))

        let text =
            if streaming {
                try await session.streamResponse(to: "News?").collect().content
            } else {
                try await session.respond(to: "News?").content
            }
        #expect(text == "Swift 6 is out.")

        let summary =
            if streaming {
                try await session.streamResponse(to: "Site?", generating: SearchSummary.self).collect().content
            } else {
                try await session.respond(to: "Site?", generating: SearchSummary.self).content
            }
        #expect(summary == SearchSummary(title: "Swift.org"))
    }

    @Test(arguments: [false, true])
    func preservesServerToolBlocksInToolContinuationRequests(streaming: Bool) async throws {
        let serverUse: [String: Any] = [
            "type": "server_tool_use",
            "id": "srvtoolu_1",
            "name": "web_search",
            "input": ["query": "Paris"],
        ]
        let serverResult: [String: Any] = [
            "type": "web_search_tool_result",
            "tool_use_id": "srvtoolu_1",
            "content": [["type": "web_search_result", "title": "Paris"]],
        ]
        let clientToolUse: [String: Any] = [
            "type": "tool_use",
            "id": "toolu_1",
            "name": "getWeather",
            "input": ["city": "Paris"],
        ]

        let replies: [FakeTransport.Reply] =
            if streaming {
                [
                    try Self.sseReply([
                        ["type": "message_start", "message": Self.message(content: [], stopReason: nil)],
                        [
                            "type": "content_block_start",
                            "index": 0,
                            "content_block": [
                                "type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": [:],
                            ],
                        ],
                        [
                            "type": "content_block_delta",
                            "index": 0,
                            "delta": ["type": "input_json_delta", "partial_json": #"{"query":"Paris"}"#],
                        ],
                        ["type": "content_block_stop", "index": 0],
                        ["type": "content_block_start", "index": 1, "content_block": serverResult],
                        ["type": "content_block_stop", "index": 1],
                        [
                            "type": "content_block_start",
                            "index": 2,
                            "content_block": ["type": "text", "text": "Checking."],
                        ],
                        ["type": "content_block_stop", "index": 2],
                        [
                            "type": "content_block_start",
                            "index": 3,
                            "content_block": [
                                "type": "tool_use", "id": "toolu_1", "name": "getWeather", "input": [:],
                            ],
                        ],
                        [
                            "type": "content_block_delta",
                            "index": 3,
                            "delta": ["type": "input_json_delta", "partial_json": #"{"city":"Paris"}"#],
                        ],
                        ["type": "content_block_stop", "index": 3],
                        ["type": "message_delta", "delta": ["stop_reason": "tool_use"]],
                        ["type": "message_stop"],
                    ]),
                    try Self.sseReply([
                        ["type": "message_start", "message": Self.message(content: [], stopReason: nil)],
                        [
                            "type": "content_block_start",
                            "index": 0,
                            "content_block": ["type": "text", "text": "Sunny."],
                        ],
                        ["type": "content_block_stop", "index": 0],
                        ["type": "message_stop"],
                    ]),
                ]
            } else {
                [
                    try Self.jsonReply(
                        Self.message(
                            content: [serverUse, serverResult, ["type": "text", "text": "Checking."], clientToolUse],
                            stopReason: "tool_use"
                        )
                    ),
                    try Self.jsonReply(Self.message(content: [["type": "text", "text": "Sunny."]])),
                ]
            }

        let transport = FakeTransport(replies: replies)
        let session = LanguageModelSession(model: Self.model(transport), tools: [WeatherTool()])

        let answer =
            if streaming {
                try await session.streamResponse(to: "Weather in Paris?").collect().content
            } else {
                try await session.respond(to: "Weather in Paris?").content
            }
        #expect(answer == "Checking.Sunny.")

        try #require(transport.bodies.count == 2)
        let continuation = try JSONDecoder().decode(JSONValue.self, from: transport.bodies[1])
        let messages = try #require(continuation.objectValue?["messages"]?.arrayValue)
        let assistant = try #require(messages.first { $0.objectValue?["role"] == .string("assistant") })
        let blocks = try #require(assistant.objectValue?["content"]?.arrayValue)
        #expect(
            blocks.compactMap { $0.objectValue?["type"]?.stringValue } == [
                "server_tool_use", "web_search_tool_result", "text", "tool_use",
            ]
        )
        #expect(blocks[0].objectValue?["input"]?.objectValue?["query"] == .string("Paris"))
        #expect(blocks[1].objectValue?["tool_use_id"] == .string("srvtoolu_1"))
    }

    @Test(arguments: [false, true])
    func toleratesUnknownStopReasonAndRetainsUsage(streaming: Bool) async throws {
        let reply: FakeTransport.Reply =
            if streaming {
                try Self.sseReply([
                    [
                        "type": "message_start",
                        "message": Self.message(
                            content: [],
                            stopReason: "compaction",
                            usage: ["input_tokens": 17, "output_tokens": 0]
                        ),
                    ],
                    [
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": ["type": "text", "text": "Compacted."],
                    ],
                    ["type": "content_block_stop", "index": 0],
                    [
                        "type": "message_delta",
                        "delta": ["stop_reason": "compaction"],
                        "usage": ["output_tokens": 5],
                    ],
                    ["type": "message_stop"],
                ])
            } else {
                try Self.jsonReply(
                    Self.message(
                        content: [["type": "text", "text": "Compacted."]],
                        stopReason: "compaction",
                        usage: ["input_tokens": 17, "output_tokens": 5]
                    )
                )
            }

        let transport = FakeTransport(replies: [reply])
        let session = LanguageModelSession(model: Self.model(transport))

        let response =
            if streaming {
                try await session.streamResponse(to: "Summarize").collect()
            } else {
                try await session.respond(to: "Summarize")
            }

        #expect(response.content == "Compacted.")
        #expect(response.requests.total.input.totalTokenCount == 17)
        #expect(response.requests.total.output.totalTokenCount == 5)
    }

    @Test(arguments: [false, true])
    func toleratesUnknownBlockWithNonStringDataAndNonObjectInput(streaming: Bool) async throws {
        let customBlock: [String: Any] = [
            "type": "custom_server_result",
            "data": ["items": [1, 2]],
            "input": "raw-input",
        ]
        let clientToolUse: [String: Any] = [
            "type": "tool_use",
            "id": "toolu_1",
            "name": "getWeather",
            "input": ["city": "Paris"],
        ]
        let replies: [FakeTransport.Reply] =
            if streaming {
                [
                    try Self.sseReply([
                        ["type": "message_start", "message": Self.message(content: [], stopReason: nil)],
                        ["type": "content_block_start", "index": 0, "content_block": customBlock],
                        ["type": "content_block_stop", "index": 0],
                        ["type": "content_block_start", "index": 1, "content_block": clientToolUse],
                        ["type": "content_block_stop", "index": 1],
                        ["type": "message_stop"],
                    ]),
                    try Self.sseReply([
                        ["type": "message_start", "message": Self.message(content: [], stopReason: nil)],
                        [
                            "type": "content_block_start",
                            "index": 0,
                            "content_block": ["type": "text", "text": "Done."],
                        ],
                        ["type": "content_block_stop", "index": 0],
                        ["type": "message_stop"],
                    ]),
                ]
            } else {
                [
                    try Self.jsonReply(
                        Self.message(content: [customBlock, clientToolUse], stopReason: "tool_use")
                    ),
                    try Self.jsonReply(Self.message(content: [["type": "text", "text": "Done."]])),
                ]
            }

        let transport = FakeTransport(replies: replies)
        let session = LanguageModelSession(model: Self.model(transport), tools: [WeatherTool()])

        let answer =
            if streaming {
                try await session.streamResponse(to: "Run").collect().content
            } else {
                try await session.respond(to: "Run").content
            }
        #expect(answer == "Done.")
        try #require(transport.bodies.count == 2)
        let continuation = try JSONDecoder().decode(JSONValue.self, from: transport.bodies[1])
        let messages = try #require(continuation.objectValue?["messages"]?.arrayValue)
        let assistant = try #require(messages.first { $0.objectValue?["role"] == .string("assistant") })
        let blocks = try #require(assistant.objectValue?["content"]?.arrayValue)
        #expect(blocks.compactMap { $0.objectValue?["type"]?.stringValue } == ["custom_server_result", "tool_use"])
        #expect(blocks[0].objectValue?["input"] == .string("raw-input"))
    }

    // MARK: - Replies without an answer

    /// A reply with these blocks, each of which streams whole in its start event.
    ///
    /// The streamed reply gives the stop reason in `message_delta`,
    /// or in `message_start` if `stopsAtStart` is true.
    private static func reply(
        content: [[String: Any]],
        stopReason: String?,
        includesUsage: Bool = false,
        stopsAtStart: Bool = false,
        streaming: Bool
    ) throws -> FakeTransport.Reply {
        let usage: [String: Any]? = includesUsage ? ["input_tokens": 9, "output_tokens": 0] : nil
        guard streaming else {
            return try jsonReply(message(content: content, stopReason: stopReason, usage: usage))
        }
        var events: [[String: Any]] = [
            [
                "type": "message_start",
                "message": message(content: [], stopReason: stopsAtStart ? stopReason : nil, usage: usage),
            ]
        ]
        for (index, block) in content.enumerated() {
            events.append(["type": "content_block_start", "index": index, "content_block": block])
            events.append(["type": "content_block_stop", "index": index])
        }
        if !stopsAtStart {
            events.append(["type": "message_delta", "delta": ["stop_reason": stopReason as Any? ?? NSNull()]])
        }
        events.append(["type": "message_stop"])
        return try sseReply(events)
    }

    private static func answer(
        from session: LanguageModelSession,
        options: GenerationOptions = GenerationOptions(),
        streaming: Bool
    ) async throws -> String {
        if streaming {
            try await session.streamResponse(to: "Hi", options: options).collect().content
        } else {
            try await session.respond(to: "Hi", options: options).content
        }
    }

    private static func expectNoSavedResponse(
        in session: LanguageModelSession,
        sourceLocation: SourceLocation = #_sourceLocation
    ) {
        let savedResponse = session.transcript.contains { entry in
            if case .response = entry { true } else { false }
        }
        #expect(!savedResponse, sourceLocation: sourceLocation)
    }

    private static func expectNoAnswerError(
        _ error: any Error,
        stopReason: String,
        in session: LanguageModelSession,
        sourceLocation: SourceLocation = #_sourceLocation
    ) {
        #expect("\(error)".contains(stopReason), sourceLocation: sourceLocation)
        #expect(!(error is DecodingError), sourceLocation: sourceLocation)
        if stopReason == "refusal" {
            guard case LanguageModelSession.GenerationError.refusal = error else {
                Issue.record("Expected a refusal, got \(error)", sourceLocation: sourceLocation)
                return
            }
        } else if stopReason == "model_context_window_exceeded" {
            guard case LanguageModelSession.GenerationError.exceededContextWindowSize = error else {
                Issue.record("Expected a context window error, got \(error)", sourceLocation: sourceLocation)
                return
            }
        } else {
            guard case LanguageModelSession.GenerationError.decodingFailure = error else {
                Issue.record("Expected a decoding failure, got \(error)", sourceLocation: sourceLocation)
                return
            }
        }
        expectNoSavedResponse(in: session, sourceLocation: sourceLocation)
    }

    @Test(arguments: [false, true], ["new_reason", "refusal"])
    func throwsForMissingContent(streaming: Bool, stopReason: String) async throws {
        for includesUsage in [false, true] {
            for stopsAtStart in streaming ? [false, true] : [false] {
                let reply = try Self.reply(
                    content: [],
                    stopReason: stopReason,
                    includesUsage: includesUsage,
                    stopsAtStart: stopsAtStart,
                    streaming: streaming
                )
                let session = LanguageModelSession(model: Self.model(FakeTransport(replies: [reply])))

                let error = try await #require(throws: (any Error).self) {
                    try await Self.answer(from: session, streaming: streaming)
                }
                Self.expectNoAnswerError(error, stopReason: stopReason, in: session)
                #expect(session.usage.input.totalTokenCount == (includesUsage ? 9 : 0))
            }
        }
    }

    @Test(arguments: [false, true], ["new_reason", "refusal"])
    func throwsForMissingContentAfterToolRound(streaming: Bool, stopReason: String) async throws {
        let toolRound: [[String: Any]] = [
            ["type": "text", "text": "Checking."],
            ["type": "tool_use", "id": "toolu_1", "name": "getWeather", "input": ["city": "Paris"]],
        ]
        for includesUsage in [false, true] {
            let transport = FakeTransport(replies: [
                try Self.reply(content: toolRound, stopReason: "tool_use", streaming: streaming),
                try Self.reply(
                    content: [],
                    stopReason: stopReason,
                    includesUsage: includesUsage,
                    streaming: streaming
                ),
            ])
            let session = LanguageModelSession(model: Self.model(transport), tools: [WeatherTool()])

            let error = try await #require(throws: (any Error).self) {
                try await Self.answer(from: session, streaming: streaming)
            }
            Self.expectNoAnswerError(error, stopReason: stopReason, in: session)
            #expect(transport.bodies.count == 2)
        }
    }

    @Test(arguments: [false, true], ["new_reason", "refusal"])
    func throwsForMissingStructuredContent(streaming: Bool, stopReason: String) async throws {
        for includesUsage in [false, true] {
            let reply = try Self.reply(
                content: [],
                stopReason: stopReason,
                includesUsage: includesUsage,
                streaming: streaming
            )
            let session = LanguageModelSession(model: Self.model(FakeTransport(replies: [reply])))

            let error = try await #require(throws: (any Error).self) {
                if streaming {
                    _ = try await session.streamResponse(to: "Hi", generating: SearchSummary.self).collect()
                } else {
                    _ = try await session.respond(to: "Hi", generating: SearchSummary.self)
                }
            }
            Self.expectNoAnswerError(error, stopReason: stopReason, in: session)
        }
    }

    @Test(arguments: [false, true], ["refusal", "max_tokens", "model_context_window_exceeded"])
    func throwsForOnlyServerToolUse(streaming: Bool, stopReason: String) async throws {
        let serverUse: [String: Any] = [
            "type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": ["query": "Paris"],
        ]
        let reply = try Self.reply(content: [serverUse], stopReason: stopReason, streaming: streaming)
        let session = LanguageModelSession(model: Self.model(FakeTransport(replies: [reply])))

        let error = try await #require(throws: (any Error).self) {
            try await Self.answer(from: session, streaming: streaming)
        }
        Self.expectNoAnswerError(error, stopReason: stopReason, in: session)
    }

    @Test(arguments: [false, true], ["max_tokens", "refusal"])
    func keepsTextThatIsCutOff(streaming: Bool, stopReason: String) async throws {
        let text: [String: Any] = ["type": "text", "text": "Once upon"]
        let reply = try Self.reply(content: [text], stopReason: stopReason, streaming: streaming)
        let session = LanguageModelSession(model: Self.model(FakeTransport(replies: [reply])))

        let options = GenerationOptions(maximumResponseTokens: 2)
        #expect(try await Self.answer(from: session, options: options, streaming: streaming) == "Once upon")
    }

    @Test(arguments: [false, true])
    func throwsForTextThatIsCutOffAtTheDefaultLimit(streaming: Bool) async throws {
        let text: [String: Any] = ["type": "text", "text": "Once upon"]
        let reply = try Self.reply(content: [text], stopReason: "max_tokens", streaming: streaming)
        let transport = FakeTransport(replies: [reply])
        let session = LanguageModelSession(model: Self.model(transport))

        let error = try await #require(throws: LanguageModelSession.GenerationError.self) {
            try await Self.answer(from: session, streaming: streaming)
        }
        Self.expectNoAnswerError(error, stopReason: "max_tokens", in: session)
        #expect("\(error)".contains("maximumResponseTokens"))
        let body = try JSONDecoder().decode(JSONValue.self, from: transport.bodies[0])
        #expect(body.objectValue?["max_tokens"] == .int(1024))
    }

    /// Claude pauses a long turn that runs server tools, so its text so far, such as
    /// "I'll search for that.", isn't the answer, whatever limit the caller set.
    @Test(arguments: [false, true])
    func throwsForTextOfAPausedTurn(streaming: Bool) async throws {
        let content: [[String: Any]] = [
            ["type": "text", "text": "I'll search for that."],
            ["type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": ["query": "Paris"]],
        ]
        for options in [GenerationOptions(), GenerationOptions(maximumResponseTokens: 100)] {
            let reply = try Self.reply(content: content, stopReason: "pause_turn", streaming: streaming)
            let session = LanguageModelSession(model: Self.model(FakeTransport(replies: [reply])))

            let error = try await #require(throws: LanguageModelSession.GenerationError.self) {
                try await Self.answer(from: session, options: options, streaming: streaming)
            }
            Self.expectNoAnswerError(error, stopReason: "pause_turn", in: session)
        }
    }

    /// The caller can also set the limit in the extra body.
    @Test(arguments: [false, true])
    func keepsTextThatIsCutOffAtALimitInTheExtraBody(streaming: Bool) async throws {
        let text: [String: Any] = ["type": "text", "text": "Once upon"]
        let reply = try Self.reply(content: [text], stopReason: "max_tokens", streaming: streaming)
        let session = LanguageModelSession(model: Self.model(FakeTransport(replies: [reply])))
        var options = GenerationOptions()
        options[custom: AnthropicLanguageModel.self] = .init(extraBody: ["max_tokens": 2])

        #expect(try await Self.answer(from: session, options: options, streaming: streaming) == "Once upon")
    }

    @Test(arguments: [false, true], ["end_turn", "stop_sequence", nil])
    func acceptsEmptyReplyWithoutFailureReason(streaming: Bool, stopReason: String?) async throws {
        let reply = try Self.reply(content: [], stopReason: stopReason, includesUsage: true, streaming: streaming)
        let session = LanguageModelSession(model: Self.model(FakeTransport(replies: [reply])))

        #expect(try await Self.answer(from: session, streaming: streaming) == "")
    }

    // MARK: - Streamed server-tool input

    /// A streamed reply whose first block is a server-tool use with these input fragments.
    private static func serverToolReply(
        fragments: [String],
        then content: [[String: Any]],
        stopReason: String
    ) throws -> FakeTransport.Reply {
        var events: [[String: Any]] = [
            ["type": "message_start", "message": message(content: [], stopReason: nil)],
            [
                "type": "content_block_start",
                "index": 0,
                "content_block": [
                    "type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": [:],
                ],
            ],
        ]
        for fragment in fragments {
            events.append([
                "type": "content_block_delta",
                "index": 0,
                "delta": ["type": "input_json_delta", "partial_json": fragment],
            ])
        }
        events.append(["type": "content_block_stop", "index": 0])
        for (index, block) in content.enumerated() {
            events.append(["type": "content_block_start", "index": index + 1, "content_block": block])
            events.append(["type": "content_block_stop", "index": index + 1])
        }
        events.append(["type": "message_delta", "delta": ["stop_reason": stopReason]])
        events.append(["type": "message_stop"])
        return try sseReply(events)
    }

    private static var weatherUse: [String: Any] {
        [
            "type": "tool_use", "id": "toolu_1", "name": "getWeather", "input": ["city": "Paris"],
        ]
    }

    @Test func throwsForTruncatedServerToolInputBeforeToolsRun() async throws {
        let transport = FakeTransport(replies: [
            try Self.serverToolReply(
                fragments: [#"{"query":"#],
                then: [Self.weatherUse],
                stopReason: "tool_use"
            ),
            try Self.reply(content: [["type": "text", "text": "Sunny."]], stopReason: "end_turn", streaming: true),
        ])
        let weather = spy(on: WeatherTool())
        let session = LanguageModelSession(model: Self.model(transport), tools: [weather])

        await #expect(throws: DecodingError.self) {
            try await Self.answer(from: session, streaming: true)
        }
        #expect(await weather.calls.isEmpty)
        #expect(transport.bodies.count == 1)
        Self.expectNoSavedResponse(in: session)
    }

    @Test func sendsBackSplitServerToolInput() async throws {
        let transport = FakeTransport(replies: [
            try Self.serverToolReply(
                fragments: ["", #"{"que"#, #"ry":"Par"#, #"is"}"#],
                then: [Self.weatherUse],
                stopReason: "tool_use"
            ),
            try Self.reply(content: [["type": "text", "text": "Sunny."]], stopReason: "end_turn", streaming: true),
        ])
        let session = LanguageModelSession(model: Self.model(transport), tools: [WeatherTool()])

        #expect(try await Self.answer(from: session, streaming: true) == "Sunny.")
        try #require(transport.bodies.count == 2)
        let continuation = try JSONDecoder().decode(JSONValue.self, from: transport.bodies[1])
        let messages = try #require(continuation.objectValue?["messages"]?.arrayValue)
        let assistant = try #require(messages.first { $0.objectValue?["role"] == .string("assistant") })
        let blocks = try #require(assistant.objectValue?["content"]?.arrayValue)
        #expect(blocks.first?.objectValue?["input"] == .object(["query": .string("Paris")]))
    }

    /// Without a client tool call, nothing sends the cut-off input back,
    /// so the round is judged by its text and stop reason.
    @Test func judgesTruncatedServerToolInputWithoutToolCallByItsText() async throws {
        let fragments = [#"{"query":"#]
        let empty = LanguageModelSession(
            model: Self.model(
                FakeTransport(replies: [
                    try Self.serverToolReply(fragments: fragments, then: [], stopReason: "max_tokens")
                ])
            )
        )
        let error = try await #require(throws: (any Error).self) {
            try await Self.answer(from: empty, streaming: true)
        }
        Self.expectNoAnswerError(error, stopReason: "max_tokens", in: empty)

        let text: [String: Any] = ["type": "text", "text": "Once upon"]
        let cutOff = LanguageModelSession(
            model: Self.model(
                FakeTransport(replies: [
                    try Self.serverToolReply(fragments: fragments, then: [text], stopReason: "max_tokens")
                ])
            )
        )
        #expect(
            try await Self.answer(from: cutOff, options: GenerationOptions(maximumResponseTokens: 2), streaming: true)
                == "Once upon"
        )
    }
}
