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
}
