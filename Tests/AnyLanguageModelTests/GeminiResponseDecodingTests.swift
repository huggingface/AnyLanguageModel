import Foundation
import Testing

@testable import AnyLanguageModel

/// Response decoding for Gemini server-tool parts, camelCase media fields,
/// optional candidate content/role, and thought-signature replay indices.
@Suite("Gemini response decoding")
struct GeminiResponseDecodingTests {
    @Generable
    struct Calculation: Equatable {
        let result: Int
    }

    private static func model(_ transport: FakeTransport) -> GeminiLanguageModel {
        GeminiLanguageModel(apiKey: "test", model: "gemini-2.5-flash", transport: transport)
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

    private static func contents(in body: Data) throws -> [[String: Any]] {
        let json = try #require(try JSONSerialization.jsonObject(with: body) as? [String: Any])
        return try #require(json["contents"] as? [[String: Any]])
    }

    @Test(arguments: [false, true])
    func decodesCodeExecutionPartsAlongsideTextAndStructuredOutput(streaming: Bool) async throws {
        let textParts: [[String: Any]] = [
            ["executableCode": ["language": "PYTHON", "code": "print(2 + 2)"]],
            ["codeExecutionResult": ["outcome": "OUTCOME_OK", "output": "4\n"]],
            ["text": "The answer is 4."],
        ]
        let structuredParts: [[String: Any]] = [
            ["executableCode": ["language": "PYTHON", "code": "print(6 * 7)"]],
            ["codeExecutionResult": ["outcome": "OUTCOME_OK", "output": "42\n"]],
            ["text": #"{"result":42}"#],
        ]
        let replies: [FakeTransport.Reply] =
            if streaming {
                [
                    try Self.sseReply([
                        ["candidates": [["content": ["role": "model", "parts": [textParts[0]]]]]],
                        [
                            "candidates": [
                                [
                                    "content": ["role": "model", "parts": [textParts[1], textParts[2]]],
                                    "finishReason": "STOP",
                                ]
                            ]
                        ],
                    ]),
                    try Self.sseReply([
                        [
                            "candidates": [
                                [
                                    "content": ["role": "model", "parts": structuredParts],
                                    "finishReason": "STOP",
                                ]
                            ]
                        ]
                    ]),
                ]
            } else {
                [
                    try Self.jsonReply([
                        "candidates": [
                            [
                                "content": ["role": "model", "parts": textParts],
                                "finishReason": "STOP",
                            ]
                        ]
                    ]),
                    try Self.jsonReply([
                        "candidates": [
                            [
                                "content": ["role": "model", "parts": structuredParts],
                                "finishReason": "STOP",
                            ]
                        ]
                    ]),
                ]
            }

        let transport = FakeTransport(replies: replies)
        let session = LanguageModelSession(model: Self.model(transport))

        let text =
            if streaming {
                try await session.streamResponse(to: "Compute 2 + 2").collect().content
            } else {
                try await session.respond(to: "Compute 2 + 2").content
            }
        #expect(text == "The answer is 4.")

        let structured =
            if streaming {
                try await session.streamResponse(to: "Compute 6 * 7", generating: Calculation.self).collect().content
            } else {
                try await session.respond(to: "Compute 6 * 7", generating: Calculation.self).content
            }
        #expect(structured == Calculation(result: 42))
    }

    @Test(arguments: [false, true])
    func decodesCamelCaseInlineDataAndFileDataInResponses(streaming: Bool) async throws {
        let parts: [[String: Any]] = [
            ["inlineData": ["mimeType": "image/png", "data": "iVBORw0KGgo="]],
            ["fileData": ["fileUri": "https://generativelanguage.googleapis.com/v1beta/files/chart1"]],
            ["text": "Chart generated."],
        ]
        let payload: [String: Any] = [
            "candidates": [
                [
                    "content": ["role": "model", "parts": parts],
                    "finishReason": "STOP",
                ]
            ]
        ]
        let reply = streaming ? try Self.sseReply([payload]) : try Self.jsonReply(payload)
        let transport = FakeTransport(replies: [reply])
        let session = LanguageModelSession(model: Self.model(transport))

        let text =
            if streaming {
                try await session.streamResponse(to: "Plot it").collect().content
            } else {
                try await session.respond(to: "Plot it").content
            }
        #expect(text == "Chart generated.")
    }

    @Test(arguments: [false, true])
    func preservesThoughtSignaturesAfterNonTextParts(streaming: Bool) async throws {
        let firstTurnParts: [[String: Any]] = [
            ["executableCode": ["language": "PYTHON", "code": "print(2 + 2)"]],
            ["codeExecutionResult": ["outcome": "OUTCOME_OK", "output": "4\n"]],
            ["inlineData": ["mimeType": "image/png", "data": "iVBORw0KGgo="]],
            ["text": "The answer is 4.", "thoughtSignature": "sig-after-code=="],
        ]
        let secondTurnParts: [[String: Any]] = [
            ["text": "Confirmed."]
        ]
        let firstPayload: [String: Any] = [
            "candidates": [
                [
                    "content": ["role": "model", "parts": firstTurnParts],
                    "finishReason": "STOP",
                ]
            ]
        ]
        let secondPayload: [String: Any] = [
            "candidates": [
                [
                    "content": ["role": "model", "parts": secondTurnParts],
                    "finishReason": "STOP",
                ]
            ]
        ]
        let transport = FakeTransport(replies: [
            streaming ? try Self.sseReply([firstPayload]) : try Self.jsonReply(firstPayload),
            streaming ? try Self.sseReply([secondPayload]) : try Self.jsonReply(secondPayload),
        ])
        let session = LanguageModelSession(model: Self.model(transport))

        let first =
            if streaming {
                try await session.streamResponse(to: "Compute 2 + 2").collect().content
            } else {
                try await session.respond(to: "Compute 2 + 2").content
            }
        #expect(first == "The answer is 4.")

        _ =
            if streaming {
                try await session.streamResponse(to: "Sure?").collect()
            } else {
                try await session.respond(to: "Sure?")
            }

        try #require(transport.bodies.count == 2)
        let replay = try Self.contents(in: transport.bodies[1])
        let modelTurnParts = try #require(replay[1]["parts"] as? [[String: Any]])
        try #require(modelTurnParts.count == 1)
        #expect(modelTurnParts[0]["text"] as? String == "The answer is 4.")
        #expect(modelTurnParts[0]["thoughtSignature"] as? String == "sig-after-code==")
    }

    @Test(arguments: [false, true])
    func preservesMixedToolRoundThoughtSignaturesAroundNonTextParts(streaming: Bool) async throws {
        let toolRoundParts: [[String: Any]] = [
            ["executableCode": ["language": "PYTHON", "code": "city = 'Paris'"]],
            ["text": "Checking.", "thoughtSignature": "sig-before-call=="],
            [
                "functionCall": ["name": "getWeather", "args": ["city": "Paris"]],
                "thoughtSignature": "sig-call==",
            ],
            ["codeExecutionResult": ["outcome": "OUTCOME_OK", "output": ""]],
            ["text": "Waiting.", "thoughtSignature": "sig-after-call=="],
        ]
        let finalParts: [[String: Any]] = [["text": "Sunny."]]
        let toolPayload: [String: Any] = [
            "candidates": [
                [
                    "content": ["role": "model", "parts": toolRoundParts],
                    "finishReason": "STOP",
                ]
            ]
        ]
        let finalPayload: [String: Any] = [
            "candidates": [
                [
                    "content": ["role": "model", "parts": finalParts],
                    "finishReason": "STOP",
                ]
            ]
        ]
        let transport = FakeTransport(replies: [
            streaming ? try Self.sseReply([toolPayload]) : try Self.jsonReply(toolPayload),
            streaming ? try Self.sseReply([finalPayload]) : try Self.jsonReply(finalPayload),
        ])
        let session = LanguageModelSession(model: Self.model(transport), tools: [WeatherTool()])

        let answer =
            if streaming {
                try await session.streamResponse(to: "Weather?").collect().content
            } else {
                try await session.respond(to: "Weather?").content
            }
        #expect(answer == "Checking.Waiting.Sunny.")

        try #require(transport.bodies.count == 2)
        let continuation = try Self.contents(in: transport.bodies[1])
        let modelParts = try #require(continuation[1]["parts"] as? [[String: Any]])
        try #require(modelParts.count == 3)
        #expect(modelParts[0]["text"] as? String == "Checking.")
        #expect(modelParts[0]["thoughtSignature"] as? String == "sig-before-call==")
        #expect((modelParts[1]["functionCall"] as? [String: Any])?["name"] as? String == "getWeather")
        #expect(modelParts[1]["thoughtSignature"] as? String == "sig-call==")
        #expect(modelParts[2]["text"] as? String == "Waiting.")
        #expect(modelParts[2]["thoughtSignature"] as? String == "sig-after-call==")
    }

    @Test(arguments: [false, true])
    func toleratesOmittedCandidateContentAndRoleAndRetainsUsage(streaming: Bool) async throws {
        if streaming {
            let transport = FakeTransport(replies: [
                try Self.sseReply([
                    // Omitted `role` on content.
                    ["candidates": [["content": ["parts": [["text": "Hello"]]]]]],
                    // Empty content object (`{}`) without `role` or `parts`.
                    ["candidates": [["content": [:]]]],
                    // Final metadata-only candidate with `content` omitted completely.
                    [
                        "candidates": [["finishReason": "STOP"]],
                        "usageMetadata": [
                            "promptTokenCount": 14,
                            "candidatesTokenCount": 6,
                        ],
                    ],
                ])
            ])
            let session = LanguageModelSession(model: Self.model(transport))
            let response = try await session.streamResponse(to: "Hi").collect()

            #expect(response.content == "Hello")
            #expect(response.requests.total.input.totalTokenCount == 14)
            #expect(response.requests.total.output.totalTokenCount == 6)
        } else {
            let transport = FakeTransport(replies: [
                try Self.jsonReply([
                    "candidates": [
                        [
                            "content": ["parts": [["text": "Hello"]]],
                            "finishReason": "STOP",
                        ]
                    ],
                    "usageMetadata": [
                        "promptTokenCount": 11,
                        "candidatesTokenCount": 4,
                    ],
                ]),
                try Self.jsonReply([
                    "candidates": [["finishReason": "SAFETY"]],
                    "usageMetadata": [
                        "promptTokenCount": 9,
                        "candidatesTokenCount": 0,
                    ],
                ]),
            ])
            let session = LanguageModelSession(model: Self.model(transport))

            let first = try await session.respond(to: "Hi")
            #expect(first.content == "Hello")
            #expect(first.requests.total.input.totalTokenCount == 11)
            #expect(first.requests.total.output.totalTokenCount == 4)

            let second = try await session.respond(to: "Blocked")
            #expect(second.content == "")
            #expect(second.requests.total.input.totalTokenCount == 9)
            #expect(second.requests.total.output.totalTokenCount == 0)
        }
    }
}
