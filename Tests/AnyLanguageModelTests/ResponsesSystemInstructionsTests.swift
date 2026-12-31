import Foundation
import Testing

@testable import AnyLanguageModel

/// Instructions go to the OpenAI Responses and Open Responses APIs in the top-level
/// `instructions` field, with multiple instructions entries joined in order.
@Suite("Responses system instructions")
struct ResponsesSystemInstructionsTests {
    enum Provider: CaseIterable, Sendable {
        case openAIResponses
        case openResponses
    }

    @Test(arguments: Provider.allCases, [false, true])
    func instructionsEntriesAreJoinedWithoutImages(provider: Provider, streaming: Bool) async throws {
        let transport = FakeTransport(replies: [try Self.reply(text: "Hi", streaming: streaming)])
        let image = Transcript.AttachmentSegment(
            content: .image(.init(imageData: Data([0x89, 0x50, 0x4E, 0x47]), mimeType: "image/png"))
        )
        let transcript = Transcript(entries: [
            .instructions(
                .init(
                    segments: [.text(.init(content: "First.")), .attachment(image), .text(.init(content: "Second."))],
                    toolDefinitions: []
                )
            ),
            .instructions(.init(segments: [.text(.init(content: "Third."))], toolDefinitions: [])),
        ])
        let session = LanguageModelSession(model: Self.model(provider, transport: transport), transcript: transcript)

        try await Self.respond(in: session, streaming: streaming)

        let body = try #require(try transport.bodies.map(Self.json).first)
        #expect(body["instructions"] as? String == "First.\nSecond.\nThird.")
        let input = try #require(body["input"] as? [[String: Any]])
        #expect(input.count == 1)
        #expect(input.first?["role"] as? String == "user")
    }

    @Test(arguments: Provider.allCases)
    func trailingEmptyInstructionsDoesNotClearEarlierInstructions(provider: Provider) async throws {
        let transport = FakeTransport(replies: [try Self.reply(text: "Hi", streaming: false)])
        let transcript = Transcript(entries: [
            .instructions(.init(segments: [.text(.init(content: "Keep me."))], toolDefinitions: [])),
            .instructions(.init(segments: [.text(.init(content: ""))], toolDefinitions: [])),
        ])
        let session = LanguageModelSession(model: Self.model(provider, transport: transport), transcript: transcript)

        try await Self.respond(in: session, streaming: false)

        let body = try #require(try transport.bodies.map(Self.json).first)
        #expect(body["instructions"] as? String == "Keep me.")
    }

    @Test(arguments: Provider.allCases)
    func emptyInstructionsOmitsField(provider: Provider) async throws {
        let transport = FakeTransport(replies: [try Self.reply(text: "Hi", streaming: false)])
        let transcript = Transcript(entries: [
            .instructions(.init(segments: [.text(.init(content: ""))], toolDefinitions: []))
        ])
        let session = LanguageModelSession(model: Self.model(provider, transport: transport), transcript: transcript)

        try await Self.respond(in: session, streaming: false)

        let body = try #require(try transport.bodies.map(Self.json).first)
        #expect(body["instructions"] == nil)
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

    private static func respond(in session: LanguageModelSession, streaming: Bool) async throws {
        if streaming {
            _ = try await session.streamResponse(to: "Hello").collect()
        } else {
            _ = try await session.respond(to: "Hello")
        }
    }

    private static func json(_ data: Data) throws -> [String: Any] {
        try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
    }

    private static func encode(_ object: [String: Any]) throws -> String {
        String(decoding: try JSONSerialization.data(withJSONObject: object), as: UTF8.self)
    }

    private static func reply(text: String, streaming: Bool) throws -> FakeTransport.Reply {
        let message: [String: Any] = [
            "type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
            "content": [["type": "output_text", "text": text, "annotations": []]],
        ]
        let response: [String: Any] = ["id": "resp_1", "output": [message]]
        guard streaming else {
            return .init(chunks: [try encode(response)])
        }
        let events: [[String: Any]] = [
            ["type": "response.output_text.delta", "delta": text],
            ["type": "response.completed", "response": response],
        ]
        return .init(chunks: try events.map { "data: \(try encode($0))\n\n" })
    }
}
