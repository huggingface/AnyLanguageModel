import Foundation
import Testing

@testable import AnyLanguageModel

@Suite("Image MIME types")
struct ImageMIMETypeTests {
    enum Provider: CaseIterable, Sendable {
        case anthropic, gemini, chatCompletions, responses, openResponses

        func model(_ transport: FakeTransport) -> any LanguageModel {
            switch self {
            case .anthropic:
                AnthropicLanguageModel(apiKey: "test", model: "test", transport: transport)
            case .gemini:
                GeminiLanguageModel(apiKey: "test", model: "test", transport: transport)
            case .chatCompletions:
                OpenAILanguageModel(
                    apiKey: "test",
                    model: "test",
                    apiVariant: .chatCompletions,
                    transport: transport
                )
            case .responses:
                OpenAILanguageModel(apiKey: "test", model: "test", apiVariant: .responses, transport: transport)
            case .openResponses:
                OpenResponsesLanguageModel(
                    baseURL: OpenAILanguageModel.defaultBaseURL,
                    apiKey: "test",
                    model: "test",
                    transport: transport
                )
            }
        }

        var reply: FakeTransport.Reply {
            let body =
                switch self {
                case .anthropic:
                    #"{"id":"1","type":"message","role":"assistant","model":"test","#
                        + #""content":[{"type":"text","text":"Done"}],"stop_reason":"end_turn"}"#
                case .gemini:
                    #"{"candidates":[{"content":{"role":"model","parts":[{"text":"Done"}]}}]}"#
                case .chatCompletions:
                    #"{"id":"1","choices":[{"message":{"role":"assistant","content":"Done"}}]}"#
                case .responses, .openResponses:
                    #"{"id":"1","output_text":"Done"}"#
                }
            return .init(chunks: [body])
        }
    }

    @Test(
        arguments: Provider.allCases,
        [
            ("image/jpg", "image/jpeg"), ("IMAGE/PNG", "image/png"), ("image/jpeg; charset=binary", "image/jpeg"),
            ("image/tiff", "image/tiff"),
        ]
    )
    func aPromptSendsTheNormalizedType(provider: Provider, types: (given: String, sent: String)) async throws {
        let transport = FakeTransport(replies: [provider.reply])
        let session = LanguageModelSession(model: provider.model(transport))
        _ = try await session.respond {
            "Describe it"
            Attachment(imageData: testImageData, mimeType: types.given)
        }

        // JSONSerialization and JSONEncoder can escape a slash.
        let body = String(decoding: transport.bodies[0], as: UTF8.self).replacingOccurrences(of: "\\/", with: "/")
        switch provider {
        case .anthropic, .gemini: #expect(body.contains("\"\(types.sent)\""))
        case .chatCompletions, .responses, .openResponses: #expect(body.contains("data:\(types.sent);base64,"))
        }
        let given = session.transcript.compactMap { entry -> String? in
            guard case .prompt(let prompt) = entry, case .image(let image)? = prompt.segments.last else { return nil }
            return image.attachment.mimeType
        }
        #expect(given == [types.given])
    }
}
