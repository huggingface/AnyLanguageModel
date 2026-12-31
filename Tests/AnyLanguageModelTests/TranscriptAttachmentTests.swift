import Foundation
import Testing

@testable import AnyLanguageModel

/// The attachment types that replace a transcript's image segments.
@Suite("Transcript attachments")
struct TranscriptAttachmentTests {
    private static let webURL = URL(string: "https://example.com/a.jpg")!
    /// These bytes start like a JPEG file, but no decoder can read them:
    /// a test that keeps them shows that nothing encodes an image again.
    private static let jpeg = Data([0xFF, 0xD8, 0xFF, 0xE0])

    /// Each image with the JSON that version 1.6.1 writes for its segment.
    private static let saved: [(image: Transcript.ImageAttachment, json: String)] = [
        (
            .init(imageData: jpeg, mimeType: "image/jpeg"),
            #"{"image":{"_0":{"id":"i","source":{"data":"/9j/4A==","kind":"data","mimeType":"image/jpeg"}}}}"#
        ),
        (
            .init(imageURL: webURL),
            #"{"image":{"_0":{"id":"i","source":{"kind":"url","url":"https://example.com/a.jpg"}}}}"#
        ),
        (
            .init(imageURL: URL(fileURLWithPath: "/tmp/a.png")),
            #"{"image":{"_0":{"id":"i","source":{"kind":"url","url":"file:///tmp/a.png"}}}}"#
        ),
    ]

    @Test func anImageGivesItsBytesAndMIMETypeOrItsURL() {
        let encoded = Transcript.ImageAttachment(imageData: Self.jpeg, mimeType: "image/jpeg")
        #expect(encoded.data == Self.jpeg)
        #expect(encoded.mimeType == "image/jpeg")
        #expect(encoded.url == nil)

        let linked = Transcript.ImageAttachment(imageURL: Self.webURL)
        #expect(linked.url == Self.webURL)
        #expect(linked.data == nil)
        #expect(linked.mimeType == nil)
    }

    @Test func aSegmentGivesBackItsAttachment() throws {
        for (image, _) in Self.saved {
            let attachment = Transcript.AttachmentSegment(id: "i", content: .image(image))
            let segment = Transcript.Segment.attachment(attachment)
            #expect(segment.id == "i")
            #expect(segment.attachment == attachment)
            #expect(attachment.description == "<image>")
            #expect(attachment.description == segment.description)
        }
        #expect(Transcript.Segment.text(.init(content: "Hi")).attachment == nil)
        #expect(Transcript.Segment.structure(.init(source: "s", content: GeneratedContent("Hi"))).attachment == nil)
    }

    @Test(arguments: [false, true])
    func aSessionKeepsTheIDOfAnAttachment(streaming: Bool) async throws {
        let segments = Self.saved.enumerated().map { index, saved in
            Transcript.Segment.attachment(.init(id: "photo-\(index)", content: .image(saved.image)))
        }
        let history = Transcript(entries: [
            .prompt(.init(segments: segments)),
            .response(.init(assetIDs: [], segments: [.text(.init(content: "Done"))])),
        ])
        let session = LanguageModelSession(model: MockLanguageModel(), transcript: history)
        if streaming {
            _ = try await session.streamResponse(to: "Again").collect()
        } else {
            _ = try await session.respond(to: "Again")
        }
        guard case .prompt(let prompt)? = session.transcript.first else {
            Issue.record("Missing prompt")
            return
        }
        #expect(prompt.segments == segments)
        #expect(prompt.segments.map(\.id) == ["photo-0", "photo-1", "photo-2"])
    }

    @Test func savedImagesKeepTheirJSON() throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        for (image, json) in Self.saved {
            let segment = Transcript.Segment.attachment(.init(id: "i", content: .image(image)))
            #expect(String(decoding: try encoder.encode(segment), as: UTF8.self) == json)
            #expect(try JSONDecoder().decode(Transcript.Segment.self, from: Data(json.utf8)) == segment)
        }
    }

    @Test(arguments: [false, true])
    func aPromptKeepsTheBytesOfAnEncodedImage(streaming: Bool) async throws {
        let session = LanguageModelSession(model: MockLanguageModel())
        let prompt = Prompt {
            "Describe it"
            Attachment(imageData: Self.jpeg, mimeType: "image/jpeg")
        }
        if streaming {
            _ = try await session.streamResponse(to: prompt).collect()
        } else {
            _ = try await session.respond(to: prompt)
        }
        guard case .prompt(let recorded)? = session.transcript.first else {
            Issue.record("Missing prompt")
            return
        }
        #expect(recorded.segments.first?.description == "Describe it")
        #expect(
            recorded.segments.last?.attachment?.content
                == .image(.init(imageData: Self.jpeg, mimeType: "image/jpeg"))
        )
    }

    @Test(arguments: LocalImageFileTests.Provider.allCases)
    func aProviderSendsTheBytesOfAnEncodedImage(provider: LocalImageFileTests.Provider) async throws {
        let transport = FakeTransport(replies: [provider.reply(streaming: false)])
        let session = LanguageModelSession(model: provider.model(transport))
        _ = try await session.respond {
            "Describe it"
            Attachment(imageData: Self.jpeg, mimeType: "image/jpeg")
        }
        // JSONSerialization and JSONEncoder can escape a slash.
        let body = String(decoding: transport.bodies[0], as: UTF8.self).replacingOccurrences(of: "\\/", with: "/")
        #expect(body.contains(Self.jpeg.base64EncodedString()))
        #expect(body.contains("image/jpeg"))
        #expect(!body.contains("image/png"))
    }

    @Test func anthropicSendsTheBytesOfAnEncodedImage() async throws {
        let reply = #"""
            {"id":"m","type":"message","role":"assistant","model":"test","content":[{"type":"text","text":"Done"}],\#
            "stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}
            """#
        let transport = FakeTransport(replies: [.init(chunks: [reply])])
        let model = AnthropicLanguageModel(apiKey: "test", model: "test", transport: transport)
        let message = try await Self.messageWithEncodedImage(to: model, over: transport)

        let content = try #require(message["content"] as? [[String: Any]])
        let source = try #require(content.last?["source"] as? [String: Any])
        #expect(source["data"] as? String == Self.jpeg.base64EncodedString())
        #expect(source["media_type"] as? String == "image/jpeg")
    }

    /// Ollama takes no MIME type.
    @Test func ollamaSendsTheBytesOfAnEncodedImage() async throws {
        let reply =
            #"{"model":"test","created_at":"2026-01-01T00:00:00Z","message":{"role":"assistant","content":"Done"},"done":true}"#
        let transport = FakeTransport(replies: [.init(chunks: [reply])])
        let model = OllamaLanguageModel(model: "test", transport: transport)
        let message = try await Self.messageWithEncodedImage(to: model, over: transport)
        #expect(message["images"] as? [String] == [Self.jpeg.base64EncodedString()])
    }

    /// The last message of the request for a prompt with an encoded image.
    private static func messageWithEncodedImage(
        to model: any LanguageModel,
        over transport: FakeTransport
    ) async throws -> [String: Any] {
        _ = try await LanguageModelSession(model: model).respond {
            "Describe it"
            Attachment(imageData: jpeg, mimeType: "image/jpeg")
        }
        let body = try #require(try JSONSerialization.jsonObject(with: transport.bodies[0]) as? [String: Any])
        return try #require((body["messages"] as? [[String: Any]])?.last)
    }

    #if canImport(FoundationModels) && compiler(>=6.4) && !os(tvOS) && !os(watchOS)
        @available(macOS 27, iOS 27, visionOS 27, *)
        @Test func foundationModelsTakesAnEncodedImage() throws {
            let image = Prompt { Attachment(imageData: testImageData, mimeType: "image/png") }
            _ = try image.toFoundationModels()

            let unreadable = Prompt { Attachment(imageData: Self.jpeg, mimeType: "image/jpeg") }
            #expect(throws: PromptBridgeError.self) { _ = try unreadable.toFoundationModels() }
        }
    #endif
}
