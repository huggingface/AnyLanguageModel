import Foundation
import Testing

@testable import AnyLanguageModel

/// Prompt images that are local files, which a hosted provider can't read by URL.
@Suite("Local image files")
struct LocalImageFileTests {
    enum Provider: CaseIterable, Sendable {
        case chatCompletions, responses, openResponses, gemini

        /// The models that also connect to other servers, such as llama-server and vLLM.
        static let openAICompatible: [Self] = [.chatCompletions, .responses, .openResponses]

        /// `baseURL` doesn't apply to Gemini.
        func model(
            _ transport: FakeTransport,
            baseURL: URL = OpenAILanguageModel.defaultBaseURL
        ) -> any LanguageModel {
            switch self {
            case .chatCompletions, .responses:
                OpenAILanguageModel(
                    baseURL: baseURL,
                    apiKey: "test",
                    model: "test",
                    apiVariant: self == .responses ? .responses : .chatCompletions,
                    transport: transport
                )
            case .openResponses:
                OpenResponsesLanguageModel(
                    baseURL: baseURL,
                    apiKey: "test",
                    model: "test",
                    transport: transport
                )
            case .gemini:
                GeminiLanguageModel(apiKey: "test", model: "test", transport: transport)
            }
        }

        func reply(streaming: Bool) -> FakeTransport.Reply {
            let payload =
                switch self {
                case .chatCompletions:
                    streaming
                        ? #"{"id":"1","choices":[{"delta":{"content":"Done"}}]}"#
                        : #"{"id":"1","choices":[{"message":{"role":"assistant","content":"Done"}}]}"#
                case .responses, .openResponses:
                    streaming
                        ? #"{"type":"response.completed","response":{"id":"1","output_text":"Done"}}"#
                        : #"{"id":"1","output_text":"Done"}"#
                case .gemini:
                    #"{"candidates":[{"content":{"role":"model","parts":[{"text":"Done"}]}}]}"#
                }
            return .init(chunks: [streaming ? "data: \(payload)\n\n" : payload])
        }
    }

    private static func withFile(
        named name: String,
        contents: Data?,
        _ body: (URL) async throws -> Void
    ) async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("local-image-files-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent(name)
        try contents?.write(to: url)
        try await body(url)
    }

    private static func respond(_ session: LanguageModelSession, imageAt url: URL, streaming: Bool) async throws {
        let prompt = Prompt {
            "Describe it"
            Attachment(imageURL: url)
        }
        if streaming {
            _ = try await session.streamResponse(to: prompt).collect()
        } else {
            _ = try await session.respond(to: prompt)
        }
    }

    @Test(arguments: Provider.allCases, [false, true])
    func sendsTheDataOfALocalFile(provider: Provider, streaming: Bool) async throws {
        try await Self.withFile(named: "photo.PNG", contents: testImageData) { url in
            let transport = FakeTransport(replies: [provider.reply(streaming: streaming)])
            let session = LanguageModelSession(model: provider.model(transport))
            try await Self.respond(session, imageAt: url, streaming: streaming)

            // JSONSerialization and JSONEncoder can escape a slash.
            let body = String(decoding: transport.bodies[0], as: UTF8.self).replacingOccurrences(of: "\\/", with: "/")
            #expect(!body.contains("file:"))
            #expect(!body.contains(url.deletingLastPathComponent().lastPathComponent))
            let base64 = testImageData.base64EncodedString()
            if provider == .gemini {
                #expect(body.contains("\"image/png\""))
                #expect(body.contains("\"\(base64)\""))
            } else {
                #expect(body.contains("data:image/png;base64,\(base64)"))
            }
        }
    }

    // A URL's scheme has no case.
    @Test(arguments: Provider.allCases)
    func sendsTheDataOfALocalFileWithACapitalizedScheme(provider: Provider) async throws {
        try await Self.withFile(named: "photo.png", contents: testImageData) { url in
            let transport = FakeTransport(replies: [provider.reply(streaming: false)])
            let session = LanguageModelSession(model: provider.model(transport))
            try await Self.respond(session, imageAt: URL(string: "File://\(url.path)")!, streaming: false)

            let body = String(decoding: transport.bodies[0], as: UTF8.self).replacingOccurrences(of: "\\/", with: "/")
            #expect(!body.contains("photo.png"))
            #expect(body.contains(testImageData.base64EncodedString()))
        }
    }

    // Foundation reads the name in `file://photo.jpg` as the host.
    @Test(arguments: Provider.allCases)
    func namesAFileWhoseURLHasNoPath(provider: Provider) async throws {
        let transport = FakeTransport(replies: [provider.reply(streaming: false)])
        let session = LanguageModelSession(model: provider.model(transport))
        let error = try await #require(throws: LocalImageFileError.self) {
            try await Self.respond(session, imageAt: URL(string: "file://photo.jpg")!, streaming: false)
        }
        #expect(error.localizedDescription.contains("The image file photo.jpg can't be read"))
        #expect(transport.bodies.isEmpty)
    }

    @Test(arguments: Provider.allCases, [false, true])
    func throwsBeforeTheRequestForAFileThatCannotBeSent(provider: Provider, streaming: Bool) async throws {
        for (name, contents) in [("missing.png", nil), ("drawing.svg", testImageData)] as [(String, Data?)] {
            try await Self.withFile(named: name, contents: contents) { url in
                let transport = FakeTransport(replies: [provider.reply(streaming: streaming)])
                let session = LanguageModelSession(model: provider.model(transport))

                let error = try await #require(throws: (any Error).self) {
                    try await Self.respond(session, imageAt: url, streaming: streaming)
                }
                #expect(error.localizedDescription.contains(name))
                #expect(transport.bodies.isEmpty)
            }
        }
    }

    @Test(arguments: ["https://eu.api.openai.com/v1/", "https://API.OpenAI.com/v1/", "https://api.openai.com./v1/"])
    func throwsForAFileThatCannotBeSentToAnotherOpenAIAddress(baseURL: String) async throws {
        let transport = FakeTransport(replies: [Provider.responses.reply(streaming: false)])
        let session = LanguageModelSession(
            model: Provider.responses.model(transport, baseURL: URL(string: baseURL)!)
        )
        await #expect(throws: (any Error).self) {
            try await Self.respond(session, imageAt: URL(string: "file:///missing/photo.png")!, streaming: false)
        }
        #expect(transport.bodies.isEmpty)
    }

    private static let localServer = URL(string: "http://localhost:8080/v1/")!

    /// A server can read files of its own, by a path that this process can't read:
    /// llama-server's are relative to its `--media-path`, and vLLM's are under its `--allowed-local-media-path`.
    @Test(arguments: Provider.openAICompatible, [false, true])
    func sendsAnotherServerTheURLOfAFileThatCannotBeSent(provider: Provider, streaming: Bool) async throws {
        func expectUnchanged(_ url: URL) async throws {
            let transport = FakeTransport(replies: [provider.reply(streaming: streaming)])
            let session = LanguageModelSession(model: provider.model(transport, baseURL: Self.localServer))
            try await Self.respond(session, imageAt: url, streaming: streaming)

            let body = String(decoding: transport.bodies[0], as: UTF8.self).replacingOccurrences(of: "\\/", with: "/")
            #expect(body.contains("\"\(url.absoluteString)\""))
        }
        for url in ["file://photo.jpg", "file://photos/house.jpg", "file:///missing/photo.png"] {
            try await expectUnchanged(URL(string: url)!)
        }
        try await Self.withFile(named: "drawing.svg", contents: testImageData) { try await expectUnchanged($0) }
        // Foundation ignores the URL's host, `photos`, and reads the file at the rest of the path.
        try await Self.withFile(named: "photo.png", contents: testImageData) { url in
            try await expectUnchanged(URL(string: "file://photos\(url.path)")!)
        }
    }

    @Test(arguments: Provider.openAICompatible, [false, true])
    func sendsAnotherServerTheDataOfALocalFile(provider: Provider, streaming: Bool) async throws {
        try await Self.withFile(named: "photo.png", contents: testImageData) { url in
            let transport = FakeTransport(replies: [provider.reply(streaming: streaming)])
            let session = LanguageModelSession(model: provider.model(transport, baseURL: Self.localServer))
            try await Self.respond(session, imageAt: url, streaming: streaming)

            let body = String(decoding: transport.bodies[0], as: UTF8.self).replacingOccurrences(of: "\\/", with: "/")
            #expect(body.contains("data:image/png;base64,\(testImageData.base64EncodedString())"))
        }
    }

    /// These requests send a placeholder for a response's image and leave out an instruction's,
    /// so a file that was deleted since doesn't matter.
    @Test(arguments: [Provider.responses, .openResponses], [false, true])
    func doesNotReadAFileThatIsNotSent(provider: Provider, streaming: Bool) async throws {
        let missing = Transcript.Segment.attachment(
            .init(content: .image(.init(imageURL: URL(fileURLWithPath: "/missing/drawing.heic"))))
        )
        let transport = FakeTransport(replies: [provider.reply(streaming: streaming)])
        let session = LanguageModelSession(
            model: provider.model(transport),
            transcript: Transcript(entries: [
                .instructions(.init(segments: [.text(.init(content: "Be brief.")), missing], toolDefinitions: [])),
                .prompt(.init(segments: [.text(.init(content: "Draw a house"))])),
                .response(.init(assetIDs: [], segments: [missing])),
            ])
        )
        if streaming {
            _ = try await session.streamResponse(to: "Thanks").collect()
        } else {
            _ = try await session.respond(to: "Thanks")
        }

        let body = String(decoding: transport.bodies[0], as: UTF8.self)
        #expect(body.contains("<image>"))
        #expect(!body.contains("drawing.heic"))
    }

    @Test(arguments: Provider.allCases)
    func keepsARemoteURL(provider: Provider) async throws {
        let transport = FakeTransport(replies: [provider.reply(streaming: false)])
        let session = LanguageModelSession(model: provider.model(transport))
        try await Self.respond(session, imageAt: testImageURL, streaming: false)

        let body = String(decoding: transport.bodies[0], as: UTF8.self).replacingOccurrences(of: "\\/", with: "/")
        #expect(body.contains(testImageURL.absoluteString))
    }
}
