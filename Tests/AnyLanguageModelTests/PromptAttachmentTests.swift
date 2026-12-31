import Foundation
import Testing

@_spi(Compatibility) @testable import AnyLanguageModel

#if canImport(CoreGraphics) && canImport(ImageIO)
    import CoreGraphics
    import ImageIO
#endif
#if canImport(FoundationModels) && compiler(>=6.4) && !os(tvOS) && !os(watchOS)
    import FoundationModels
#endif

@Suite("Prompt attachments")
struct PromptAttachmentTests {
    private enum SegmentPayload: Equatable {
        case text(String)
        case image(AnyLanguageModel.Transcript.ImageAttachment)
    }

    private let imageURL = URL(fileURLWithPath: "/tmp/attachment-fixture.png")

    private func payloads(
        _ segments: [AnyLanguageModel.Transcript.Segment]
    ) -> [SegmentPayload] {
        segments.compactMap { segment in
            switch segment {
            case .text(let text):
                .text(text.content)
            case .image(let image):
                .image(image.attachment)
            case .structure:
                nil
            }
        }
    }

    private func prompt() -> AnyLanguageModel.Prompt {
        AnyLanguageModel.Prompt {
            "before"
            AnyLanguageModel.Attachment(imageURL: imageURL)
            "after"
        }
    }

    @Test func emptyBuildersKeepOneEmptyTextSegment() throws {
        let built = AnyLanguageModel.Prompt {}
        let array = AnyLanguageModel.Prompt([AnyLanguageModel.Prompt]())

        for prompt in [built, array] {
            let segments = try prompt.makeTranscriptSegments()
            #expect(segments.count == 1)
            guard case .text(let text) = segments[0] else {
                Issue.record("Empty prompt did not retain its text segment")
                continue
            }
            #expect(text.content.isEmpty)
        }
    }

    @Test func buildersAndRepresentablesPreserveOrderedImages() throws {
        let original = prompt()
        struct Representable: AnyLanguageModel.PromptRepresentable {
            let promptRepresentation: AnyLanguageModel.Prompt
        }
        let wrapped = AnyLanguageModel.Prompt(
            Representable(promptRepresentation: original)
        )
        let composed = AnyLanguageModel.Prompt {
            if true {
                wrapped
            }
            for item in [original] {
                item
            }
        }

        let expected = try original.makeTranscriptSegments()
        let wrappedSegments = try wrapped.makeTranscriptSegments()
        #expect(payloads(wrappedSegments) == payloads(expected))
        #expect(Set(wrappedSegments.map(\.id)).isDisjoint(with: expected.map(\.id)))
        let combined = try composed.makeTranscriptSegments()
        #expect(combined.count == 5)
        #expect(Set(combined.map(\.id)).count == combined.count)
        let images: [AnyLanguageModel.Transcript.ImageAttachment] = combined.compactMap {
            if case .image(let value) = $0 {
                return value.attachment
            }
            return nil
        }
        let texts: [String] = combined.compactMap {
            if case .text(let value) = $0 {
                return value.content
            }
            return nil
        }
        #expect(images == [.init(imageURL: imageURL), .init(imageURL: imageURL)])
        #expect(texts == ["before", "after\nbefore", "after"])
        #expect(original.description == "before\n<image>\nafter")
        let repeated = try AnyLanguageModel.Prompt([original, original]).makeTranscriptSegments()
        #expect(payloads(repeated) == payloads(combined))
        #expect(Set(repeated.map(\.id)).count == repeated.count)
        #expect(Set(repeated.map(\.id)).isDisjoint(with: combined.map(\.id)))
    }

    @Test func directSessionPromptsRetainImagesInBothModes() async throws {
        for streaming in [false, true] {
            let session = AnyLanguageModel.LanguageModelSession(model: MockLanguageModel())
            let input = prompt()
            if streaming {
                _ = try await session.streamResponse(to: input).collect()
            } else {
                _ = try await session.respond(to: input)
            }

            let first = try #require(session.transcript.first)
            guard case .prompt(let recorded) = first else {
                Issue.record("Missing prompt")
                return
            }
            #expect(payloads(recorded.segments) == payloads(try input.makeTranscriptSegments()))
        }
    }

    /// The transcript has the caller's segments as they are:
    /// two images with one ID in the first prompt, and the first image again in the second.
    @available(*, deprecated)
    @Test(arguments: [false, true])
    func imageMethodsKeepTheIDsOfTheImages(streaming: Bool) async throws {
        let first = AnyLanguageModel.Transcript.ImageSegment(id: "photo", url: imageURL)
        let second = AnyLanguageModel.Transcript.ImageSegment(
            id: "photo",
            data: testImageData,
            mimeType: "image/png"
        )
        let session = AnyLanguageModel.LanguageModelSession(model: MockLanguageModel())
        if streaming {
            _ = try await session.streamResponse(to: "One", images: [first, second]).collect()
            _ = try await session.streamResponse(to: "Two", image: first).collect()
        } else {
            _ = try await session.respond(to: "One", images: [first, second])
            _ = try await session.respond(to: "Two", image: first)
        }

        let images = session.transcript.compactMap { entry -> [AnyLanguageModel.Transcript.ImageSegment]? in
            guard case .prompt(let prompt) = entry else { return nil }
            return prompt.segments.compactMap { if case .image(let image) = $0 { image } else { nil } }
        }
        #expect(images == [[first, second], [first]])
    }

    /// Only the images identify a prompt without text, so they must be the same, not only their IDs.
    @available(*, deprecated)
    @Test func aPromptOfImagesMatchesOnlyTheSameImages() throws {
        let image = AnyLanguageModel.Transcript.ImageSegment(id: "photo", url: imageURL)
        let other = AnyLanguageModel.Transcript.ImageSegment(id: "photo", data: testImageData, mimeType: "image/png")
        let prompt = AnyLanguageModel.Prompt("", images: [image])

        #expect(prompt.matchesTranscriptOccurrence([.image(image)], occurrenceID: "turn"))
        #expect(!prompt.matchesTranscriptOccurrence([.image(other)], occurrenceID: "turn"))
        #expect(!prompt.matchesTranscriptOccurrence([.text(.init(id: "photo", content: ""))], occurrenceID: "turn"))

        // An earlier prompt with text, or with an attachment, isn't this one.
        let text = AnyLanguageModel.Transcript.TextSegment(id: "turn.0", content: "Hello")
        #expect(!prompt.matchesTranscriptOccurrence([.text(text)], occurrenceID: "turn"))
        let attachment = AnyLanguageModel.Transcript.ImageSegment(id: "turn.0", url: imageURL)
        #expect(!prompt.matchesTranscriptOccurrence([.image(attachment)], occurrenceID: "turn"))
    }

    /// The text identifies the prompt, so a model or a profile can replace the image beside it.
    @Test func aPromptWithTextMatchesAnyImageBesideItsText() throws {
        typealias Segment = AnyLanguageModel.Transcript.Segment
        let prompt = AnyLanguageModel.Prompt {
            "One"
            AnyLanguageModel.Attachment(imageURL: imageURL)
        }
        let text = Segment.text(.init(id: "turn.0", content: "One"))
        let earlierText = Segment.text(.init(id: "earlier.0", content: "One"))
        let other = Segment.attachment(
            .init(id: "photo", content: .image(.init(imageData: testImageData, mimeType: "image/png")))
        )

        #expect(prompt.matchesTranscriptOccurrence([text, other], occurrenceID: "turn"))
        #expect(!prompt.matchesTranscriptOccurrence([earlierText, other], occurrenceID: "turn"))
        #expect(!prompt.matchesTranscriptOccurrence([text, text], occurrenceID: "turn"))
        #expect(!prompt.matchesTranscriptOccurrence([text], occurrenceID: "turn"))

        // Without text, only the ID of the segment identifies an attachment in a prompt.
        let imageOnly = AnyLanguageModel.Prompt { AnyLanguageModel.Attachment(imageURL: imageURL) }
        let own = try imageOnly.makeTranscriptSegments(occurrenceID: "turn")
        #expect(imageOnly.matchesTranscriptOccurrence(own, occurrenceID: "turn"))
        #expect(!imageOnly.matchesTranscriptOccurrence([other], occurrenceID: "turn"))
    }

    @Test func ordinaryToolReturnsOrderedImageSegments() async throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".png")
        try testImageData.write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        let output = AnyLanguageModel.Prompt {
            "before"
            AnyLanguageModel.Attachment(imageURL: url)
            "after"
        }
        let segments = try await ImageTool(output: output).makeOutputSegments(
            from: AnyLanguageModel.GeneratedContent("read")
        )
        #expect(segments.count == 3)
        guard case .text(let before) = segments[0],
            case .image(let image) = segments[1],
            case .text(let after) = segments[2]
        else {
            Issue.record("Tool output lost its ordered image")
            return
        }
        #expect(before.content == "before")
        #expect(after.content == "after")
        #expect(image.attachment == .init(imageData: testImageData, mimeType: "image/png"))
        try FileManager.default.removeItem(at: url)

        let transcript = AnyLanguageModel.Transcript(entries: [
            .toolOutput(.init(id: "image-call", toolName: "image", segments: segments))
        ])
        let encoded = try JSONEncoder().encode(transcript)
        #expect(try JSONDecoder().decode(AnyLanguageModel.Transcript.self, from: encoded) == transcript)
    }

    @Test(arguments: ["pdf", "txt"])
    func ordinaryToolRejectsNonImageFiles(fileExtension: String) async throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            .appendingPathExtension(fileExtension)
        try Data("Not an image".utf8).write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        await #expect(throws: (any Error).self) {
            _ = try await ImageTool(output: AnyLanguageModel.Prompt { AnyLanguageModel.Attachment(imageURL: url) })
                .makeOutputSegments(from: AnyLanguageModel.GeneratedContent("read"))
        }
    }

    @Test func ordinaryToolRetainsRemoteImageURLs() async throws {
        let url = try #require(URL(string: "https://example.com/image.png"))
        let segments = try await ImageTool(
            output: AnyLanguageModel.Prompt {
                AnyLanguageModel.Attachment(imageURL: url)
            }
        ).makeOutputSegments(from: AnyLanguageModel.GeneratedContent("read"))
        guard case .image(let image) = try #require(segments.first) else {
            Issue.record("Missing image")
            return
        }
        #expect(image.attachment == .init(imageURL: url))
    }

    #if canImport(CoreGraphics) && canImport(ImageIO)
        private func image() throws -> CGImage {
            let context = try #require(
                CGContext(
                    data: nil,
                    width: 2,
                    height: 3,
                    bitsPerComponent: 8,
                    bytesPerRow: 8,
                    space: CGColorSpaceCreateDeviceRGB(),
                    bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
                )
            )
            return try #require(context.makeImage())
        }

        @Test func imageEncodingRetainsPixelsAndOrientation() throws {
            let value = try image()
            let input = AnyLanguageModel.Prompt {
                "image note"
                AnyLanguageModel.Attachment(value, orientation: .right)
            }
            let segments = try input.makeTranscriptSegments()
            guard case .image(let segment) = segments.last,
                case .data(let bytes, let mime) = segment.attachment.source
            else {
                Issue.record("No encoded image")
                return
            }
            #expect(mime == "image/png")
            let source = try #require(
                CGImageSourceCreateWithData(bytes as CFData, nil)
            )
            let decoded = try #require(CGImageSourceCreateImageAtIndex(source, 0, nil))
            #expect(decoded.width == value.width)
            #expect(decoded.height == value.height)
            let properties = try #require(
                CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any]
            )
            #expect(
                (properties[kCGImagePropertyOrientation] as? NSNumber)?.uint32Value
                    == CGImagePropertyOrientation.right.rawValue
            )
        }

        #if canImport(FoundationModels) && (!os(tvOS) || compiler(<6.4))
            @available(macOS 26.0, iOS 26.0, watchOS 27.0, tvOS 26.0, visionOS 26.0, *)
            @Test func duplicateSuppressionDoesNotReencodeRecordedAttachments() throws {
                let encoded = try AnyLanguageModel.Prompt {
                    AnyLanguageModel.Attachment(try image(), orientation: .right)
                }.makeTranscriptSegments()
                guard case .image(let image) = try #require(encoded.first),
                    case .data(let data, _) = image.attachment.source
                else {
                    Issue.record("Failed to encode the image fixture")
                    return
                }

                let url = FileManager.default.temporaryDirectory
                    .appending(path: UUID().uuidString)
                    .appendingPathExtension("png")
                try data.write(to: url)
                let prompt = AnyLanguageModel.Prompt {
                    AnyLanguageModel.Attachment(imageURL: url, orientation: .right)
                }
                let occurrenceID = UUID().uuidString
                let segments = try prompt.makeTranscriptSegments(occurrenceID: occurrenceID)
                try FileManager.default.removeItem(at: url)
                let transcript = AnyLanguageModel.Transcript(entries: [
                    .prompt(.init(id: occurrenceID, segments: segments))
                ])

                #expect(
                    AnyLanguageModel.fmTranscriptDroppingDuplicatePrompt(
                        transcript,
                        prompt: prompt
                    ).isEmpty
                )
            }
        #endif
    #endif

    #if canImport(FoundationModels) && (!os(tvOS) || compiler(<6.4))
        @Test func bridgeErrorsDescribeTheirCause() {
            let unavailable = AnyLanguageModel.PromptBridgeError.attachmentsUnavailable
            let nonFileURL = AnyLanguageModel.PromptBridgeError.nonFileImageURL
            #expect(unavailable.localizedDescription.contains("Swift 6.4"))
            #expect(unavailable.localizedDescription.contains("OS 27"))
            #expect(nonFileURL.localizedDescription.contains("local files"))
        }
    #endif

    #if canImport(FoundationModels) && compiler(>=6.4) && !os(tvOS) && !os(watchOS)
        @available(macOS 27, iOS 27, visionOS 27, *)
        @Test func nativeBridgeDescribesRemoteImageURLs() throws {
            let url = try #require(URL(string: "https://example.com/image.png"))
            let input = AnyLanguageModel.Prompt {
                AnyLanguageModel.Attachment(imageURL: url)
            }
            #expect {
                _ = try input.toFoundationModels()
            } throws: { error in
                error.localizedDescription.contains("local files")
            }
        }

        @available(macOS 27, iOS 27, visionOS 27, *)
        @Test func nativeBridgeRetainsAttachment() async throws {
            let input = try AnyLanguageModel.Prompt {
                "before"
                AnyLanguageModel.Attachment(try image(), orientation: .right)
                "after"
            }
            let session = FoundationModels.LanguageModelSession(model: BridgeModel())
            _ = try await session.respond(to: input.toFoundationModels())
            guard case .prompt(let recorded) = try #require(session.transcript.first) else {
                Issue.record("Missing prompt")
                return
            }
            #expect(recorded.segments.count == 3)
            guard case .attachment(let segment) = recorded.segments[1],
                case .image(let image) = segment.content
            else {
                Issue.record("Native bridge lost attachment")
                return
            }
            #expect(image.orientation == .right)
        }

        @available(macOS 27, iOS 27, visionOS 27, *)
        @Test func foundationWrapperDoesNotDuplicatePromptsAndReplaysOrientation() async throws {
            let model = AnyLanguageModel.FoundationLanguageModel(BridgeModel())
            let session = AnyLanguageModel.LanguageModelSession(model: model)
            let input = try AnyLanguageModel.Prompt {
                "before"
                AnyLanguageModel.Attachment(try image(), orientation: .right)
                "after"
            }
            let first = try await session.respond(to: input)
            #expect(first.content == "prompts:1 images:1 right:1")

            let second = try await session.respond(to: "follow-up")
            #expect(second.content == "prompts:2 images:1 right:1")
        }

        /// How a session gives its model the request's instructions.
        enum SessionKind: CaseIterable, Sendable {
            case plain, dynamicInstructions, profile

            func session(model: any AnyLanguageModel.LanguageModel) -> AnyLanguageModel.LanguageModelSession {
                switch self {
                case .plain: AnyLanguageModel.LanguageModelSession(model: model)
                case .dynamicInstructions:
                    AnyLanguageModel.LanguageModelSession(model: model, dynamicInstructions: BriefInstructions())
                case .profile: AnyLanguageModel.LanguageModelSession(profile: BriefProfile(model: model))
                }
            }
        }

        /// The `image:` and `images:` methods, each streaming or not.
        @available(macOS 27, iOS 27, visionOS 27, *)
        @available(*, deprecated)
        @Test(arguments: SessionKind.allCases, [false, true])
        func imageMethodsSendThePromptOnce(kind: SessionKind, streaming: Bool) async throws {
            let url = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString + ".png")
            try testImageData.write(to: url)
            defer { try? FileManager.default.removeItem(at: url) }
            let data = AnyLanguageModel.Transcript.ImageSegment(data: testImageData, mimeType: "image/png")
            let file = AnyLanguageModel.Transcript.ImageSegment(url: url)

            let bridge = BridgeModel()
            let session = kind.session(model: AnyLanguageModel.FoundationLanguageModel(bridge))

            let replies =
                if streaming {
                    [
                        try await session.streamResponse(to: "One", image: data).collect().content,
                        try await session.streamResponse(to: "Two", images: [data, file]).collect().content,
                        try await session.streamResponse(to: "", image: file, generating: String.self)
                            .collect().content,
                        try await session.streamResponse(to: "Four", images: [], generating: String.self)
                            .collect().content,
                    ]
                } else {
                    [
                        try await session.respond(to: "One", image: data).content,
                        try await session.respond(to: "Two", images: [data, file]).content,
                        try await session.respond(to: "", image: file, generating: String.self).content,
                        try await session.respond(to: "Four", images: [], generating: String.self).content,
                    ]
                }

            #expect(
                replies == [
                    "prompts:1 images:1 right:0", "prompts:2 images:3 right:0", "prompts:3 images:4 right:0",
                    "prompts:4 images:4 right:0",
                ]
            )
            #expect(
                bridge.promptTexts.withLock { $0 } == [
                    ["One"], ["One", "Two"], ["One", "Two", ""], ["One", "Two", "", "Four"],
                ]
            )
        }

        /// The images that repeat an ID or a whole segment each go to the model, and each prompt goes once.
        @available(macOS 27, iOS 27, visionOS 27, *)
        @available(*, deprecated)
        @Test(arguments: SessionKind.allCases, [false, true])
        func repeatedImagesDoNotRepeatOrDropAPrompt(kind: SessionKind, streaming: Bool) async throws {
            let image = AnyLanguageModel.Transcript.ImageSegment(
                id: "photo",
                data: testImageData,
                mimeType: "image/png"
            )
            let bridge = BridgeModel()
            let session = kind.session(model: AnyLanguageModel.FoundationLanguageModel(bridge))

            var replies: [String] = []
            // The last two prompts have the same segments and no text.
            for (text, images) in [("One", [image, image]), ("Two", [image]), ("", [image]), ("", [image])] {
                replies.append(
                    streaming
                        ? try await session.streamResponse(to: text, images: images).collect().content
                        : try await session.respond(to: text, images: images).content
                )
            }

            #expect(
                replies == [
                    "prompts:1 images:2 right:0", "prompts:2 images:3 right:0", "prompts:3 images:4 right:0",
                    "prompts:4 images:5 right:0",
                ]
            )
            #expect(bridge.promptTexts.withLock { $0.last } == ["One", "Two", "", ""])
        }

        /// A model can download a web image and give its own prompt to the model that it wraps.
        @available(macOS 27, iOS 27, visionOS 27, *)
        @available(*, deprecated)
        @Test(arguments: SessionKind.allCases, [false, true])
        func aModelThatReplacesTheImageSendsThePromptOnce(kind: SessionKind, streaming: Bool) async throws {
            let file = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString + ".png")
            try testImageData.write(to: file)
            defer { try? FileManager.default.removeItem(at: file) }
            let web = AnyLanguageModel.Transcript.ImageSegment(
                url: try #require(URL(string: "https://example.com/image.png"))
            )
            let bridge = BridgeModel()
            let model = DownloadingModel(base: AnyLanguageModel.FoundationLanguageModel(bridge), file: file)
            let session = kind.session(model: model)

            let reply =
                streaming
                ? try await session.streamResponse(to: "One", image: web).collect().content
                : try await session.respond(to: "One", image: web).content

            #expect(reply == "prompts:1 images:1 right:0")
            #expect(bridge.promptTexts.withLock { $0 } == [["One"]])
        }

        /// How a request gives an image, of 2 by 3 pixels unless it's on the web.
        enum ImageRequest: CaseIterable, Sendable {
            case image, imageWithoutText, webImage, attachment
        }

        /// What a profile writes to the history in place of the prompt.
        enum PromptEdit: CaseIterable, Sendable {
            /// An image of one pixel with the ID of the image.
            case image
            /// That image, and a new text segment.
            case imageAndText
            /// A text segment with the ID of the image.
            case textForImage
        }

        /// The model gets what the profile wrote, and not the image that the profile replaced.
        @available(macOS 27, iOS 27, visionOS 27, *)
        @available(*, deprecated)
        @Test(arguments: ImageRequest.allCases, PromptEdit.allCases)
        func aProfileThatReplacesTheImageSendsOnlyTheReplacement(request: ImageRequest, edit: PromptEdit) async throws {
            let segments = try AnyLanguageModel.Prompt { AnyLanguageModel.Attachment(try image()) }
                .makeTranscriptSegments()
            guard case .image(var original)? = segments.first else {
                Issue.record("The prompt has no image")
                return
            }
            original.id = "photo"
            let web = AnyLanguageModel.Transcript.ImageSegment(
                url: try #require(URL(string: "https://example.com/image.png"))
            )
            let attachment = try AnyLanguageModel.Prompt {
                "One"
                AnyLanguageModel.Attachment(try image())
            }
            var texts = [request == .imageWithoutText ? "" : "One"]
            switch edit {
            case .image: break
            case .imageAndText: texts = [request == .imageWithoutText ? "" : "Edited"]
            case .textForImage: texts[0] += "Removed"
            }

            for (editsInBody, streaming) in [(true, false), (true, true), (false, false), (false, true)] {
                let bridge = BridgeModel()
                let session = AnyLanguageModel.LanguageModelSession(
                    profile: PromptEditingProfile(
                        model: AnyLanguageModel.FoundationLanguageModel(bridge),
                        editsInBody: editsInBody
                    ) { segment in
                        switch (segment.attachment?.id, edit) {
                        case (let id?, .textForImage):
                            .text(.init(id: id, content: "Removed"))
                        case (let id?, _):
                            .attachment(
                                .init(id: id, content: .image(.init(imageData: testImageData, mimeType: "image/png")))
                            )
                        case (nil, .imageAndText):
                            .text(.init(content: "Edited"))
                        case (nil, _):
                            segment
                        }
                    }
                )
                switch (request, streaming) {
                case (.image, false): _ = try await session.respond(to: "One", image: original)
                case (.image, true): _ = try await session.streamResponse(to: "One", image: original).collect()
                case (.imageWithoutText, false): _ = try await session.respond(to: "", image: original)
                case (.imageWithoutText, true):
                    _ = try await session.streamResponse(to: "", image: original).collect()
                case (.webImage, false): _ = try await session.respond(to: "One", image: web)
                case (.webImage, true): _ = try await session.streamResponse(to: "One", image: web).collect()
                case (.attachment, false): _ = try await session.respond(to: attachment)
                case (.attachment, true): _ = try await session.streamResponse(to: attachment).collect()
                }

                #expect(bridge.promptTexts.withLock { $0 } == [texts], "\(editsInBody) \(streaming)")
                #expect(
                    bridge.imageWidths.withLock { $0 } == [edit == .textForImage ? [] : [1]],
                    "\(editsInBody) \(streaming)"
                )
            }
        }

        /// A profile that doesn't change the prompt sends the original image.
        @available(macOS 27, iOS 27, visionOS 27, *)
        @Test func aProfileThatWritesTheSameHistorySendsTheImage() async throws {
            let bridge = BridgeModel()
            let session = AnyLanguageModel.LanguageModelSession(
                profile: PromptEditingProfile(
                    model: AnyLanguageModel.FoundationLanguageModel(bridge),
                    editsInBody: true
                ) { $0 }
            )
            let prompt = try AnyLanguageModel.Prompt {
                "One"
                AnyLanguageModel.Attachment(try image())
            }
            _ = try await session.respond(to: prompt)
            #expect(bridge.promptTexts.withLock { $0 } == [["One"]])
            #expect(bridge.imageWidths.withLock { $0 } == [[2]])
        }

        /// The history can then have an equal prompt of an earlier turn, which isn't the current one.
        @available(macOS 27, iOS 27, visionOS 27, *)
        @available(*, deprecated)
        @Test func aProfileThatRemovesARepeatedPromptKeepsTheEarlierTurn() async throws {
            let image = AnyLanguageModel.Transcript.ImageSegment(
                id: "photo",
                data: testImageData,
                mimeType: "image/png"
            )
            let bridge = BridgeModel()
            let session = AnyLanguageModel.LanguageModelSession(
                profile: AnyLanguageModel.LanguageModelSession.Profile { AnyLanguageModel.Instructions("Be brief.") }
                    .model(AnyLanguageModel.FoundationLanguageModel(bridge))
                    .onPrompt { prompt in
                        guard let properties = SessionPropertyBinding.values, properties.history.count > 1 else {
                            return
                        }
                        properties.history = .init(properties.history.filter { $0.id != prompt.id })
                    }
            )
            _ = try await session.respond(to: "", image: image)
            _ = try await session.respond(to: "", image: image)

            #expect(bridge.entryKinds.withLock { $0 } == [["prompt"], ["prompt", "response", "prompt"]])
        }

        /// The image of the current prompt isn't left out without an error.
        @available(macOS 27, iOS 27, visionOS 27, *)
        @available(*, deprecated)
        @Test(arguments: SessionKind.allCases, [false, true])
        func imageMethodsThrowForAnImageThatFoundationModelsCannotTake(
            kind: SessionKind,
            streaming: Bool
        ) async throws {
            let url = try #require(URL(string: "https://example.com/image.png"))
            let good = AnyLanguageModel.Transcript.ImageSegment(data: testImageData, mimeType: "image/png")
            let web = AnyLanguageModel.Transcript.ImageSegment(url: url)
            let unreadable = AnyLanguageModel.Transcript.ImageSegment(data: Data("text".utf8), mimeType: "image/png")

            for (image, expected) in [
                (web, AnyLanguageModel.PromptBridgeError.nonFileImageURL), (unreadable, .unreadableImage),
            ] {
                let bridge = BridgeModel()
                let session = kind.session(model: AnyLanguageModel.FoundationLanguageModel(bridge))
                await #expect(throws: expected) {
                    if streaming {
                        _ = try await session.streamResponse(to: "One", image: image).collect()
                    } else {
                        _ = try await session.respond(to: "One", image: image)
                    }
                }
                await #expect(throws: expected) {
                    if streaming {
                        _ = try await session.streamResponse(to: "Two", images: [good, image]).collect()
                    } else {
                        _ = try await session.respond(to: "Two", images: [good, image])
                    }
                }
                #expect(bridge.promptTexts.withLock { $0 }.isEmpty)
            }
        }

        @available(macOS 27, iOS 27, visionOS 27, *)
        @Test func nativeToolWrapperRetainsOrdinaryImageOutput() async throws {
            let output = try AnyLanguageModel.Prompt {
                "tool note"
                AnyLanguageModel.Attachment(try image(), orientation: .right)
            }
            let tools: [any AnyLanguageModel.Tool] = [ImageTool(output: output)]
            let session = FoundationModels.LanguageModelSession(
                model: BridgeModel(callsTools: true),
                tools: tools.toFoundationModels()
            )
            _ = try await session.respond(to: "read image")
            let recorded = try #require(
                session.transcript.compactMap { entry -> FoundationModels.Transcript.ToolOutput? in
                    guard case .toolOutput(let output) = entry else { return nil }
                    return output
                }.first
            )
            #expect(recorded.id == "image-call")
            #expect(recorded.segments.count == 2)
            guard case .attachment(let segment) = recorded.segments[1],
                case .image(let image) = segment.content
            else {
                Issue.record("Native Tool wrapper flattened image output")
                return
            }
            #expect(image.orientation == .right)
        }

        @available(macOS 27, iOS 27, visionOS 27, *)
        private struct BridgeModel: FoundationModels.LanguageModel {
            typealias Executor = BridgeExecutor
            var callsTools = false
            /// The text of each prompt in each request.
            let promptTexts = Locked<[[String]]>([])
            /// The width of each image in each request's prompts.
            let imageWidths = Locked<[[Int]]>([])
            /// The kinds of each request's entries, without its instructions.
            let entryKinds = Locked<[[String]]>([])
            var capabilities: FoundationModels.LanguageModelCapabilities {
                .init([.vision, .toolCalling])
            }
            var executorConfiguration: String {
                "bridge-fixture"
            }
        }

        @available(macOS 27, iOS 27, visionOS 27, *)
        private struct BridgeExecutor: FoundationModels.LanguageModelExecutor {
            init(configuration: String) {}

            func respond(
                to request: FoundationModels.LanguageModelExecutorGenerationRequest,
                model: BridgeModel,
                streamingInto channel: FoundationModels.LanguageModelExecutorGenerationChannel
            ) async throws {
                if model.callsTools,
                    !request.transcript.contains(where: {
                        if case .toolOutput = $0 { return true }
                        return false
                    })
                {
                    await channel.send(
                        .toolCalls(
                            action: .toolCall(
                                id: "image-call",
                                name: "image",
                                action: .appendArguments(#""read""#, tokenCount: 1)
                            )
                        )
                    )
                    return
                }
                if model.callsTools {
                    await channel.send(.response(action: .appendText("OK", tokenCount: 1)))
                    return
                }
                let prompts = request.transcript.compactMap { entry -> FoundationModels.Transcript.Prompt? in
                    guard case .prompt(let prompt) = entry else { return nil }
                    return prompt
                }
                let texts = prompts.map { prompt in
                    prompt.segments.compactMap { if case .text(let text) = $0 { text.content } else { nil } }.joined()
                }
                model.promptTexts.withLock { $0.append(texts) }
                let images = prompts.flatMap { prompt in
                    prompt.segments.compactMap {
                        segment -> FoundationModels.Transcript.ImageAttachment? in
                        guard case .attachment(let attachment) = segment,
                            case .image(let image) = attachment.content
                        else { return nil }
                        return image
                    }
                }
                model.imageWidths.withLock { $0.append(images.map(\.cgImage.width)) }
                let kinds = request.transcript.compactMap { entry -> String? in
                    switch entry {
                    case .instructions: nil
                    case .prompt: "prompt"
                    case .response: "response"
                    default: "other"
                    }
                }
                model.entryKinds.withLock { $0.append(kinds) }
                let right = images.count { $0.orientation == .right }
                await channel.send(
                    .response(
                        action: .appendText(
                            "prompts:\(prompts.count) images:\(images.count) right:\(right)",
                            tokenCount: 1
                        )
                    )
                )
            }
        }
    #endif
}

private struct BriefInstructions: AnyLanguageModel.DynamicInstructions {
    var body: some AnyLanguageModel.DynamicInstructions {
        AnyLanguageModel.Instructions("Be brief.")
    }
}

private struct BriefProfile: AnyLanguageModel.LanguageModelSession.DynamicProfile {
    let model: any AnyLanguageModel.LanguageModel

    var body: some AnyLanguageModel.LanguageModelSession.DynamicProfile {
        AnyLanguageModel.LanguageModelSession.Profile { AnyLanguageModel.Instructions("Be brief.") }
            .model(model)
    }
}

/// Replaces the segments of each prompt in the session's history, from its body or when a prompt arrives.
private struct PromptEditingProfile: AnyLanguageModel.LanguageModelSession.DynamicProfile {
    let model: any AnyLanguageModel.LanguageModel
    let editsInBody: Bool
    let replacement: @Sendable (AnyLanguageModel.Transcript.Segment) -> AnyLanguageModel.Transcript.Segment

    var body: some AnyLanguageModel.LanguageModelSession.DynamicProfile {
        let _ = editsInBody ? editHistory() : ()
        AnyLanguageModel.LanguageModelSession.Profile { AnyLanguageModel.Instructions("Be brief.") }
            .model(model)
            .onPrompt { _ in
                if !editsInBody { editHistory() }
            }
    }

    private func editHistory() {
        guard let properties = SessionPropertyBinding.values else { return }
        properties.history = AnyLanguageModel.Transcript.HistoryView(
            properties.history.map { entry in
                guard case .prompt(var prompt) = entry else { return entry }
                prompt.segments = prompt.segments.map(replacement)
                return .prompt(prompt)
            }
        )
    }
}

/// Gives the model that it wraps a prompt with a local file in place of the image.
private struct DownloadingModel: AnyLanguageModel.LanguageModel {
    typealias UnavailableReason = Never

    let base: any AnyLanguageModel.LanguageModel
    let file: URL

    var availability: AnyLanguageModel.Availability<Never> { .available }

    private var prompt: AnyLanguageModel.Prompt {
        AnyLanguageModel.Prompt {
            "One"
            AnyLanguageModel.Attachment(imageURL: file)
        }
    }

    func respond<Content: AnyLanguageModel.Generable>(
        within session: AnyLanguageModel.LanguageModelSession,
        to _: AnyLanguageModel.Prompt,
        generating type: Content.Type,
        includeSchemaInPrompt: Bool,
        options: AnyLanguageModel.GenerationOptions
    ) async throws -> AnyLanguageModel.LanguageModelSession.Response<Content> {
        try await base.respond(
            within: session,
            to: prompt,
            generating: type,
            includeSchemaInPrompt: includeSchemaInPrompt,
            options: options
        )
    }

    func streamResponse<Content: AnyLanguageModel.Generable>(
        within session: AnyLanguageModel.LanguageModelSession,
        to _: AnyLanguageModel.Prompt,
        generating type: Content.Type,
        includeSchemaInPrompt: Bool,
        options: AnyLanguageModel.GenerationOptions
    ) -> sending AnyLanguageModel.LanguageModelSession.ResponseStream<Content> {
        base.streamResponse(
            within: session,
            to: prompt,
            generating: type,
            includeSchemaInPrompt: includeSchemaInPrompt,
            options: options
        )
    }
}

private struct ImageTool: AnyLanguageModel.Tool {
    let name = "image"
    let description = "Return an image"
    let output: AnyLanguageModel.Prompt

    var parameters: AnyLanguageModel.GenerationSchema {
        String.generationSchema
    }

    func call(arguments: String) async throws -> AnyLanguageModel.Prompt {
        output
    }
}
