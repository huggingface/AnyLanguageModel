import Foundation
import Testing

@testable import AnyLanguageModel

#if canImport(CoreGraphics) && canImport(ImageIO)
    import CoreGraphics
    import ImageIO
#endif
#if canImport(UIKit)
    import UIKit
#elseif canImport(AppKit)
    import AppKit
#endif
#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

/// Code written for 1.0 still builds, and the code each deprecation's fix-it turns it into builds
/// too: a fix-it that doesn't compile leaves its user with an error instead of a warning.
@Suite("Migrating from 1.0")
struct MigrationTests {
    private static let url = URL(string: "http://localhost:1")!

    /// As 1.0 wrote it, with a session.
    @available(*, deprecated)
    @Test func codeWrittenFor1_0Builds() {
        let session: HTTPSession = makeDefaultSession()
        _ = OllamaLanguageModel(baseURL: Self.url, model: "m", session: session)
        _ = OpenAILanguageModel(baseURL: Self.url, apiKey: "k", model: "m", session: session)
        _ = AnthropicLanguageModel(baseURL: Self.url, apiKey: "k", model: "m", session: session)
        _ = GeminiLanguageModel(baseURL: Self.url, apiKey: "k", model: "m", session: session)
        _ = OpenResponsesLanguageModel(baseURL: Self.url, apiKey: "k", model: "m", session: session)
    }

    /// As each `renamed:` fix-it rewrites it: the session given as the transport.
    @available(*, deprecated)
    @Test func codeTheFixItsWriteBuilds() {
        let session: HTTPSession = makeDefaultSession()
        _ = OllamaLanguageModel(baseURL: Self.url, model: "m", transport: session)
        _ = OpenAILanguageModel(baseURL: Self.url, apiKey: "k", model: "m", transport: session)
        _ = AnthropicLanguageModel(baseURL: Self.url, apiKey: "k", model: "m", transport: session)
        _ = GeminiLanguageModel(baseURL: Self.url, apiKey: "k", model: "m", transport: session)
        _ = OpenResponsesLanguageModel(baseURL: Self.url, apiKey: "k", model: "m", transport: session)
    }

    /// As the deprecation of `makeDefaultSession()` says to write it.
    @Test func theDefaultTransportBuilds() {
        let transport: any HTTPTransport = makeDefaultTransport()
        _ = OllamaLanguageModel(baseURL: Self.url, model: "m", transport: transport)
    }
}

/// Code that uses image segments still builds and gives the same values as the attachments that replace them.
@Suite("Migrating from image segments")
struct ImageSegmentMigrationTests {
    private static let url = URL(string: "https://example.com/a.png")!

    /// As written before attachments.
    @available(*, deprecated)
    @Test func imageSegmentsEqualAttachments() throws {
        let data = Transcript.ImageAttachment(imageData: testImageData, mimeType: "image/png")
        let linked = Transcript.ImageAttachment(imageURL: Self.url)
        let pairs: [(old: Transcript.ImageSegment, new: Transcript.ImageAttachment)] = [
            (.init(id: "i", data: testImageData, mimeType: "image/png"), data),
            (.init(id: "i", source: .data(testImageData, mimeType: "image/png")), data),
            (.init(id: "i", url: Self.url), linked),
            (.init(id: "i", source: .url(Self.url)), linked),
        ]
        for (old, new) in pairs {
            let segment = Transcript.Segment.attachment(.init(id: "i", content: .image(new)))
            #expect(Transcript.Segment.image(old) == segment)
            guard case .image(let image) = segment else {
                Issue.record("An attachment doesn't match the image case")
                return
            }
            #expect(image.source == old.source)
            switch image.source {
            case .data(let data, let mimeType):
                #expect(new.data == data)
                #expect(new.mimeType == mimeType)
            case .url(let url):
                #expect(new.url == url)
            }
            #expect(try JSONDecoder().decode(Transcript.ImageSegment.self, from: JSONEncoder().encode(old)) == old)
        }
    }

    /// As a language model outside this package reads a segment in 1.x and in 2.0.
    @Test func attachmentsAreReadInTheDefaultBranch() {
        func read(_ segment: Transcript.Segment) -> String {
            switch segment {
            case .text(let text): return text.content
            case .structure(let structure): return structure.content.jsonString
            default:
                guard case .image(let image)? = segment.attachment?.content else { return "" }
                if let url = image.url { return url.absoluteString }
                return "\(image.mimeType ?? "") \(image.data?.count ?? 0)"
            }
        }
        #expect(read(.attachment(.init(content: .image(.init(imageURL: Self.url))))) == Self.url.absoluteString)
        #expect(
            read(.attachment(.init(content: .image(.init(imageData: Data([1, 2]), mimeType: "image/jpeg")))))
                == "image/jpeg 2"
        )
    }

    #if canImport(CoreGraphics) && canImport(ImageIO)
        private func image() throws -> CGImage {
            let source = try #require(CGImageSourceCreateWithData(testImageData as CFData, nil))
            return try #require(CGImageSourceCreateImageAtIndex(source, 0, nil))
        }

        /// As the deprecation of each initializer with a format says to write it.
        @available(*, deprecated)
        @Test func platformImagesKeepTheirEncoding() throws {
            let image = try image()

            let bytes = NSMutableData()
            let destination = try #require(
                CGImageDestinationCreateWithData(bytes, "public.jpeg" as CFString, 1, nil)
            )
            let quality = [kCGImageDestinationLossyCompressionQuality: 0.9]
            CGImageDestinationAddImage(destination, image, quality as CFDictionary)
            try #require(CGImageDestinationFinalize(destination))
            let new = Transcript.ImageAttachment(imageData: bytes as Data, mimeType: "image/jpeg")
            #expect(try Transcript.ImageSegment(image: image).attachment == new)

            #if canImport(UIKit)
                let platformImage = UIImage(cgImage: image)
                let data = try #require(platformImage.jpegData(compressionQuality: 0.9))
            #elseif canImport(AppKit)
                let platformImage = NSImage(cgImage: image, size: .zero)
                let bitmap = try #require(platformImage.tiffRepresentation.flatMap(NSBitmapImageRep.init(data:)))
                let data = try #require(bitmap.representation(using: .jpeg, properties: [.compressionFactor: 0.9]))
            #endif
            #expect(
                try Transcript.ImageSegment(image: platformImage).attachment
                    == .init(imageData: data, mimeType: "image/jpeg")
            )
        }
    #endif
}
