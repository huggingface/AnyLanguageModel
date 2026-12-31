import Foundation

#if canImport(CoreGraphics) && canImport(ImageIO)
    import CoreGraphics
    import ImageIO
#endif

/// A typed prompt attachment, following Foundation Models 27's image surface.
///
/// AnyLanguageModel records an image attachment in the transcript
/// as a ``Transcript/AttachmentSegment``.
public struct Attachment<Content> {
    let content: Content
}

/// Image content retained until a prompt is lowered into the compatibility transcript.
public struct ImageAttachmentContent: Sendable, Equatable {
    enum Source: Sendable {
        case url(URL, orientation: UInt32?)
        /// An image's bytes, which go to the transcript as they are.
        case data(Data, mimeType: String)
        #if canImport(CoreGraphics) && canImport(ImageIO)
            case image(CGImage, orientation: CGImagePropertyOrientation?)
        #endif
    }

    let source: Source

    init(source: Source) {
        self.source = source
    }

    init(_ image: Transcript.ImageAttachment) {
        switch image.source {
        case .url(let url): source = .url(url, orientation: nil)
        case .data(let data, let mimeType): source = .data(data, mimeType: mimeType)
        }
    }

    public static func == (lhs: Self, rhs: Self) -> Bool {
        switch (lhs.source, rhs.source) {
        case (.url(let a, let ao), .url(let b, let bo)):
            return a == b && ao == bo
        case (.data(let a, let aType), .data(let b, let bType)):
            return a == b && aType == bType
        #if canImport(CoreGraphics) && canImport(ImageIO)
            case (.image(let a, let ao), .image(let b, let bo)):
                return a === b && ao == bo
        #endif
        default:
            return false
        }
    }

    #if canImport(CoreGraphics) && canImport(ImageIO)
        private static func makeImageSource(url: URL) -> CGImageSource? {
            guard WebImage.isWebURL(url) else { return CGImageSourceCreateWithURL(url as CFURL, nil) }
            return WebImage.dataBlocking(at: url).flatMap { CGImageSourceCreateWithData($0 as CFData, nil) }
        }
    #endif

    /// The image as the transcript records it.
    ///
    /// This loads the image at a URL only to apply an orientation, which the transcript can't record.
    func makeAttachment() throws -> Transcript.ImageAttachment {
        switch source {
        case .url(let url, let orientation):
            #if canImport(CoreGraphics) && canImport(ImageIO)
                if let orientation {
                    guard let source = Self.makeImageSource(url: url),
                        let image = CGImageSourceCreateImageAtIndex(source, 0, nil)
                    else {
                        throw Self.encodingError
                    }
                    return try Self(
                        source: .image(
                            image,
                            orientation: CGImagePropertyOrientation(rawValue: orientation)
                        )
                    ).makeAttachment()
                }
            #endif
            return .init(imageURL: url)
        #if canImport(CoreGraphics) && canImport(ImageIO)
            case .image(let image, let orientation):
                let bytes = NSMutableData()
                guard
                    let destination = CGImageDestinationCreateWithData(
                        bytes,
                        "public.png" as CFString,
                        1,
                        nil
                    )
                else {
                    throw Self.encodingError
                }
                var properties: [CFString: Any] = [:]
                if let orientation {
                    properties[kCGImagePropertyOrientation] = orientation.rawValue
                }
                CGImageDestinationAddImage(destination, image, properties as CFDictionary)
                guard CGImageDestinationFinalize(destination) else {
                    throw Self.encodingError
                }
                return .init(imageData: bytes as Data, mimeType: "image/png")
        #endif
        case .data(let data, let mimeType):
            return .init(imageData: data, mimeType: mimeType)
        }
    }
}

extension Attachment where Content == ImageAttachmentContent {
    #if canImport(CoreGraphics) && canImport(ImageIO)
        public init(_ image: CGImage, orientation: CGImagePropertyOrientation? = nil) {
            content = .init(source: .image(image, orientation: orientation))
        }

        /// Creates an attachment for the image at a URL.
        ///
        /// If AnyLanguageModel loads an image from the web itself,
        /// for example to apply `orientation` or for an MLX model,
        /// it doesn't store the image or its URL in a URL cache.
        public init(imageURL: URL, orientation: CGImagePropertyOrientation? = nil) {
            // Preserve the URL itself; its bytes are not read merely by constructing a prompt.
            content = .init(source: .url(imageURL, orientation: orientation?.rawValue))
        }
    #else
        public init(imageURL: URL) {
            content = .init(source: .url(imageURL, orientation: nil))
        }
    #endif

    /// Creates an attachment from an encoded image, such as the contents of a JPEG file.
    ///
    /// A model on a server gets the bytes as they are,
    /// but an attachment made from a `CGImage` is encoded as PNG.
    /// To choose the encoding of a platform image, encode it first,
    /// for example with the `jpegData(compressionQuality:)` method of `UIImage`.
    ///
    /// - Parameters:
    ///   - imageData: The encoded image bytes.
    ///   - mimeType: The MIME type of the bytes, such as `image/jpeg`.
    ///
    /// - Note: This API is exclusive to AnyLanguageModel
    ///   and using it means your code is no longer drop-in compatible
    ///   with the Foundation Models framework.
    public init(imageData: Data, mimeType: String) {
        content = .init(source: .data(imageData, mimeType: mimeType))
    }
}

extension Attachment: PromptRepresentable where Content == ImageAttachmentContent {
    public var promptRepresentation: Prompt {
        Prompt(components: [.image(id: nil, content: content)])
    }
}

#if canImport(CoreGraphics) && canImport(ImageIO)
    // MARK: - Deprecated Image Encoding Error

    /// Creates the deprecated error for an image that can't be encoded.
    ///
    /// Code can catch this error for a prompt until AnyLanguageModel 2.0.
    /// As for a segment's deprecated image case,
    /// a deprecated witness creates it, so that Swift doesn't warn.
    private protocol DeprecatedImageEncodingErrors {
        static func deprecatedEncodingError() -> any Error
    }

    extension DeprecatedImageEncodingErrors {
        static var encodingError: any Error { deprecatedEncodingError() }
    }

    extension ImageAttachmentContent: DeprecatedImageEncodingErrors {
        @available(*, deprecated)
        fileprivate static func deprecatedEncodingError() -> any Error {
            Transcript.ImageEncodingError.imageConversionFailed
        }
    }
#endif
