import Foundation

extension Transcript {
    /// A segment containing an attachment, such as an image.
    ///
    /// Add one to a transcript entry with ``Segment/attachment(_:)``,
    /// and read it back with ``Segment/attachment``.
    ///
    /// - Note: This API follows the Foundation Models 27 `Transcript.AttachmentSegment` API, without its label.
    public struct AttachmentSegment: Sendable, Identifiable, Equatable {
        /// The stable identity of the entity associated with this instance.
        public var id: String

        /// The content of the attachment.
        public var content: Attachment

        /// Creates an attachment segment.
        ///
        /// - Parameters:
        ///   - id: A unique identifier for this segment. Defaults to a generated UUID.
        ///   - content: The content of the attachment.
        public init(id: String = UUID().uuidString, content: Attachment) {
            self.id = id
            self.content = content
        }
    }

    /// The content of an attachment segment.
    ///
    /// Add `@unknown default` to a `switch` over this type,
    /// because a minor version can add a kind of attachment.
    ///
    /// - Note: This API follows the Foundation Models 27 `Transcript.Attachment` API.
    @nonexhaustive
    public enum Attachment: Sendable, Equatable {
        /// An image.
        case image(ImageAttachment)
    }

    /// An image in a transcript, which is either encoded bytes with their MIME type or a URL.
    ///
    /// The image stays as you give it:
    /// the transcript keeps the same bytes, and creating an attachment doesn't load its URL.
    ///
    /// - Note: This API follows the Foundation Models 27 `Transcript.ImageAttachment` API.
    ///   ``init(imageData:mimeType:)``, ``data``, and ``mimeType`` are exclusive to AnyLanguageModel.
    ///   It doesn't have Apple's `cgImage`, `ciImage`, `orientation`, and `pixelBuffer(resolution:pixelFormat:)`,
    ///   its initializers for platform images, or `init(imageURL:orientation:)`.
    public struct ImageAttachment: Sendable, Equatable {
        enum Source: Sendable, Equatable {
            case data(Data, mimeType: String)
            case url(URL)
        }

        let source: Source

        /// Creates an attachment for the image at a URL, which can be on the web or a local file.
        ///
        /// - Parameter imageURL: A URL that references an image.
        public init(imageURL: URL) {
            source = .url(imageURL)
        }

        /// Creates an attachment from an encoded image, such as the contents of a JPEG file.
        ///
        /// To attach a platform image, encode it first,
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
            source = .data(imageData, mimeType: mimeType)
        }

        /// The URL of the image, or `nil` if the attachment has the image's bytes.
        public var url: URL? {
            if case .url(let url) = source { url } else { nil }
        }

        /// The encoded bytes of the image, or `nil` if the attachment has a URL.
        ///
        /// Reading this property doesn't load the image at a URL.
        ///
        /// - Note: This API is exclusive to AnyLanguageModel
        ///   and using it means your code is no longer drop-in compatible
        ///   with the Foundation Models framework.
        public var data: Data? {
            if case .data(let data, _) = source { data } else { nil }
        }

        /// The MIME type of ``data``, such as `image/jpeg`, or `nil` if the attachment has a URL.
        ///
        /// - Note: This API is exclusive to AnyLanguageModel
        ///   and using it means your code is no longer drop-in compatible
        ///   with the Foundation Models framework.
        public var mimeType: String? {
            if case .data(_, let mimeType) = source { mimeType } else { nil }
        }
    }
}

extension Transcript.Segment {
    /// Creates a segment containing an attachment.
    ///
    /// ```swift
    /// let segment = Transcript.Segment.attachment(.init(content: .image(.init(imageURL: url))))
    /// ```
    ///
    /// - Note: This API follows the Foundation Models 27 `Transcript.Segment.attachment` case.
    ///   It is a function because a new case would stop existing `switch` statements from compiling.
    ///   AnyLanguageModel 2.0 replaces it with the case.
    ///   Until then, read an attachment with the ``attachment`` property.
    public static func attachment(_ attachment: Transcript.AttachmentSegment) -> Transcript.Segment {
        switch attachment.content {
        case .image(let image): withImage(image, id: attachment.id)
        }
    }

    /// The attachment that this segment contains, or `nil` if it contains text or structured content.
    ///
    /// In a `switch` over a segment, read this property in the `default` branch.
    /// That code also compiles with AnyLanguageModel 2.0,
    /// where you can match the `attachment` case instead.
    ///
    /// ```swift
    /// switch segment {
    /// case .text(let text):
    ///     send(text.content)
    /// case .structure(let structure):
    ///     send(structure.content.jsonString)
    /// default:
    ///     if case .image(let image)? = segment.attachment?.content {
    ///         send(image)
    ///     }
    /// }
    /// ```
    ///
    /// - Note: This API is exclusive to AnyLanguageModel
    ///   and using it means your code is no longer drop-in compatible
    ///   with the Foundation Models framework.
    public var attachment: Transcript.AttachmentSegment? {
        guard case .image(let segment) = self else { return nil }
        return .init(id: segment.id, content: .image(segment.attachment))
    }
}

extension Transcript.AttachmentSegment: CustomStringConvertible {
    public var description: String {
        switch content {
        case .image: "<image>"
        }
    }
}

// MARK: - Deprecated Image Types

/// Creates the deprecated image case of a segment for the attachment that replaces it.
///
/// Swift warns wherever code creates a deprecated enum case,
/// except in a deprecated declaration.
/// A segment still stores an image as that case,
/// so it calls a deprecated witness through this protocol's requirement,
/// which Swift doesn't report.
private protocol DeprecatedImageSegments {
    /// Returns a segment with the deprecated image case.
    static func deprecatedImage(_ image: Transcript.ImageAttachment, id: String) -> Self
}

extension DeprecatedImageSegments {
    /// Returns a segment with the deprecated image case, without a deprecation warning.
    static func withImage(_ image: Transcript.ImageAttachment, id: String) -> Self {
        deprecatedImage(image, id: id)
    }
}

extension Transcript.Segment: DeprecatedImageSegments {
    @available(*, deprecated)
    fileprivate static func deprecatedImage(_ image: Transcript.ImageAttachment, id: String) -> Self {
        .image(.init(id: id, attachment: image))
    }
}
