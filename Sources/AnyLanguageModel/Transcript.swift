import Foundation

/// A type that represents a conversation history between a user and a language model.
///
/// - Note: Foundation Models makes only `Transcript` and `GenerationSchema` `Codable`.
///   The `Codable` conformances of the nested transcript types,
///   such as ``Transcript/Entry`` and ``Transcript/Segment``,
///   are exclusive to AnyLanguageModel,
///   and using them means your code is no longer drop-in compatible
///   with the Foundation Models framework.
public struct Transcript: Sendable, Equatable, Codable {
    private var entries: [Entry]

    /// Creates a transcript.
    ///
    /// - Parameters:
    ///   - entries: An array of entries to seed the transcript.
    public init(entries: some Sequence<Entry> = []) {
        self.entries = Array(entries)
    }

    /// Appends a single entry to the transcript.
    mutating func append(_ entry: Entry) {
        entries.append(entry)
    }

    /// Appends multiple entries to the transcript.
    mutating func append<S>(contentsOf newEntries: S) where S: Sequence, S.Element == Entry {
        entries.append(contentsOf: newEntries)
    }

    /// An entry in a transcript.
    ///
    /// Add `@unknown default` to a `switch` over this type.
    /// AnyLanguageModel 2.0 requires it, as Foundation Models does.
    @nonexhaustive(warn)
    public enum Entry: Sendable, Identifiable, Equatable, Codable {
        /// Instructions, typically provided by you, the developer.
        case instructions(Instructions)

        /// A prompt, typically sourced from an end user.
        case prompt(Prompt)

        /// A tool call containing a tool name and the arguments to invoke it with.
        case toolCalls(ToolCalls)

        /// An tool output provided back to the model.
        case toolOutput(ToolOutput)

        /// Provider reasoning, separate from the person-facing response.
        ///
        /// - Note: This API is exclusive to AnyLanguageModel on OS 26.
        ///   It follows the Foundation Models 27 `Transcript.Entry.reasoning` API,
        ///   so code that uses it ports to Foundation Models on OS 27.
        case reasoning(Reasoning)

        /// A response from the model.
        case response(Response)

        /// The stable identity of the entity associated with this instance.
        public var id: String {
            switch self {
            case .instructions(let instructions):
                return instructions.id
            case .prompt(let prompt):
                return prompt.id
            case .toolCalls(let toolCalls):
                return toolCalls.id
            case .toolOutput(let toolOutput):
                return toolOutput.id
            case .reasoning(let reasoning):
                return reasoning.id
            case .response(let response):
                return response.id
            }
        }
    }

    /// The types of segments that may be included in a transcript entry.
    ///
    /// Add a `default` branch to a `switch` over this type,
    /// and read ``attachment`` there.
    /// AnyLanguageModel 2.0 requires it, as Foundation Models does.
    @nonexhaustive(warn)
    public enum Segment: Sendable, Identifiable, Equatable, Codable {
        /// A segment containing text.
        case text(TextSegment)

        /// A segment containing structured content.
        case structure(StructuredSegment)

        /// A segment containing an image.
        ///
        /// Create one with ``attachment(_:)``, and read it with ``attachment``.
        ///
        /// Swift warns where code creates this case, but not where a pattern matches it.
        /// Before you move to AnyLanguageModel 2.0, search your code for `.image` patterns,
        /// and read ``attachment`` in the `default` branch instead.
        ///
        /// - Note: This API is exclusive to AnyLanguageModel.
        ///   AnyLanguageModel 2.0 replaces it with the `attachment` case of Foundation Models 27.
        @available(*, deprecated, message: "Use attachment(_:) to create the segment.")
        case image(ImageSegment)

        /// The stable identity of the entity associated with this instance.
        public var id: String {
            switch self {
            case .text(let textSegment):
                return textSegment.id
            case .structure(let structuredSegment):
                return structuredSegment.id
            case .image(let imageSegment):
                return imageSegment.id
            }
        }
    }

    /// A segment containing text.
    public struct TextSegment: Sendable, Identifiable, Equatable, Codable {
        /// The stable identity of the entity associated with this instance.
        public var id: String

        public var content: String

        public init(id: String = UUID().uuidString, content: String) {
            self.id = id
            self.content = content
        }
    }

    /// A segment containing structured content.
    public struct StructuredSegment: Sendable, Identifiable, Equatable, Codable {
        /// The stable identity of the entity associated with this instance.
        public var id: String

        /// A source that be used to understand which type content represents.
        public var source: String

        /// The content of the segment.
        public var content: GeneratedContent

        public init(id: String = UUID().uuidString, source: String, content: GeneratedContent) {
            self.id = id
            self.source = source
            self.content = content
        }
    }

    /// A segment that represents an image for multi‑modal prompts and outputs.
    ///
    /// - Note: This API is exclusive to AnyLanguageModel.
    ///   AnyLanguageModel 2.0 replaces it with ``AttachmentSegment``,
    ///   which follows Foundation Models 27.
    @available(*, deprecated, message: "Use Transcript.AttachmentSegment with a Transcript.ImageAttachment.")
    public struct ImageSegment: Sendable, Identifiable, Equatable, Codable {
        /// The stable identity of the entity associated with this instance.
        public var id: String

        /// The image, in the form that replaces this segment.
        let attachment: ImageAttachment

        /// The source of the image data.
        ///
        /// Read the `attachment` property of the ``Transcript/Segment`` instead,
        /// in the `default` branch of a `switch`.
        @available(
            *,
            deprecated,
            message:
                "Read the attachment property of the Transcript.Segment instead, in the default branch of a switch."
        )
        public var source: Source {
            switch attachment.source {
            case .data(let data, let mimeType): .data(data, mimeType: mimeType)
            case .url(let url): .url(url)
            }
        }

        /// The origin of an image's content.
        ///
        /// - Note: This API is exclusive to AnyLanguageModel.
        ///   AnyLanguageModel 2.0 removes it.
        ///   Use the properties of ``ImageAttachment``.
        @available(*, deprecated, message: "Use Transcript.ImageAttachment.")
        public enum Source: Sendable, Equatable, Codable {
            /// Image bytes and their MIME type (for example, `image/jpeg`).
            case data(Data, mimeType: String)
            /// A URL that references an image.
            case url(URL)

            private enum CodingKeys: String, CodingKey { case kind, data, mimeType, url }

            public init(from decoder: Decoder) throws {
                let container = try decoder.container(keyedBy: CodingKeys.self)
                let kind = try container.decode(String.self, forKey: .kind)
                switch kind {
                case "data":
                    let data = try container.decode(Data.self, forKey: .data)
                    let mimeType = try container.decode(String.self, forKey: .mimeType)
                    self = .data(data, mimeType: mimeType)
                case "url":
                    let url = try container.decode(URL.self, forKey: .url)
                    self = .url(url)
                default:
                    throw DecodingError.dataCorrupted(
                        .init(codingPath: [CodingKeys.kind], debugDescription: "Unknown image source kind: \(kind)")
                    )
                }
            }

            public func encode(to encoder: Encoder) throws {
                var container = encoder.container(keyedBy: CodingKeys.self)
                switch self {
                case .data(let data, let mimeType):
                    try container.encode("data", forKey: .kind)
                    try container.encode(data, forKey: .data)
                    try container.encode(mimeType, forKey: .mimeType)
                case .url(let url):
                    try container.encode("url", forKey: .kind)
                    try container.encode(url, forKey: .url)
                }
            }
        }

        /// Creates an image segment from a source.
        ///
        /// - Parameters:
        ///   - id: A unique identifier for this segment. Defaults to a generated UUID.
        ///   - source: The image source.
        @available(*, deprecated, message: "Use Transcript.AttachmentSegment with a Transcript.ImageAttachment.")
        public init(id: String = UUID().uuidString, source: Source) {
            switch source {
            case .data(let data, let mimeType):
                self.init(id: id, attachment: ImageAttachment(imageData: data, mimeType: mimeType))
            case .url(let url):
                self.init(id: id, attachment: ImageAttachment(imageURL: url))
            }
        }

        /// Creates an image segment from raw bytes.
        ///
        /// - Parameters:
        ///   - id: A unique identifier for this segment. Defaults to a generated UUID.
        ///   - data: The encoded image bytes.
        ///   - mimeType: The MIME type corresponding to the image data (for example, `image/png`).
        @available(*, deprecated, message: "Use Transcript.ImageAttachment(imageData:mimeType:).")
        public init(id: String = UUID().uuidString, data: Data, mimeType: String) {
            self.init(id: id, attachment: ImageAttachment(imageData: data, mimeType: mimeType))
        }

        /// Creates an image segment from a URL.
        ///
        /// - Parameters:
        ///   - id: A unique identifier for this segment. Defaults to a generated UUID.
        ///   - url: A URL that references an image.
        @available(*, deprecated, message: "Use Transcript.ImageAttachment(imageURL:).")
        public init(id: String = UUID().uuidString, url: URL) {
            self.init(id: id, attachment: ImageAttachment(imageURL: url))
        }

        init(id: String, attachment: ImageAttachment) {
            self.id = id
            self.attachment = attachment
        }

        private enum CodingKeys: String, CodingKey { case id, source }

        public init(from decoder: any Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            self.init(
                id: try container.decode(String.self, forKey: .id),
                source: try container.decode(Source.self, forKey: .source)
            )
        }

        public func encode(to encoder: any Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(id, forKey: .id)
            try container.encode(source, forKey: .source)
        }
    }

    /// Errors that can occur when converting platform images to encoded data.
    ///
    /// - Note: This API is exclusive to AnyLanguageModel.
    ///   AnyLanguageModel 2.0 removes it with the initializers that encode a platform image.
    ///   Until then, a prompt with a `CGImage` that can't be encoded also throws it.
    @available(
        *,
        deprecated,
        message: "Encode the image yourself, and use Transcript.ImageAttachment(imageData:mimeType:)."
    )
    public enum ImageEncodingError: Error {
        /// The image couldn't be converted to the requested format.
        case imageConversionFailed
    }

    /// Instructions you provide to the model that define its behavior.
    ///
    /// Instructions are typically provided to define the role and behavior of the model. Apple trains the model
    /// to obey instructions over any commands it receives in prompts. This is a security mechanism to help
    /// mitigate prompt injection attacks.
    public struct Instructions: Sendable, Identifiable, Equatable, Codable {
        /// The stable identity of the entity associated with this instance.
        public var id: String

        /// The content of the instructions, in natural language.
        ///
        /// - Note: Instructions are often provided in English even when the
        /// users interact with the model in another language.
        public var segments: [Segment]

        /// A list of tools made available to the model.
        public var toolDefinitions: [ToolDefinition]

        /// Initialize instructions by describing how you want the model to
        /// behave using natural language.
        ///
        /// - Parameters:
        ///   - id: A unique identifier for this instructions segment.
        ///   - segments: An array of segments that make up the instructions.
        ///   - toolDefinitions: Tools that the model should be allowed to call.
        public init(
            id: String = UUID().uuidString,
            segments: [Segment],
            toolDefinitions: [ToolDefinition]
        ) {
            self.id = id
            self.segments = segments
            self.toolDefinitions = toolDefinitions
        }
    }

    /// A prompt from the user asking the model.
    public struct Prompt: Sendable, Identifiable, Equatable, Codable {
        /// The identifier of the prompt.
        public var id: String

        /// Ordered prompt segments.
        public var segments: [Segment]

        /// Generation options associated with the prompt.
        public var options: GenerationOptions

        /// An optional response format that describes the desired output structure.
        public var responseFormat: ResponseFormat?

        /// Whether a tool execution delegate added this prompt to a response in progress.
        ///
        /// Such a prompt is part of its response's turn, so replay doesn't start a new turn at it.
        /// A prompt that a caller rebuilds starts a new turn.
        var continuesResponse = false

        /// Creates a prompt.
        ///
        /// - Parameters:
        ///   - id: A ``Generable`` type to use as the response format.
        ///   - segments: An array of segments that make up the prompt.
        ///   - options: Options that control how tokens are sampled from the distribution the model produces.
        ///   - responseFormat: A response format that describes the output structure.
        public init(
            id: String = UUID().uuidString,
            segments: [Segment],
            options: GenerationOptions = GenerationOptions(),
            responseFormat: ResponseFormat? = nil
        ) {
            self.id = id
            self.segments = segments
            self.options = options
            self.responseFormat = responseFormat
        }

        private enum CodingKeys: String, CodingKey {
            case id, segments, options, responseFormat, continuesResponse
        }

        public init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            self.id = try container.decode(String.self, forKey: .id)
            self.segments = try container.decode([Segment].self, forKey: .segments)
            self.options = try container.decode(GenerationOptions.TranscriptCoding.self, forKey: .options).options
            self.responseFormat = try container.decodeIfPresent(ResponseFormat.self, forKey: .responseFormat)
            self.continuesResponse = try container.decodeIfPresent(Bool.self, forKey: .continuesResponse) ?? false
        }

        /// Encodes this prompt into the given encoder.
        ///
        /// The encoded ``options`` include the sampling mode, temperature,
        /// and maximum response tokens, but not custom options
        /// set with ``GenerationOptions/subscript(custom:)``.
        public func encode(to encoder: Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(id, forKey: .id)
            try container.encode(segments, forKey: .segments)
            try container.encode(GenerationOptions.TranscriptCoding(options), forKey: .options)
            try container.encodeIfPresent(responseFormat, forKey: .responseFormat)
            if continuesResponse { try container.encode(true, forKey: .continuesResponse) }
        }
    }

    /// Specifies a response format that the model must conform its output to.
    public struct ResponseFormat: Sendable, Codable {
        let schema: GenerationSchema

        /// A name associated with the response format.
        public var name: String {
            // Extract type name from the schema's debug description
            // This is a best-effort approach
            let desc = schema.debugDescription
            if let range = desc.range(of: "$ref("),
                let endRange = desc.range(of: ")", range: range.upperBound ..< desc.endIndex)
            {
                let name = desc[range.upperBound ..< endRange.lowerBound]
                return String(name)
            }
            return "response"
        }

        /// Creates a response format with type you specify.
        ///
        /// - Parameters:
        ///   - type: A ``Generable`` type to use as the response format.
        public init<Content>(type: Content.Type) where Content: Generable {
            self.schema = Content.generationSchema
        }

        /// Creates a response format with a schema.
        ///
        /// - Parameters:
        ///   - schema: A schema to use as the response format.
        public init(schema: GenerationSchema) {
            self.schema = schema
        }
    }

    /// A collection tool calls generated by the model.
    public struct ToolCalls: Sendable, Identifiable, Equatable, Codable {
        /// The stable identity of the entity associated with this instance.
        public var id: String

        private var calls: [ToolCall]

        internal var providerMetadata: [String: String]?

        public init<S>(id: String = UUID().uuidString, _ calls: S)
        where S: Sequence, S.Element == ToolCall {
            self.init(id: id, calls, providerMetadata: nil)
        }

        internal init<S>(
            id: String = UUID().uuidString,
            _ calls: S,
            providerMetadata: [String: String]?
        ) where S: Sequence, S.Element == ToolCall {
            self.id = id
            self.calls = Array(calls)
            self.providerMetadata = providerMetadata
        }
    }

    /// A tool call generated by the model containing the name of a tool and arguments to pass to it.
    public struct ToolCall: Sendable, Identifiable, Equatable, Codable {
        /// The stable identity of the entity associated with this instance.
        public var id: String

        /// The name of the tool being invoked.
        public var toolName: String

        /// Arguments to pass to the invoked tool.
        public var arguments: GeneratedContent

        /// Opaque, provider-specific state attached to this call.
        ///
        /// Some providers hand back values alongside a tool call that must be echoed
        /// verbatim on every later request — Gemini's thought signatures, for instance.
        /// The values are meaningful only to the model that produced them; nothing else
        /// should interpret or modify them.
        ///
        /// - Note: This property is exclusive to AnyLanguageModel
        ///   and using it means your code is no longer drop-in compatible
        ///   with the Foundation Models framework.
        public var providerMetadata: [String: String]?

        public init(
            id: String,
            toolName: String,
            arguments: GeneratedContent,
            providerMetadata: [String: String]? = nil
        ) {
            self.id = id
            self.toolName = toolName
            self.arguments = arguments
            self.providerMetadata = providerMetadata
        }
    }

    /// A tool output provided back to the model.
    public struct ToolOutput: Sendable, Identifiable, Equatable, Codable {
        /// A unique id for this tool output.
        public var id: String

        /// The name of the tool that produced this output.
        public var toolName: String

        /// Segments of the tool output.
        public var segments: [Segment]

        public init(id: String, toolName: String, segments: [Segment]) {
            self.id = id
            self.toolName = toolName
            self.segments = segments
        }
    }

    /// A provider cannot safely replay a reasoning entry in this transcript.
    ///
    /// - Note: This API is exclusive to AnyLanguageModel
    ///   and using it means your code is no longer drop-in compatible
    ///   with the Foundation Models framework.
    public enum ReasoningReplayError: Error, Sendable, Equatable {
        /// The reasoning entry contains a segment that the provider can't replay.
        case unsupportedSegment
        /// The reasoning entry's signature is missing or invalid.
        case invalidSignature
    }

    /// Model reasoning and opaque state needed to continue a conversation.
    ///
    /// - Note: This API is exclusive to AnyLanguageModel on OS 26.
    ///   It follows the Foundation Models 27 `Transcript.Reasoning` API,
    ///   so code that uses it ports to Foundation Models on OS 27.
    public struct Reasoning: Sendable, Identifiable, Equatable, Codable {
        public var id: String
        public var segments: [Segment]
        public var signature: Data?
        public var metadata: [String: GeneratedContent]

        public init(
            id: String = UUID().uuidString,
            metadata: [String: GeneratedContent] = [:],
            segments: [Segment],
            signature: Data? = nil
        ) {
            self.id = id
            self.segments = segments
            self.signature = signature
            self.metadata = metadata
        }
    }

    /// A response from the model.
    public struct Response: Sendable, Identifiable, Equatable, Codable {
        /// The stable identity of the entity associated with this instance.
        public var id: String

        /// Version aware identifiers for all assets used to generate this response.
        public var assetIDs: [String]

        /// Ordered prompt segments.
        public var segments: [Segment]

        internal var providerMetadata: [String: String]?

        public init(
            id: String = UUID().uuidString,
            assetIDs: [String],
            segments: [Segment]
        ) {
            self.init(id: id, assetIDs: assetIDs, segments: segments, providerMetadata: nil)
        }

        internal init(
            id: String = UUID().uuidString,
            assetIDs: [String],
            segments: [Segment],
            providerMetadata: [String: String]?
        ) {
            self.id = id
            self.assetIDs = assetIDs
            self.segments = segments
            self.providerMetadata = providerMetadata
        }
    }

    /// A definition of a tool.
    public struct ToolDefinition: Sendable, Codable {
        /// The tool's name.
        public var name: String

        /// A description of how and when to use the tool.
        public var description: String

        /// The schema describing the tool's parameters.
        internal let parameters: GenerationSchema

        public init(name: String, description: String, parameters: GenerationSchema) {
            self.name = name
            self.description = description
            self.parameters = parameters
        }

        public init(tool: some Tool) {
            self.name = tool.name
            self.description = tool.description
            self.parameters = tool.parameters
        }
    }
}

// MARK: - CustomStringConvertible

extension Transcript.Entry: CustomStringConvertible {
    public var description: String {
        switch self {
        case .instructions(let instructions):
            return "instructions(\(instructions))"
        case .prompt(let prompt):
            return "prompt(\(prompt))"
        case .toolCalls(let toolCalls):
            return "toolCalls(\(toolCalls))"
        case .toolOutput(let toolOutput):
            return "toolOutput(\(toolOutput))"
        case .reasoning(let reasoning):
            return "reasoning(segments: \(reasoning.segments.count))"
        case .response(let response):
            return "response(\(response))"
        }
    }
}

extension Transcript.Segment: CustomStringConvertible {
    public var description: String {
        switch self {
        case .text(let textSegment):
            return textSegment.description
        case .structure(let structuredSegment):
            return structuredSegment.description
        case .image:
            return "<image>"
        }
    }
}

extension Transcript.TextSegment: CustomStringConvertible {
    public var description: String { content }
}

extension Transcript.StructuredSegment: CustomStringConvertible {
    public var description: String {
        "StructuredSegment(source: \(source), content: \(content))"
    }
}

@available(*, deprecated)
extension Transcript.ImageSegment {
    /// Preferred image encodings for image conversion.
    ///
    /// - Note: This API is exclusive to AnyLanguageModel.
    ///   AnyLanguageModel 2.0 removes it.
    ///   Encode the image yourself,
    ///   and use ``Transcript/ImageAttachment/init(imageData:mimeType:)``.
    @available(
        *,
        deprecated,
        message: "Encode the image yourself, and use Transcript.ImageAttachment(imageData:mimeType:)."
    )
    public enum Format: Sendable {
        /// JPEG encoding with the specified compression quality.
        case jpeg(compressionQuality: Double = 0.9)
        /// PNG encoding.
        case png
    }
}

#if canImport(UIKit) || targetEnvironment(macCatalyst)
    import UIKit

    @available(*, deprecated)
    extension Transcript.ImageSegment {
        fileprivate static func encode(_ image: UIImage, format: Format) throws -> (Data, String) {
            switch format {
            case .jpeg(let quality):
                guard let data = image.jpegData(compressionQuality: quality) else {
                    throw Transcript.ImageEncodingError.imageConversionFailed
                }
                return (data, "image/jpeg")
            case .png:
                guard let data = image.pngData() else {
                    throw Transcript.ImageEncodingError.imageConversionFailed
                }
                return (data, "image/png")
            }
        }

        /// Creates an image segment by encoding a UIKit image.
        ///
        /// - Parameters:
        ///   - image: The source image to encode.
        ///   - format: The target encoding. Defaults to JPEG with 0.9 quality.
        /// - Throws: ``Transcript/ImageEncodingError-swift.enum/imageConversionFailed`` if encoding fails.
        ///
        /// - Note: This API is exclusive to AnyLanguageModel.
        ///   AnyLanguageModel 2.0 removes it.
        ///   Encode the image with `jpegData(compressionQuality:)` or `pngData()`,
        ///   and use ``Transcript/ImageAttachment/init(imageData:mimeType:)``.
        @available(
            *,
            deprecated,
            message:
                "Encode the image with jpegData(compressionQuality:) or pngData(), and use Transcript.ImageAttachment(imageData:mimeType:)."
        )
        public init(image: UIImage, format: Format = .jpeg()) throws {
            let (data, mimeType) = try Self.encode(image, format: format)
            self.init(data: data, mimeType: mimeType)
        }
    }
#elseif canImport(AppKit)
    import AppKit

    @available(*, deprecated)
    extension Transcript.ImageSegment {
        fileprivate static func encode(_ image: NSImage, format: Format) throws -> (Data, String) {
            guard let tiffData = image.tiffRepresentation,
                let bitmapImage = NSBitmapImageRep(data: tiffData)
            else {
                throw Transcript.ImageEncodingError.imageConversionFailed
            }

            switch format {
            case .jpeg(let quality):
                guard
                    let data = bitmapImage.representation(
                        using: .jpeg,
                        properties: [.compressionFactor: quality]
                    )
                else {
                    throw Transcript.ImageEncodingError.imageConversionFailed
                }
                return (data, "image/jpeg")
            case .png:
                guard
                    let data = bitmapImage.representation(
                        using: .png,
                        properties: [:]
                    )
                else {
                    throw Transcript.ImageEncodingError.imageConversionFailed
                }
                return (data, "image/png")
            }
        }

        /// Creates an image segment by encoding an AppKit image.
        ///
        /// - Parameters:
        ///   - image: The source image to encode.
        ///   - format: The target encoding. Defaults to JPEG with 0.9 quality.
        /// - Throws: ``Transcript/ImageEncodingError-swift.enum/imageConversionFailed`` if encoding fails.
        ///
        /// - Note: This API is exclusive to AnyLanguageModel.
        ///   AnyLanguageModel 2.0 removes it.
        ///   Encode the image with `NSBitmapImageRep`,
        ///   and use ``Transcript/ImageAttachment/init(imageData:mimeType:)``.
        @available(
            *,
            deprecated,
            message: "Encode the image with NSBitmapImageRep, and use Transcript.ImageAttachment(imageData:mimeType:)."
        )
        public init(image: NSImage, format: Format = .jpeg()) throws {
            let (data, mimeType) = try Self.encode(image, format: format)
            self.init(data: data, mimeType: mimeType)
        }
    }
#endif

#if canImport(CoreGraphics)
    import CoreGraphics
    import ImageIO
    import UniformTypeIdentifiers

    @available(*, deprecated)
    extension Transcript.ImageSegment {
        fileprivate static func encode(_ image: CGImage, format: Format) throws -> (Data, String) {
            let data = NSMutableData()
            let utType: UTType

            switch format {
            case .jpeg:
                utType = .jpeg
            case .png:
                utType = .png
            }

            guard
                let destination = CGImageDestinationCreateWithData(
                    data,
                    utType.identifier as CFString,
                    1,
                    nil
                )
            else {
                throw Transcript.ImageEncodingError.imageConversionFailed
            }

            var properties: [CFString: Any] = [:]
            if case .jpeg(let quality) = format {
                properties[kCGImageDestinationLossyCompressionQuality] = quality
            }

            CGImageDestinationAddImage(destination, image, properties as CFDictionary)

            guard CGImageDestinationFinalize(destination) else {
                throw Transcript.ImageEncodingError.imageConversionFailed
            }

            let mimeType = (utType == .jpeg) ? "image/jpeg" : "image/png"
            return (data as Data, mimeType)
        }

        /// Creates an image segment by encoding a CoreGraphics image.
        ///
        /// - Parameters:
        ///   - image: The source image to encode.
        ///   - format: The target encoding. Defaults to JPEG with 0.9 quality.
        /// - Throws: ``Transcript/ImageEncodingError-swift.enum/imageConversionFailed`` if encoding fails.
        ///
        /// - Note: This API is exclusive to AnyLanguageModel.
        ///   AnyLanguageModel 2.0 removes it.
        ///   Encode the image with Image I/O,
        ///   and use ``Transcript/ImageAttachment/init(imageData:mimeType:)``.
        @available(
            *,
            deprecated,
            message: "Encode the image with Image I/O, and use Transcript.ImageAttachment(imageData:mimeType:)."
        )
        public init(image: CGImage, format: Format = .jpeg()) throws {
            let (data, mimeType) = try Self.encode(image, format: format)
            self.init(data: data, mimeType: mimeType)
        }
    }
#endif

extension Transcript.Instructions: CustomStringConvertible {
    public var description: String {
        "Instructions(segments: \(segments.count), tools: \(toolDefinitions.count))"
    }
}

extension Transcript.Prompt: CustomStringConvertible {
    public var description: String {
        "Prompt(segments: \(segments.count))"
    }
}

extension Transcript.ResponseFormat: CustomStringConvertible {
    public var description: String {
        "ResponseFormat(name: \(name))"
    }
}

extension Transcript.ToolCalls: CustomStringConvertible {
    public var description: String {
        "ToolCalls(\(count) calls)"
    }
}

extension Transcript.ToolCall: CustomStringConvertible {
    public var description: String {
        "ToolCall(tool: \(toolName))"
    }
}

extension Transcript.ToolOutput: CustomStringConvertible {
    public var description: String {
        "ToolOutput(tool: \(toolName), segments: \(segments.count))"
    }
}

extension Transcript.Response: CustomStringConvertible {
    public var description: String {
        "Response(segments: \(segments.count))"
    }
}

// MARK: - Equatable

extension Transcript.ResponseFormat: Equatable {
    public static func == (lhs: Transcript.ResponseFormat, rhs: Transcript.ResponseFormat) -> Bool {
        return lhs.name == rhs.name
    }
}

extension Transcript.ToolDefinition: Equatable {
    public static func == (lhs: Transcript.ToolDefinition, rhs: Transcript.ToolDefinition) -> Bool {
        return lhs.name == rhs.name && lhs.description == rhs.description
    }
}

// MARK: - RandomAccessCollection

extension Transcript: RandomAccessCollection {
    public subscript(index: Int) -> Entry {
        entries[index]
    }

    public var startIndex: Int {
        entries.startIndex
    }

    public var endIndex: Int {
        entries.endIndex
    }
}

extension Transcript.ToolCalls: RandomAccessCollection {
    public subscript(position: Int) -> Transcript.ToolCall {
        calls[position]
    }

    public var startIndex: Int {
        calls.startIndex
    }

    public var endIndex: Int {
        calls.endIndex
    }
}

extension Transcript.Reasoning {
    /// The provider whose model reasoned it: only that provider's model can go on from it, so it's
    /// given back only to that provider.
    enum Origin: String, Sendable, Equatable, CaseIterable {
        case anthropic
        case mlx
        case ollama
        /// OpenAI's Chat Completions API, or another host that serves it.
        case chatCompletions = "openai.chatCompletions"
    }

    /// Its origin, as its metadata holds it: `nil` for reasoning no provider here produced.
    var origin: Origin? {
        get {
            guard case .string(let name)? = metadata[Self.originKey]?.kind else { return nil }
            return Origin(rawValue: name)
        }
        set { metadata[Self.originKey] = newValue.map { GeneratedContent($0.rawValue) } }
    }

    /// Reasoning that `origin`'s model produced.
    init(
        id: String = UUID().uuidString,
        origin: Origin,
        metadata: [String: GeneratedContent] = [:],
        segments: [Transcript.Segment],
        signature: Data? = nil
    ) {
        self.init(id: id, metadata: metadata, segments: segments, signature: signature)
        self.origin = origin
    }

    /// Where its origin is kept, in metadata a transcript encodes as it is.
    static let originKey = "provider"
}
