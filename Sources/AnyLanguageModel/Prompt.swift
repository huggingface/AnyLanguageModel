import Foundation

/// A prompt from a person to the model.
///
/// Prompts can contain content written by you, an outside source, or input directly from people using
/// your app. You can initialize a `Prompt` from a string literal:
///
/// ```swift
/// let prompt = Prompt("What are miniature schnauzers known for?")
/// ```
///
/// Use ``PromptBuilder`` to dynamically control the prompt's content based on your app's state. The
/// code below shows if the Boolean is `true`, the prompt includes a second line of text:
///
/// ```swift
/// let responseShouldRhyme = true
/// let prompt = Prompt {
///     "Answer the following question from the user: \(userInput)"
///     if responseShouldRhyme {
///         "Your response MUST rhyme!"
///     }
/// }
/// ```
///
/// If your prompt includes input from people, consider wrapping the input in a string template with your
/// own prompt to better steer the model's response. For more information on handling inputs in your
/// prompts, see <doc:improving-safety-from-generative-model-output>.
public struct Prompt: Sendable {
    enum Component: Sendable {
        case text(Transcript.TextSegment)
        /// An image, with the ID of the caller's segment if it came from one.
        case image(id: String?, content: ImageAttachmentContent)
    }

    let components: [Component]

    /// Creates an instance with the content you specify.
    public init(_ representable: some PromptRepresentable) {
        switch representable {
        case let prompt as Prompt:
            self = prompt
        case let string as String:
            self.init(content: string)
        default:
            self = representable.promptRepresentation
        }
    }

    init(content: String) {
        components = [.text(.init(content: content))]
    }

    init(components: [Component]) {
        self.components = components
    }

    /// Creates a prompt of text, if it isn't empty, and the images after it, which keep their IDs.
    @available(*, deprecated)
    init(_ text: String, images: [Transcript.ImageSegment]) {
        components =
            (text.isEmpty ? [] : [.text(.init(content: text))])
            + images.map { .image(id: $0.id, content: ImageAttachmentContent($0.attachment)) }
    }

    func makeTranscriptSegments(occurrenceID: String = UUID().uuidString) throws -> [Transcript.Segment] {
        try components.enumerated().map { index, component in
            let id = Self.transcriptSegmentID(occurrenceID: occurrenceID, index: index)
            switch component {
            case .text(let text):
                return .text(.init(id: id, content: text.content))
            case .image(let callerID, let content):
                return .attachment(.init(id: callerID ?? id, content: .image(try content.makeAttachment())))
            }
        }
    }

    /// Whether `segments` are those of this prompt in the transcript entry with the ID `occurrenceID`.
    ///
    /// A text segment's ID tells which entry it's from.
    /// Beside such a segment, any image can stand for this prompt's image,
    /// because a model or a profile can replace an image, such as with a smaller one.
    ///
    /// In a prompt without text, the content of images with IDs from the app must match too,
    /// and a search through several entries must start with the last one,
    /// because the app can give an image to several prompts, or one ID to several images.
    func matchesTranscriptOccurrence(
        _ segments: [Transcript.Segment],
        occurrenceID: String
    ) -> Bool {
        guard components.count == segments.count else { return false }
        var hasText = false
        var hasOwnImages = true
        for (index, (component, segment)) in zip(components, segments).enumerated() {
            let hasOccurrenceID =
                segment.id == Self.transcriptSegmentID(occurrenceID: occurrenceID, index: index)
            switch (component, segment.attachment) {
            case (.text, _):
                guard hasOccurrenceID else { return false }
                hasText = true
            case (.image(let callerID?, let content), let attachment?):
                if hasOwnImages {
                    let image = try? content.makeAttachment()
                    hasOwnImages = image.map { .init(id: callerID, content: .image($0)) } == attachment
                }
            case (.image(nil, _), _?):
                if !hasOccurrenceID { hasOwnImages = false }
            case (.image, nil):
                return false
            }
        }
        return hasText || hasOwnImages
    }

    private static func transcriptSegmentID(occurrenceID: String, index: Int) -> String {
        "\(occurrenceID).\(index)"
    }

    static func joining(_ prompts: [Prompt], trim: Bool = false) -> Prompt {
        guard !prompts.isEmpty else { return Prompt(content: "") }
        var components: [Component] = []
        for prompt in prompts {
            for component in prompt.components {
                if case .text(let text) = component, let last = components.last,
                    case .text(let previous) = last
                {
                    components[components.count - 1] = .text(
                        .init(
                            id: previous.id,
                            content: previous.content + "\n" + text.content
                        )
                    )
                } else {
                    components.append(component)
                }
            }
        }

        if trim {
            if let first = components.first, case .text(let text) = first {
                components[0] = .text(
                    .init(
                        id: text.id,
                        content: text.content.replacingOccurrences(
                            of: #"^\s+"#,
                            with: "",
                            options: .regularExpression
                        )
                    )
                )
            }
            if let last = components.last, case .text(let text) = last {
                components[components.count - 1] = .text(
                    .init(
                        id: text.id,
                        content: text.content.replacingOccurrences(
                            of: #"\s+$"#,
                            with: "",
                            options: .regularExpression
                        )
                    )
                )
            }
        }

        return Prompt(components: components)
    }

    public init(@PromptBuilder _ content: () throws -> Prompt) rethrows {
        self = try content()
    }
}

// MARK: - CustomStringConvertible

extension Prompt: CustomStringConvertible {
    public var description: String {
        components.map { component in
            switch component {
            case .text(let text):
                return text.content
            case .image:
                return "<image>"
            }
        }.joined(separator: "\n")
    }
}

// MARK: - PromptBuilder

@resultBuilder
public struct PromptBuilder {
    public static func buildBlock<each P>(_ components: repeat each P) -> Prompt
    where repeat each P: PromptRepresentable {
        var parts: [Prompt] = []
        repeat parts.append((each components).promptRepresentation)
        return Prompt.joining(parts, trim: true)
    }

    public static func buildExpression<P>(_ expression: P) -> P where P: PromptRepresentable {
        return expression
    }

    public static func buildArray(_ prompts: [some PromptRepresentable]) -> Prompt {
        Prompt.joining(prompts.map(\.promptRepresentation))
    }

    public static func buildOptional(_ component: Prompt?) -> Prompt {
        return component ?? Prompt(content: "")
    }

    public static func buildEither(first component: some PromptRepresentable) -> Prompt {
        return component.promptRepresentation
    }

    public static func buildEither(second component: some PromptRepresentable) -> Prompt {
        return component.promptRepresentation
    }

    public static func buildLimitedAvailability(_ prompt: some PromptRepresentable) -> Prompt {
        return prompt.promptRepresentation
    }
}

// MARK: - PromptRepresentable

/// A protocol that represents a prompt.
public protocol PromptRepresentable {
    /// An instance that represents a prompt.
    var promptRepresentation: Prompt { get }
}

// MARK: - Default Implementations

extension Prompt: PromptRepresentable {
    /// An instance that represents a prompt.
    public var promptRepresentation: Prompt { self }
}

// MARK: - Standard Library Extensions

extension String: PromptRepresentable {
    /// An instance that represents a prompt.
    public var promptRepresentation: Prompt {
        Prompt(content: self)
    }
}

extension Array: PromptRepresentable where Element: PromptRepresentable {
    /// An instance that represents a prompt.
    public var promptRepresentation: Prompt {
        Prompt.joining(map(\.promptRepresentation))
    }
}
