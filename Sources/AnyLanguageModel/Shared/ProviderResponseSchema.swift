import Foundation

/// A response schema in the form that a provider accepts.
///
/// Some providers need an object at the root of a response schema.
/// OpenAI's structured outputs, for example,
/// reject a root that isn't an object or that uses `anyOf`.
/// For those providers, a schema with another root,
/// such as an enumeration whose cases have associated values or an array,
/// becomes the one required property of an object,
/// and the response is unwrapped before it's decoded.
///
/// Wrapping happens only here, at the provider boundary,
/// so `GenerationSchema` keeps the form that Foundation Models gives it.
struct ProviderResponseSchema {
    /// The roots that a provider doesn't accept.
    enum Wrapping {
        /// Any root that isn't an object.
        case nonObjectRoots
        /// A root that's a union of schemas.
        case unionRoots
    }

    /// The name of the property that holds a wrapped response.
    static let wrapperProperty = "response"

    /// The schema to send to the provider.
    let schema: GenerationSchema

    /// The property that holds the response, if the schema wraps it.
    let wrapperProperty: String?

    /// Creates the response schema to send for content of the given type.
    ///
    /// String content sends no schema, so it's never wrapped.
    init<Content: Generable>(_ schema: GenerationSchema, generating type: Content.Type, wrapping: Wrapping) {
        let wraps: Bool
        switch (wrapping, schema.resolvedRoot) {
        case (_, .object?):
            wraps = false
        case (.nonObjectRoots, _), (.unionRoots, .anyOf?):
            wraps = true
        case (.unionRoots, _):
            wraps = false
        }
        guard wraps, type != String.self else {
            self.schema = schema
            self.wrapperProperty = nil
            return
        }
        self.schema = schema.wrappingRoot(inProperty: Self.wrapperProperty)
        self.wrapperProperty = Self.wrapperProperty
    }

    /// Returns the response content in JSON text, unwrapped if the schema wraps it.
    func content(json text: String) throws -> GeneratedContent {
        Self.unwrapping(try GeneratedContent(json: text), fromProperty: wrapperProperty)
    }

    /// Returns the value of the wrapper property
    /// if the content is an object with only that property.
    ///
    /// Other content is returned as the provider sent it,
    /// so a provider that doesn't apply the response schema can return content without the wrapper.
    static func unwrapping(_ content: GeneratedContent, fromProperty property: String?) -> GeneratedContent {
        guard let property,
            case .structure(let properties, _) = content.kind,
            properties.count == 1,
            let wrapped = properties[property]
        else { return content }
        return wrapped
    }
}

extension GenerationSchema {
    /// The root, after following references.
    var resolvedRoot: Node? {
        resolving(root)
    }

    /// Returns the schema with its root as the one required property of an object.
    func wrappingRoot(inProperty property: String) -> GenerationSchema {
        let object = ObjectNode(
            description: nil,
            properties: [property: root],
            required: [property],
            propertyOrder: [property]
        )
        return GenerationSchema(root: .object(object), defs: defs)
    }
}

/// Returns the text to decode as the structured response of a Responses API reply.
///
/// - Parameters:
///   - outputText: The top-level `output_text` of the reply.
///   - output: The `output` items of the reply.
/// - Returns: The text of the answer, or `nil` if the reply has no text.
func structuredResponseText(outputText: String?, output: [JSONValue]?) -> String? {
    structuredResponseText(outputText: outputText, messages: outputTextMessages(in: output))
}

/// Returns the text to decode as the structured response of a reply with the given messages.
///
/// A reply can have commentary or another answer beside the first complete answer,
/// so this looks for a complete JSON value before it falls back to all of the text.
/// Requests ask for an object at the root of the response,
/// so an object is used before another JSON value, such as commentary that is only a number.
///
/// - Parameters:
///   - outputText: The top-level `output_text` of the reply.
///   - messages: The text blocks of each message that has any.
/// - Returns: The text of the answer, or `nil` if the reply has no text.
///   If no object is complete, this can be the part of an answer that arrived, so that its missing end is noticed.
///   But a complete value that comes after that part is used instead,
///   unless the two together still read as JSON that lost its end.
func structuredResponseText(outputText: String?, messages: [[String]]) -> String? {
    let answer = mostCompleteResponseText(outputText: outputText, messages: messages)
    let value = answer.flatMap(completeJSON)
    if case .object? = value { return answer }
    let part = ResponsesStreamText.answerSoFar(in: messages.flatMap { $0 })
    // Another complete value can be commentary beside an answer that was cut off.
    if value != nil, part.map(isCutOffJSON) != true { return answer }
    return part ?? answer
}

/// Returns the first text of a reply that is a complete object, or another complete JSON value.
/// If there's none, returns all of the text.
private func mostCompleteResponseText(outputText: String?, messages: [[String]]) -> String? {
    let messageTexts = messages.map { $0.joined() }
    let joinedText = messageTexts.joined()

    // Check all of the text first, because part of a split answer can be a complete value.
    switch completeJSON(joinedText) {
    case .object?, .array?:
        return joinedText
    default:
        break
    }

    let objectCandidates = zip(messageTexts, messages).flatMap { [$0] + $1 } + [outputText ?? ""]
    let object = objectCandidates.first { text in
        if case .object? = completeJSON(text) { true } else { false }
    }
    if let object { return object }

    // A provider that doesn't apply the response schema can return another value.
    if let value = (messageTexts + [joinedText]).first(where: { completeJSON($0) != nil }) {
        return value
    }
    if let outputText, !outputText.isEmpty { return outputText }
    return messages.isEmpty ? nil : joinedText
}

/// Returns the text blocks of each `message` item that has any.
func outputTextMessages(in output: [JSONValue]?) -> [[String]] {
    (output ?? []).map(outputTextBlocks).filter { !$0.isEmpty }
}

/// Returns the text of each `output_text` block in a `message` item.
private func outputTextBlocks(in item: JSONValue) -> [String] {
    guard case .object(let message) = item,
        message["type"] == .string("message"),
        case .array(let blocks)? = message["content"]
    else { return [] }
    return blocks.compactMap { block in
        guard case .object(let block) = block,
            block["type"] == .string("output_text"),
            case .string(let text)? = block["text"]
        else { return nil }
        return text
    }
}

/// Returns the value of text that is one complete JSON value.
///
/// Unlike `GeneratedContent(json:)`, this doesn't repair partial JSON.
func completeJSON(_ text: String) -> JSONValue? {
    try? JSONDecoder().decode(JSONValue.self, from: Data(text.utf8))
}

/// Whether text is JSON that lost its end, which `GeneratedContent(json:)` repairs.
///
/// Only an object, an array, or a string shows that its end is missing.
/// Other text, such as `42.` or the bare name of an enumeration's case, isn't cut-off JSON.
func isCutOffJSON(_ text: String) -> Bool {
    guard let first = text.first(where: { !$0.isWhitespace }), "{[\"".contains(first),
        completeJSON(text) == nil, let repaired = try? JSONCompleter().complete(text)
    else { return false }
    return completeJSON(repaired) != nil
}
