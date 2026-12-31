/// The payload of a `response.output_text.delta` event.
struct ResponsesTextDelta: Decodable, Sendable {
    let text: String
    /// The position of the delta's message in the reply's `output`.
    /// A compatible server may leave it out.
    let outputIndex: Int?
    /// The position of the delta's block in the message's `content`.
    let contentIndex: Int?

    private enum CodingKeys: String, CodingKey {
        case text = "delta"
        case outputIndex = "output_index"
        case contentIndex = "content_index"
    }

    init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        text = try container.decode(String.self, forKey: .text)
        outputIndex = try? container.decodeIfPresent(Int.self, forKey: .outputIndex)
        contentIndex = try? container.decodeIfPresent(Int.self, forKey: .contentIndex)
    }
}

/// The text of a streamed Responses API reply, with its messages kept apart.
///
/// A reply can have commentary in a message before or after its structured answer,
/// and the text of all its messages together isn't JSON then.
struct ResponsesStreamText: Sendable {
    private struct Block: Sendable {
        let outputIndex: Int?
        let contentIndex: Int?
        var text: String
    }

    /// The blocks in the order in which they started.
    private var blocks: [Block] = []

    mutating func append(_ delta: ResponsesTextDelta) {
        let index = blocks.lastIndex {
            $0.outputIndex == delta.outputIndex && $0.contentIndex == delta.contentIndex
        }
        if let index {
            blocks[index].text += delta.text
        } else {
            blocks.append(
                Block(outputIndex: delta.outputIndex, contentIndex: delta.contentIndex, text: delta.text)
            )
        }
    }

    /// The part of the text so far that's the structured answer,
    /// or `nil` if the text has only one block or no JSON object or array yet.
    var answerSoFar: String? {
        Self.answerSoFar(in: blocks.map(\.text))
    }

    private static func answerSoFar(in texts: [String]) -> String? {
        guard texts.count > 1 else { return nil }
        for index in texts.indices {
            guard let first = texts[index].first(where: { !$0.isWhitespace }), "{[".contains(first) else { continue }
            // An answer can continue in the next blocks.
            let rest = texts[index...].joined()
            if completeJSON(rest) != nil || isStartOfJSON(rest) { return rest }
            if case .object? = completeJSON(texts[index]) { return texts[index] }
        }
        // Commentary can also be an array, so an object goes first.
        return texts.first { if case .array? = completeJSON($0) { true } else { false } }
    }

    /// Whether text is JSON up to its end, where more can follow.
    ///
    /// `JSONCompleter` leaves out text that it can't read, and so makes an array of `[Searching]`.
    /// At the end of JSON, it leaves out no more than a comma or an escape sequence.
    private static func isStartOfJSON(_ text: String) -> Bool {
        guard isCutOffJSON(text), let completion = try? JSONCompleter().completion(for: text, from: text.startIndex)
        else { return false }
        let leftOut = text[completion.endIndex...].filter { !$0.isWhitespace }
        return leftOut.isEmpty || leftOut == "," || leftOut.hasPrefix("\\")
    }

    /// The structured answer of the completed reply, chosen as for a reply that isn't streamed.
    ///
    /// - Parameters:
    ///   - outputText: The top-level `output_text` of the completed reply.
    ///   - output: The `output` items of the completed reply.
    ///     If they have no text, the streamed messages take their place.
    /// - Returns: The text of the answer, or `nil` if the reply has no text.
    ///   If no answer is complete, this is the part of one that arrived, so that its missing end is noticed.
    func answer(outputText: String?, output: [JSONValue]?) -> String? {
        var messages = outputTextMessages(in: output)
        if messages.allSatisfy({ $0.allSatisfy(\.isEmpty) }) { messages = self.messages }
        let answer = structuredResponseText(outputText: outputText, messages: messages)
        let value = answer.flatMap(completeJSON)
        if case .object? = value { return answer }
        let part = Self.answerSoFar(in: messages.flatMap { $0 })
        // Another complete value can be commentary before an answer that was cut off.
        if value != nil, part.map(isCutOffJSON) != true { return answer }
        return part ?? answer
    }

    /// The text blocks of each message.
    private var messages: [[String]] {
        var outputIndexes: [Int?] = []
        for block in blocks where !outputIndexes.contains(block.outputIndex) {
            outputIndexes.append(block.outputIndex)
        }
        return outputIndexes.map { outputIndex in
            blocks.filter { $0.outputIndex == outputIndex }.map(\.text)
        }
    }
}
