/// Builds a `GenerationError.refusal` carrying the provider's refusal explanation, when present.
func providerRefusalError(provider: String, message: String) -> LanguageModelSession.GenerationError {
    let transcriptEntries: [Transcript.Entry] =
        message.isEmpty
        ? []
        : [
            .response(
                Transcript.Response(assetIDs: [], segments: [.text(.init(content: message))])
            )
        ]
    let debugDescription =
        message.isEmpty
        ? "\(provider) model refused to generate response"
        : "\(provider) model refused to generate response: \(message)"
    return .refusal(
        LanguageModelSession.GenerationError.Refusal(transcriptEntries: transcriptEntries),
        LanguageModelSession.GenerationError.Context(debugDescription: debugDescription)
    )
}

/// Extracts refusal text from `refusal` content blocks inside `message` items of a Responses API
/// `output` array.
///
/// Returns `nil` when `output` contains no `refusal` block, and `""` when it contains only
/// `refusal` blocks without text.
func extractRefusalFromOutput(_ output: [JSONValue]?) -> String? {
    guard let output else { return nil }
    var refusalParts: [String] = []
    var sawRefusalBlock = false
    for item in output {
        guard case .object(let obj) = item,
            case .string("message")? = obj["type"],
            let content = obj["content"]
        else { continue }
        let blocks: [JSONValue]
        switch content {
        case .array(let array): blocks = array
        case .object: blocks = [content]
        default: continue
        }
        for block in blocks {
            guard case .object(let blockObj) = block,
                case .string("refusal")? = blockObj["type"]
            else { continue }
            sawRefusalBlock = true
            if case .string(let refusal)? = blockObj["refusal"], !refusal.isEmpty {
                refusalParts.append(refusal)
            }
        }
    }
    guard sawRefusalBlock else { return nil }
    return refusalParts.joined(separator: "\n")
}

/// Collects streamed refusal text across `response.refusal.delta`, `response.refusal.done`, and
/// `response.completed` events without duplicating the explanation across those layers.
struct ResponsesStreamRefusal: Sendable {
    private var deltas = ""
    private var doneParts: [String] = []
    private var sawDone = false
    private var completedRefusal: String?

    mutating func appendDelta(_ delta: String) {
        deltas += delta
    }

    mutating func appendDone(_ refusal: String) {
        sawDone = true
        if !refusal.isEmpty {
            doneParts.append(refusal)
        }
    }

    mutating func recordCompletedOutput(_ output: [JSONValue]?) {
        if let refusal = extractRefusalFromOutput(output) {
            completedRefusal = refusal
        }
    }

    /// The refusal message if the stream reported a refusal, or `nil` otherwise.
    var message: String? {
        if let completedRefusal {
            if !completedRefusal.isEmpty { return completedRefusal }
            if !doneParts.isEmpty { return doneParts.joined(separator: "\n") }
            if !deltas.isEmpty { return deltas }
            return ""
        }
        if sawDone {
            if !doneParts.isEmpty { return doneParts.joined(separator: "\n") }
            if !deltas.isEmpty { return deltas }
            return ""
        }
        return deltas.isEmpty ? nil : deltas
    }
}
