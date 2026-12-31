/// The error for a request that doesn't fit in the model's context.
///
/// Every model makes its context-size error here.
///
/// - Parameters:
///   - tokenCount: The number of tokens in the prompt, if it's known.
///   - contextSize: The number of tokens that the context holds, if it's known.
///   - details: What the provider or model reported.
func contextSizeError(
    tokenCount: Int? = nil,
    contextSize: Int? = nil,
    details: String? = nil
) -> LanguageModelSession.GenerationError {
    let summary =
        if let tokenCount, let contextSize {
            "The prompt has \(tokenCount) tokens, and the model's context holds \(contextSize)."
        } else {
            "The request doesn't fit in the model's context."
        }
    return .exceededContextWindowSize(
        .init(debugDescription: [summary, details].compactMap { $0 }.joined(separator: " "))
    )
}

/// Throws a context-size error if the prompt leaves no room in the context for a response.
func requireRoomForResponse(promptTokenCount: Int, contextSize: Int) throws {
    guard promptTokenCount < contextSize else {
        throw contextSizeError(tokenCount: promptTokenCount, contextSize: contextSize)
    }
}
