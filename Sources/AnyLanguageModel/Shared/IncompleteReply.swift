import Foundation

/// Throws an error if a reply was cut off and the part that arrived isn't usable.
///
/// The first part of a text answer is still an answer, but a reply without text has none.
/// A tool call may have lost its end, so only the provider's reason decides whether it can run.
/// A structured reply shows by itself whether it's whole:
/// complete JSON is usable, unless a filter removed part of the content,
/// and JSON that lost its end isn't usable, even if the provider gives no reason.
/// But a number that lost its last digits is still a number,
/// so one that isn't inside an object or an array isn't usable at a token limit.
///
/// - Parameters:
///   - cutOffReason: The provider's reason for a reply that it cut off, or `nil` for a whole reply.
///   - limitSuggestion: What the caller can do about a reply that reached the token limit.
func requireUsableReply<Content>(
    generating type: Content.Type,
    provider: String,
    cutOffReason: String?,
    text: String,
    hasToolCalls: Bool,
    limitSuggestion: String = requestLimitSuggestion
) throws {
    var reason = cutOffReason
    if !hasToolCalls {
        if type == String.self {
            guard text.isEmpty else { return }
        } else if let value = completeJSON(text) {
            let mayHaveLostDigits = value.doubleValue != nil && reason.map(isTokenLimit) == true
            guard mayHaveLostDigits || reason == "content_filter" else { return }
        } else if isCutOffJSON(text) {
            reason = reason ?? "the JSON ends early"
        }
    }
    if let reason { throw incompleteReplyError(provider: provider, reason: reason, limitSuggestion: limitSuggestion) }
}

/// The reasons for a reply that reached the token limit of its request, which the caller can raise.
private let requestLimitReasons: Set = ["length", "max_output_tokens", "max_tokens", "MAX_TOKENS"]

/// What the caller can do about a reply that reached the token limit of its request.
let requestLimitSuggestion = "Raise the token limit, such as maximumResponseTokens in the generation options."

/// Whether a reason says that a reply reached a token limit:
/// that of its request, that of the model's context, or Gemini's own.
private func isTokenLimit(_ reason: String) -> Bool {
    requestLimitReasons.contains(reason)
        || ["model_length", "model_context_window_exceeded", "CONTINUATION"].contains(reason)
}

/// The error for a reply that isn't complete, with the provider's reason and what the caller can do.
func incompleteReplyError(
    provider: String,
    reason: String,
    limitSuggestion: String = requestLimitSuggestion
) -> LanguageModelSession.GenerationError {
    let suggestion =
        requestLimitReasons.contains(reason) ? limitSuggestion : "Try again, or change the prompt."
    return .decodingFailure(
        .init(debugDescription: "The \(provider) reply isn't complete (\(reason)). \(suggestion)")
    )
}

/// Decodes the arguments of a tool call that the model finished.
///
/// ``GeneratedContent/init(json:)`` completes JSON that was cut off,
/// which suits a partial snapshot, but a tool must not run with an argument that lost its end.
/// So arguments that aren't complete JSON throw an error.
func decodeToolArguments<Arguments: Decodable>(
    _ json: String,
    as type: Arguments.Type = Arguments.self,
    tool: String,
    provider: String
) throws -> Arguments {
    do {
        return try JSONDecoder().decode(type, from: Data(json.utf8))
    } catch {
        throw incompleteReplyError(provider: provider, reason: "invalid JSON in the arguments of tool '\(tool)'")
    }
}

/// The arguments of a tool call, or an empty object for a call without arguments.
func toolArguments(json: String?, tool: String, provider: String) throws -> GeneratedContent {
    guard let json, !json.isEmpty else { return GeneratedContent(properties: [:]) }
    return GeneratedContent(try decodeToolArguments(json, as: JSONValue.self, tool: tool, provider: provider))
}
