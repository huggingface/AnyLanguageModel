import Foundation

/// Throws an error if a reply was cut off and the part that arrived isn't usable.
///
/// The first part of a text answer is still an answer, but a reply without text has none.
/// A tool call may have lost its end, so only the provider's reason decides whether it can run.
/// A structured reply shows by itself whether it's whole:
/// complete JSON is usable at any limit, unless a filter removed part of the content,
/// and JSON that lost its end isn't usable, even if the provider gives no reason.
///
/// - Parameter cutOffReason: The provider's reason for a reply that it cut off, or `nil` for a whole reply.
func requireUsableReply<Content>(
    generating type: Content.Type,
    provider: String,
    cutOffReason: String?,
    text: String,
    hasToolCalls: Bool
) throws {
    var reason = cutOffReason
    if !hasToolCalls {
        if type == String.self {
            guard text.isEmpty else { return }
        } else if completeJSON(text) != nil {
            guard reason == "content_filter" else { return }
        } else if isCutOffJSON(text) {
            reason = reason ?? "the JSON ends early"
        }
    }
    if let reason { throw incompleteReplyError(provider: provider, reason: reason) }
}

/// The error for a reply that isn't complete, with the provider's reason and what the caller can do.
func incompleteReplyError(provider: String, reason: String) -> LanguageModelSession.GenerationError {
    let isTokenLimit = ["length", "max_output_tokens", "max_tokens", "MAX_TOKENS"].contains(reason)
    let suggestion =
        isTokenLimit
        ? "Raise the token limit, such as maximumResponseTokens in the generation options."
        : "Try again, or change the prompt."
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
