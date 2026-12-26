import Foundation

/// Parses the arguments of a tool call that the model finished.
///
/// ``GeneratedContent/init(json:)`` completes JSON that was cut off,
/// which suits a partial snapshot, but a tool must not run with an argument that lost its end.
/// So arguments that aren't complete JSON throw an error.
/// A call without arguments has an empty object.
func toolArguments(json: String?, toolName: String) throws -> GeneratedContent {
    guard let json, !json.isEmpty else { return GeneratedContent(properties: [:]) }
    do {
        return GeneratedContent(try JSONDecoder().decode(JSONValue.self, from: Data(json.utf8)))
    } catch {
        throw LanguageModelSession.GenerationError.decodingFailure(
            .init(debugDescription: "The arguments of the call to tool '\(toolName)' aren't complete JSON")
        )
    }
}

/// The error for a reply that ended early, for `reason`, while it had tool calls.
///
/// The last call may have lost some or all of its arguments,
/// and the calls belong together, so none of them runs.
func toolCallsCutOffError(provider: String, reason: String) -> LanguageModelSession.GenerationError {
    .decodingFailure(
        .init(debugDescription: "\(provider) cut off a reply with tool calls, which didn't run: \(reason)")
    )
}
