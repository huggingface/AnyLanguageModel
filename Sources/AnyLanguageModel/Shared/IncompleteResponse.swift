import Foundation

extension LanguageModelSession {
    /// A response that the provider ended before it was complete,
    /// for example at the token limit or because of a content filter.
    ///
    /// A hosted model throws this error when it has no reply that it can return as complete:
    ///
    /// - The last reply called tools.
    ///   A call may have lost some of its arguments, so none of that reply's calls run.
    /// - The response is structured.
    ///   Its JSON may have lost the end of a string or the last items of an array.
    /// - The last reply has no text.
    /// - The provider reported that the response failed.
    ///   A stream that fails before any tools ran throws the model's own error instead,
    ///   such as ``OpenAILanguageModelError/streamFailed(code:message:)``.
    /// - The package's default token limit ended the reply, and not a limit that the caller set.
    ///
    /// A text response that ends early for another reason, such as
    /// ``GenerationOptions/maximumResponseTokens``, returns the text without an error.
    ///
    /// The rounds that ran are in `transcriptEntries`, each tool call followed by its output.
    /// As with any error, the session keeps only the prompt,
    /// so a caller can add these entries to the transcript and continue from there.
    /// Otherwise, the model doesn't know about them on a retry and can run a tool again.
    ///
    /// - Note: This API is exclusive to AnyLanguageModel.
    public struct IncompleteResponse: LocalizedError, CustomStringConvertible, Sendable {
        /// The provider whose response is incomplete.
        public let provider: String

        /// Why the response is incomplete.
        ///
        /// This is the provider's own reason if it gave one, such as `max_tokens` or `length`.
        public let reason: String

        /// The text so far.
        ///
        /// For a `String` response, this includes the text of earlier tool rounds.
        /// For a structured response, it's the last reply's JSON, which may be cut off.
        public let partialText: String

        /// The rounds that ran, each tool call followed by its output
        /// and any messages the delegate added after the round.
        public let transcriptEntries: ArraySlice<Transcript.Entry>

        /// The package's default token limit, if that is what ended the response.
        ///
        /// Set ``GenerationOptions/maximumResponseTokens`` for a longer response.
        public let defaultTokenLimit: Int?

        /// Whether the last reply called tools, which didn't run.
        var droppedToolCalls = false

        public var description: String {
            var description = "The \(provider) response ended before it was complete: \(reason)."
            if let defaultTokenLimit {
                description +=
                    " It reached the default limit of \(defaultTokenLimit) tokens."
                    + " Set maximumResponseTokens in the generation options for a longer response."
            }
            if droppedToolCalls {
                description += " The tool calls in the last reply didn't run."
            }
            if !transcriptEntries.isEmpty {
                description += " Earlier tool calls ran, and transcriptEntries has them."
            }
            return description
        }

        public var errorDescription: String? { description }

        /// This error for a response that a model continued after a handoff,
        /// with the entries of the rounds before the handoff and the text to put before its own.
        func continuing(after entries: [Transcript.Entry], text: String) -> Self {
            Self(
                provider: provider,
                reason: reason,
                partialText: text + partialText,
                transcriptEntries: ArraySlice(entries + transcriptEntries),
                defaultTokenLimit: defaultTokenLimit,
                droppedToolCalls: droppedToolCalls
            )
        }
    }
}

/// The error for a reply that can't be returned as complete, or whose tool calls can't run,
/// or `nil` if the response can go on.
///
/// This is the one rule for every hosted provider;
/// see ``LanguageModelSession/IncompleteResponse``.
///
/// - Parameters:
///   - reason: Why the provider ended the reply early, or `nil` if it didn't say that it did.
///   - toolCalls: The reply's tool calls, with their arguments as the provider sent them,
///     or without them if the provider sends whole values.
///     Arguments that aren't complete JSON make the reply incomplete without a `reason` too.
///   - roundText: The text of this reply alone.
///   - earlierText: The text of the earlier tool rounds, which only a string response includes.
///   - completed: The entries of the rounds that ran.
///   - defaultTokenLimit: The package's own token limit, if it ended the reply.
func incompleteResponse<Content>(
    generating type: Content.Type,
    provider: String,
    reason: String?,
    toolCalls: [(name: String, arguments: String?)] = [],
    roundText: String,
    earlierText: String = "",
    completed: [Transcript.Entry],
    defaultTokenLimit: Int? = nil
) -> LanguageModelSession.IncompleteResponse? {
    let cutOffCall = toolCalls.first { (try? toolArguments(json: $0.arguments)) == nil }
    guard
        let reason = reason
            ?? cutOffCall.map({ "the arguments of the call to tool '\($0.name)' aren't complete JSON" })
    else { return nil }
    guard !toolCalls.isEmpty || type != String.self || roundText.isEmpty || defaultTokenLimit != nil
    else { return nil }
    return .init(
        provider: provider,
        reason: reason,
        partialText: (type == String.self ? earlierText : "") + roundText,
        transcriptEntries: ArraySlice(completed),
        defaultTokenLimit: defaultTokenLimit,
        droppedToolCalls: !toolCalls.isEmpty
    )
}

/// Parses the arguments of a tool call that the model finished.
///
/// ``GeneratedContent/init(json:)`` completes JSON that was cut off,
/// which suits a partial snapshot, but a tool must not run with an argument that lost its end.
/// So arguments that aren't complete JSON throw an error.
/// A call without arguments has an empty object.
func toolArguments(json: String?) throws -> GeneratedContent {
    guard let json, !json.isEmpty else { return GeneratedContent(properties: [:]) }
    return GeneratedContent(try JSONDecoder().decode(JSONValue.self, from: Data(json.utf8)))
}
