/// Accumulates response metadata across streamed tool rounds.
struct StreamingResponseState<Content: Generable> {
    /// The text of the current round, which providers replay as that round's assistant message.
    var text = ""
    /// The part of the current round's text that's the structured answer,
    /// or `nil` if all of the text is.
    ///
    /// Snapshots have this part, but `text` keeps the rest for replay.
    var answer: String?
    /// Whether the text of the current round gave a snapshot.
    var hasRoundSnapshot = false
    var entries: [Transcript.Entry] = []
    /// The current round's usage.
    ///
    /// Each change counts what it adds for the response being made, if any,
    /// as when a model of another library collects this stream in its `respond`.
    /// So the response counts each token once, and keeps the count if it throws.
    var usage = ReportedUsage() {
        didSet { RequestUsageChannel.report(usage.value.increment(since: &countedUsage)) }
    }
    /// The part of the current round's usage that's counted.
    private var countedUsage = LanguageModelSession.Usage.zero
    /// The usage of the rounds before the current one.
    private var earlierRequests = RequestsUsage()

    /// The property that holds the response, if the provider's response schema wraps it.
    let wrapperProperty: String?

    init(wrapperProperty: String? = nil) {
        self.wrapperProperty = wrapperProperty
    }

    /// The text of completed rounds, for string content.
    ///
    /// Like the MLX and llama.cpp providers,
    /// a string response includes the text from every round.
    /// Structured content uses only the current round,
    /// because text from separate rounds doesn't form one JSON value.
    private var earlierText = ""

    /// The usage of each round's request so far, the current one's last.
    var requests: RequestsUsage {
        var requests = earlierRequests
        requests.append(usage.value)
        return requests
    }

    /// The response text so far.
    var responseText: String {
        Content.self == String.self ? earlierText + text : text
    }

    /// The text to decode as the response.
    var answerText: String { answer ?? responseText }

    func snapshot(providerMetadata: [String: String]? = nil) -> LanguageModelSession.ResponseStream<Content>.Snapshot? {
        guard
            var snapshot = LanguageModelSession.ResponseStream<Content>.Snapshot(
                text: answerText,
                requests: requests,
                wrapperProperty: wrapperProperty
            )
        else { return nil }
        snapshot.transcriptEntries = ArraySlice(entries)
        snapshot.providerMetadata = providerMetadata
        return snapshot
    }

    /// Throws an error if the final round gave no snapshot because its text doesn't decode as the content type.
    ///
    /// Without the error,
    /// the last snapshot of an earlier round's text would become the response.
    func requireContent() throws {
        guard Content.self != String.self, !hasRoundSnapshot, snapshot() == nil else { return }
        _ = try Content(
            ProviderResponseSchema.unwrapping(
                (try? GeneratedContent(json: answerText)) ?? GeneratedContent(answerText),
                fromProperty: wrapperProperty
            )
        )
    }

    /// A stopped tool call can have no response text, including for structured generation.
    ///
    /// When the text so far doesn't decode as the complete content type,
    /// the snapshot uses the first value in ``StoppedContent`` that the content type accepts.
    /// The value must decode as the complete content type, not only its partial form,
    /// so that `collect()` accepts the snapshot.
    /// `providerMetadata` applies only to string content.
    /// A type that accepts none of these values
    /// throws ``LanguageModelSession/ToolExecutionStopped`` with the entries
    /// and the usage of the requests so far instead.
    func stoppedSnapshot(
        provider: String,
        providerMetadata: [String: String]? = nil
    ) throws -> LanguageModelSession.ResponseStream<Content>.Snapshot {
        if Content.self == String.self {
            if let snapshot = snapshot(providerMetadata: providerMetadata) { return snapshot }
        } else if var snapshot = snapshot(), (try? Content(snapshot.rawContent)) != nil {
            // The round's text is now the response itself, so the round doesn't keep it too.
            if let last = snapshot.transcriptEntries.indices.last,
                case .toolCalls(var calls) = snapshot.transcriptEntries[last]
            {
                calls.providerMetadata = nil
                snapshot.transcriptEntries[last] = .toolCalls(calls)
            }
            return snapshot
        }
        guard let empty = StoppedContent.empty(Content.self) else {
            throw LanguageModelSession.ToolExecutionStopped(
                provider: provider,
                transcriptEntries: ArraySlice(entries),
                requests: requests
            )
        }
        return .init(
            content: empty.content.asPartiallyGenerated(),
            rawContent: empty.rawContent,
            transcriptEntries: ArraySlice(entries),
            requests: requests
        )
    }

    mutating func beginNextRound() {
        earlierRequests.append(usage.value)
        usage = ReportedUsage()
        countedUsage = .zero
        earlierText = responseText
        text = ""
        answer = nil
        hasRoundSnapshot = false
    }
}
