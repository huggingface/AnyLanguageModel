import Foundation
import HTTPTypes
#if !os(WASI)
    import HTTPTypesFoundation
#endif
import JSONSchema
import OrderedCollections

#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

/// A language model that connects to Ollama.
///
/// Use this model to generate text using models running locally with Ollama.
///
/// ```swift
/// let model = OllamaLanguageModel(model: "qwen2.5")
/// ```
///
/// To use Ollama's cloud directly, without a local server, give its URL and an API key:
///
/// ```swift
/// let model = OllamaLanguageModel(
///     baseURL: URL(string: "https://ollama.com")!,
///     apiKey: "your-api-key",
///     model: "gpt-oss:120b"
/// )
/// ```
///
/// Ollama takes a signed integer sampling seed.
/// The model limits the seed
/// in ``GenerationOptions/SamplingMode/random(top:seed:)``
/// and ``GenerationOptions/SamplingMode/random(probabilityThreshold:seed:)``
/// to `Int.max`,
/// so a larger seed doesn't cause an error.
public struct OllamaLanguageModel: LanguageModel, ProfileRequestIdentifiedLanguageModel {
    /// The reason the model is unavailable.
    /// This model is always available.
    public typealias UnavailableReason = Never

    /// Custom generation options specific to Ollama.
    ///
    /// Reached through `GenerationOptions[custom: OllamaLanguageModel.self]`,
    /// an AnyLanguageModel extension.
    ///
    /// Use this type to pass additional model parameters that are not part
    /// of the standard ``GenerationOptions``.
    ///
    /// Available options are model-specific and defined in the model's Modelfile.
    /// Common options include `seed`, `repeat_penalty`, `stop`, and others.
    ///
    /// Keys that Ollama defines as top-level chat request parameters
    /// (`think` and `keep_alive`) are sent at the top level of the request
    /// body instead of inside `options`.
    ///
    /// ```swift
    /// var options = GenerationOptions(temperature: 0.7)
    /// options[custom: OllamaLanguageModel.self] = [
    ///     "seed": 42,
    ///     "repeat_penalty": 1.2,
    ///     "think": true
    /// ]
    /// ```
    ///
    /// - SeeAlso: [Ollama API](https://github.com/ollama/ollama/blob/main/docs/api.md)
    public typealias CustomGenerationOptions = [String: JSONValue]

    /// The default base URL for Ollama.
    public static let defaultBaseURL = URL(string: "http://localhost:11434")!

    /// The base URL for the Ollama server.
    public let baseURL: URL

    /// The model identifier to use for generation.
    public let model: String

    /// How long to wait for a streamed response to start. With URLSession, it's how long to
    /// wait for each part of the response, so it applies while the response streams too.
    /// With AsyncHTTPClient's shared client, that wait is 180 seconds, or this long if it's longer.
    public let responseStartTimeout: Duration?

    private let transport: any HTTPTransport
    let profileRequestIdentity = UUID()

    /// The closure providing the API key sent with each request, when there is one: a local
    /// server asks for none, and an empty key is not sent.
    private let tokenProvider: (@Sendable () -> String)?

    /// Creates an Ollama language model.
    ///
    /// - Parameters:
    ///   - baseURL: The base URL for the Ollama server. Defaults to `http://localhost:11434`.
    ///   - model: The model identifier (for example, "qwen2.5" or "llama3.3").
    ///   - responseStartTimeout: How long to wait for a streamed response to start, or `nil`, the
    ///     default, for the transport to decide: a URL session waits as its configuration says, and
    ///     AsyncHTTPClient up to 180 seconds. On Linux, a URL session waits whole seconds, so it
    ///     rounds up to the next one.
    ///   - transport: How it sends its requests: by default ``makeDefaultTransport()``.
    public init(
        baseURL: URL = defaultBaseURL,
        model: String,
        responseStartTimeout: Duration? = nil,
        transport: any HTTPTransport = makeDefaultTransport(),
    ) {
        self.init(
            baseURL: baseURL,
            tokenProvider: nil,
            model: model,
            responseStartTimeout: responseStartTimeout,
            transport: transport
        )
    }

    /// Creates an Ollama language model that sends an API key with each request, as a bearer
    /// token, as Ollama's cloud at `https://ollama.com` asks.
    ///
    /// - Parameters:
    ///   - baseURL: The base URL for the Ollama server. Defaults to `http://localhost:11434`.
    ///   - apiKey: Your Ollama API key or a closure that returns it, asked for each request.
    ///     An empty key is not sent.
    ///   - model: The model identifier (for example, "qwen2.5" or "llama3.3").
    ///   - responseStartTimeout: How long to wait for a streamed response to start, or `nil`, the
    ///     default, for the transport to decide: a URL session waits as its configuration says, and
    ///     AsyncHTTPClient up to 180 seconds. On Linux, a URL session waits whole seconds, so it
    ///     rounds up to the next one.
    ///   - transport: How it sends its requests: by default ``makeDefaultTransport()``.
    public init(
        baseURL: URL = defaultBaseURL,
        apiKey tokenProvider: @escaping @autoclosure @Sendable () -> String,
        model: String,
        responseStartTimeout: Duration? = nil,
        transport: any HTTPTransport = makeDefaultTransport(),
    ) {
        self.init(
            baseURL: baseURL,
            tokenProvider: tokenProvider,
            model: model,
            responseStartTimeout: responseStartTimeout,
            transport: transport
        )
    }

    private init(
        baseURL: URL,
        tokenProvider: (@Sendable () -> String)?,
        model: String,
        responseStartTimeout: Duration?,
        transport: any HTTPTransport
    ) {
        var baseURL = baseURL
        if !baseURL.path.hasSuffix("/") {
            baseURL = baseURL.appendingPathComponent("")
        }

        self.baseURL = baseURL
        self.tokenProvider = tokenProvider
        self.model = model
        self.responseStartTimeout = responseStartTimeout
        self.transport = transport
    }

    /// The fields each request carries: its API key, when it has one.
    private var headerFields: HTTPFields {
        guard let apiKey = tokenProvider?() else { return [:] }
        // A server that takes no key, given an empty one, is sent none.
        return apiKey.isEmpty ? [:] : [.authorization: "Bearer \(apiKey)"]
    }

    /// Creates a model that sends its requests with `session`.
    @available(*, deprecated, renamed: "init(baseURL:model:transport:)")
    public init(
        baseURL: URL = defaultBaseURL,
        model: String,
        session: HTTPSession
    ) {
        self.init(baseURL: baseURL, model: model, transport: session)
    }

    public func respond<Content>(
        within session: LanguageModelSession,
        to prompt: Prompt,
        generating type: Content.Type,
        includeSchemaInPrompt: Bool,
        options: GenerationOptions
    ) async throws -> LanguageModelSession.Response<Content> where Content: Generable {
        try await respond(
            within: session,
            to: prompt,
            generating: type,
            schema: type.generationSchema,
            includeSchemaInPrompt: includeSchemaInPrompt,
            options: options
        )
    }

    public func respond(
        within session: LanguageModelSession,
        to prompt: Prompt,
        schema: GenerationSchema,
        includeSchemaInPrompt: Bool,
        options: GenerationOptions
    ) async throws -> LanguageModelSession.Response<GeneratedContent> {
        try await respond(
            within: session,
            to: prompt,
            generating: GeneratedContent.self,
            schema: schema,
            includeSchemaInPrompt: includeSchemaInPrompt,
            options: options
        )
    }

    private func respond<Content>(
        within session: LanguageModelSession,
        to prompt: Prompt,
        generating type: Content.Type,
        schema: GenerationSchema,
        includeSchemaInPrompt: Bool,
        options: GenerationOptions
    ) async throws -> LanguageModelSession.Response<Content> where Content: Generable {
        let ollamaFormat: JSONValue?
        if type == String.self {
            ollamaFormat = nil
        } else {
            let schema = try convertSchemaToOllamaFormat(schema)
            ollamaFormat = try JSONValue(schema)
        }

        let url = baseURL.appendingPathComponent("api/chat")
        var entries: [Transcript.Entry] = []
        var usage = RequestsUsage()
        var earlierText = ""
        var inFlightMessages: [OllamaMessage] = []
        let toolRounds = session.toolRoundLimit(for: "Ollama", options: options)

        while true {
            // A transport may not stop for cancellation, so check before each request.
            try Task.checkCancellation()
            let requestContext = try await session.resolvedRequestContext(
                including: session.usesDynamicProfile ? entries : [],
                options: options
            )
            if let continuation = try await session.profileContinuationResponse(
                ifSelectedModelDiffersFrom: profileRequestIdentity,
                requestContext: requestContext,
                prompt: prompt,
                generating: type,
                schema: schema,
                includeSchemaInPrompt: includeSchemaInPrompt,
                prefixEntries: entries,
                prefixUsage: usage.total,
                prefixText: earlierText
            ) {
                return continuation
            }
            let schemaInstructions = session.schemaInstructions(
                for: requestContext,
                generating: type,
                schema: schema,
                includeSchemaInPrompt: includeSchemaInPrompt
            )
            let ollamaTools = try requestContext.options.toolsOffered(from: requestContext.tools).map(
                convertToolToOllamaFormat
            )
            var messages = try ollamaMessages(
                from: requestContext.transcript.saying(schemaInstructions),
                replacing: entries,
                with: inFlightMessages,
                hasDynamicProfile: requestContext.hasDynamicProfile
            )
            if messages.isEmpty {
                messages.append(.init(role: .user, content: prompt.description))
            }
            let params = try createChatParams(
                model: model,
                messages: messages,
                tools: ollamaTools.isEmpty ? nil : ollamaTools,
                options: convertOptions(requestContext.options),
                stream: false,
                format: ollamaFormat,
                parameters: extractTopLevelChatParameters(requestContext.options)
            )
            let reply: ChatReply = try await transport.fetch(
                HTTPRequest(method: .post, url: url, headerFields: headerFields),
                body: try encodeRequestBody(params),
                dateDecodingStrategy: .iso8601WithFractionalSeconds
            )
            let chatResponse = try reply.response()
            guard chatResponse.done else { throw OllamaError.incompleteResponse }
            usage.add(chatResponse.reportedUsage)
            let roundText = chatResponse.message.content ?? ""
            let thinking = chatResponse.message.thinking ?? ""
            let reasoning = thinking.isEmpty ? nil : Transcript.Reasoning.ollama(thinking)
            try requireAnswer(
                generating: type,
                text: roundText,
                hasToolCalls: chatResponse.message.toolCalls?.isEmpty == false,
                doneReason: chatResponse.doneReason
            )

            if let toolCalls = chatResponse.message.toolCalls, !toolCalls.isEmpty {
                try session.recordToolRound(toolRounds, completed: entries)
                if let reasoning {
                    entries.append(.reasoning(reasoning))
                    try await session.profileDidProduceEntries(
                        [.reasoning(reasoning)],
                        requestContext: requestContext,
                        currentRoundEntries: entries
                    )
                }
                let (callsEntry, resolution) = try await resolveToolCalls(
                    toolCalls,
                    requestContext: requestContext,
                    currentRoundEntries: entries,
                    providerMetadata: assistantContentMetadata(roundText),
                    session: session
                )
                switch resolution {
                case .stop:
                    entries.append(.toolCalls(callsEntry))
                    return try stoppedResponse(
                        generating: type,
                        provider: "Ollama",
                        transcriptEntries: entries,
                        requests: usage,
                        providerMetadata: stoppedResponseContentMetadata
                    )
                case .invocations(let invocations):
                    inFlightMessages.append(
                        .init(
                            role: .assistant,
                            content: roundText,
                            thinking: thinking.isEmpty ? nil : thinking,
                            toolCalls: try toolCalls.map { try JSONValue($0) }
                        )
                    )
                    entries.append(.toolCalls(callsEntry))
                    for invocation in invocations {
                        entries.append(.toolOutput(invocation.output))
                        let (text, images) = convertSegmentsToOllama(invocation.output.segments)
                        inFlightMessages.append(
                            .init(
                                role: .tool,
                                content: text,
                                images: images.isEmpty ? nil : images,
                                toolName: invocation.call.toolName
                            )
                        )
                    }
                    for prompt in try await pendingPrompts(in: session) {
                        entries.append(.prompt(prompt))
                        inFlightMessages.append(ollamaUserMessage(prompt))
                    }
                    if type == String.self { earlierText += roundText }
                    continue
                }
            }

            if let reasoning { entries.append(.reasoning(reasoning)) }
            let text = earlierText + roundText
            if type == String.self {
                return .init(
                    content: text as! Content,
                    rawContent: GeneratedContent(text),
                    transcriptEntries: ArraySlice(entries),
                    requests: usage,
                    providerMetadata: responseContentMetadata(text, roundText: roundText)
                )
            }
            let generatedContent = try GeneratedContent(json: text)
            return .init(
                content: try type.init(generatedContent),
                rawContent: generatedContent,
                transcriptEntries: ArraySlice(entries),
                requests: usage
            )
        }
    }

    public func streamResponse<Content>(
        within session: LanguageModelSession,
        to prompt: Prompt,
        generating type: Content.Type,
        includeSchemaInPrompt: Bool,
        options: GenerationOptions
    ) -> sending LanguageModelSession.ResponseStream<Content> where Content: Generable {
        streamResponse(
            within: session,
            to: prompt,
            generating: type,
            schema: type.generationSchema,
            includeSchemaInPrompt: includeSchemaInPrompt,
            options: options
        )
    }

    public func streamResponse(
        within session: LanguageModelSession,
        to prompt: Prompt,
        schema: GenerationSchema,
        includeSchemaInPrompt: Bool,
        options: GenerationOptions
    ) -> sending LanguageModelSession.ResponseStream<GeneratedContent> {
        streamResponse(
            within: session,
            to: prompt,
            generating: GeneratedContent.self,
            schema: schema,
            includeSchemaInPrompt: includeSchemaInPrompt,
            options: options
        )
    }

    private func streamResponse<Content>(
        within session: LanguageModelSession,
        to prompt: Prompt,
        generating type: Content.Type,
        schema: GenerationSchema,
        includeSchemaInPrompt: Bool,
        options: GenerationOptions
    ) -> sending LanguageModelSession.ResponseStream<Content> where Content: Generable {
        let url = baseURL.appendingPathComponent("api/chat")
        let stream = AsyncThrowingStream<LanguageModelSession.ResponseStream<Content>.Snapshot, any Error> {
            continuation in
            let task = Task {
                var state = StreamingResponseState<Content>()
                do {
                    let format: JSONValue? =
                        type == String.self ? nil : try JSONValue(convertSchemaToOllamaFormat(schema))
                    var inFlightMessages: [OllamaMessage] = []
                    let toolRounds = session.toolRoundLimit(for: "Ollama", options: options)
                    while true {
                        try Task.checkCancellation()
                        let requestContext = try await session.resolvedRequestContext(
                            including: session.usesDynamicProfile ? state.entries : [],
                            options: options
                        )
                        if let handoff = session.profileContinuationStream(
                            ifSelectedModelDiffersFrom: profileRequestIdentity,
                            requestContext: requestContext,
                            prompt: prompt,
                            generating: type,
                            schema: schema,
                            includeSchemaInPrompt: includeSchemaInPrompt,
                            prefixEntries: state.entries,
                            prefixUsage: state.requests.total,
                            prefixText: state.responseText
                        ) {
                            for try await snapshot in handoff { continuation.yield(snapshot) }
                            continuation.finish()
                            return
                        }
                        let schemaInstructions = session.schemaInstructions(
                            for: requestContext,
                            generating: type,
                            schema: schema,
                            includeSchemaInPrompt: includeSchemaInPrompt
                        )
                        let tools = try requestContext.options.toolsOffered(from: requestContext.tools).map(
                            convertToolToOllamaFormat
                        )
                        var messages = try ollamaMessages(
                            from: requestContext.transcript.saying(schemaInstructions),
                            replacing: state.entries,
                            with: inFlightMessages,
                            hasDynamicProfile: requestContext.hasDynamicProfile
                        )
                        if messages.isEmpty {
                            messages.append(.init(role: .user, content: prompt.description))
                        }
                        let params = try createChatParams(
                            model: model,
                            messages: messages,
                            tools: tools.isEmpty ? nil : tools,
                            options: convertOptions(requestContext.options),
                            stream: true,
                            format: format,
                            parameters: extractTopLevelChatParameters(requestContext.options)
                        )
                        let body = try encodeRequestBody(params)
                        let chunks: AsyncThrowingStream<ChatReply, any Error> = transport.fetchStream(
                            HTTPRequest(method: .post, url: url, headerFields: headerFields),
                            body: body,
                            dateDecodingStrategy: .iso8601WithFractionalSeconds,
                            timeout: responseStartTimeout
                        )
                        var toolCalls: [OllamaToolCall] = []
                        var thinking = ""
                        var done = false
                        var doneReason: String?
                        for try await reply in chunks {
                            let chunk = try reply.response()
                            state.usage.merge(chunk.reportedUsage)
                            if let piece = chunk.message.content { state.text += piece }
                            if let piece = chunk.message.thinking { thinking += piece }
                            toolCalls.append(contentsOf: chunk.message.toolCalls ?? [])
                            if chunk.message.content != nil || chunk.reportedUsage != nil {
                                let metadata = responseContentMetadata(state.responseText, roundText: state.text)
                                if let snapshot = state.snapshot(providerMetadata: metadata) {
                                    continuation.yield(snapshot)
                                }
                            }
                            if chunk.done {
                                done = true
                                doneReason = chunk.doneReason
                                break
                            }
                        }
                        try Task.checkCancellation()
                        guard done else { throw OllamaError.incompleteResponse }
                        try requireAnswer(
                            generating: type,
                            text: state.text,
                            hasToolCalls: !toolCalls.isEmpty,
                            doneReason: doneReason
                        )
                        guard !toolCalls.isEmpty else {
                            // The final round's reasoning reaches the last snapshot.
                            if !thinking.isEmpty {
                                state.entries.append(.reasoning(.ollama(thinking)))
                                let metadata = responseContentMetadata(state.responseText, roundText: state.text)
                                if let snapshot = state.snapshot(providerMetadata: metadata) {
                                    continuation.yield(snapshot)
                                }
                            }
                            break
                        }
                        try session.recordToolRound(toolRounds, completed: state.entries)
                        if !thinking.isEmpty {
                            let reasoning = Transcript.Reasoning.ollama(thinking)
                            state.entries.append(.reasoning(reasoning))
                            try await session.profileDidProduceEntries(
                                [.reasoning(reasoning)],
                                requestContext: requestContext,
                                currentRoundEntries: state.entries
                            )
                        }
                        let (callsEntry, resolution) = try await resolveToolCalls(
                            toolCalls,
                            requestContext: requestContext,
                            currentRoundEntries: state.entries,
                            providerMetadata: assistantContentMetadata(state.text),
                            session: session
                        )
                        switch resolution {
                        case .stop:
                            state.entries.append(.toolCalls(callsEntry))
                            let metadata =
                                state.responseText.isEmpty
                                ? stoppedResponseContentMetadata
                                : responseContentMetadata(state.responseText, roundText: "")
                            continuation.yield(
                                try state.stoppedSnapshot(
                                    provider: "Ollama",
                                    providerMetadata: metadata
                                )
                            )
                            continuation.finish()
                            return
                        case .invocations(let invocations):
                            inFlightMessages.append(
                                .init(
                                    role: .assistant,
                                    content: state.text,
                                    thinking: thinking.isEmpty ? nil : thinking,
                                    toolCalls: try toolCalls.map { try JSONValue($0) }
                                )
                            )
                            state.entries.append(.toolCalls(callsEntry))
                            for invocation in invocations {
                                state.entries.append(.toolOutput(invocation.output))
                                let (text, images) = convertSegmentsToOllama(invocation.output.segments)
                                inFlightMessages.append(
                                    .init(
                                        role: .tool,
                                        content: text,
                                        images: images.isEmpty ? nil : images,
                                        toolName: invocation.call.toolName
                                    )
                                )
                            }
                            for prompt in try await pendingPrompts(in: session) {
                                state.entries.append(.prompt(prompt))
                                inFlightMessages.append(ollamaUserMessage(prompt))
                            }
                        }
                        let metadata = responseContentMetadata(state.responseText, roundText: "")
                        if let snapshot = state.snapshot(providerMetadata: metadata) { continuation.yield(snapshot) }
                        state.beginNextRound()
                    }
                    continuation.finish()
                } catch {
                    RequestUsageChannel.countBeforeThrowing(state.requests)
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
        return LanguageModelSession.ResponseStream(stream: stream)
    }
}

/// Throws an error if a round reached a token limit and the part that arrived isn't usable,
/// or if its JSON lost its end.
///
/// None of the tool calls of a round that reached a limit are usable.
/// For some models, Ollama repairs a call that lost its end, so a cut-off argument looks whole.
/// A model's thinking isn't an answer, so a round that has only thinking at the limit isn't usable.
private func requireAnswer<Content>(
    generating type: Content.Type,
    text: String,
    hasToolCalls: Bool,
    doneReason: String?
) throws {
    // Of Ollama's reasons, only this one says that a reply was cut off.
    let limitReason = "length"
    try requireUsableReply(
        generating: type,
        provider: "Ollama",
        cutOffReason: doneReason == limitReason ? limitReason : nil,
        text: text,
        hasToolCalls: hasToolCalls,
        limitSuggestion: "Raise maximumResponseTokens in the generation options, "
            + "or num_ctx in Ollama's custom options if the model's context is full."
    )
}

// MARK: - Tool Invocation Handling

private func ollamaMessages(
    from transcript: Transcript,
    replacing currentRoundEntries: [Transcript.Entry],
    with continuation: [OllamaMessage],
    hasDynamicProfile: Bool
) throws -> [OllamaMessage] {
    try toolContinuationMessages(
        from: transcript,
        replacing: currentRoundEntries,
        with: continuation,
        hasDynamicProfile: hasDynamicProfile,
        convert: { try $0.toOllamaMessages() }
    )
}

private struct ToolInvocationResult {
    let call: Transcript.ToolCall
    let output: Transcript.ToolOutput
}

private enum ToolResolutionOutcome {
    case stop(calls: [Transcript.ToolCall])
    case invocations([ToolInvocationResult])
}

private func resolveToolCalls(
    _ toolCalls: [OllamaToolCall],
    requestContext: LanguageModelSession.RequestContext,
    currentRoundEntries: [Transcript.Entry],
    providerMetadata: [String: String]? = nil,
    session: LanguageModelSession
) async throws -> (calls: Transcript.ToolCalls, outcome: ToolResolutionOutcome) {
    var transcriptCalls: [Transcript.ToolCall] = []
    transcriptCalls.reserveCapacity(toolCalls.count)
    for call in toolCalls {
        let args = GeneratedContent(call.function.arguments ?? .object([:]))
        let callID = call.id ?? UUID().uuidString
        transcriptCalls.append(
            Transcript.ToolCall(
                id: callID,
                toolName: call.function.name,
                arguments: args
            )
        )
    }

    let callsEntry = Transcript.ToolCalls(transcriptCalls, providerMetadata: providerMetadata)
    let entries = currentRoundEntries + [.toolCalls(callsEntry)]
    switch try await session.resolveProfileToolCalls(
        transcriptCalls,
        requestContext: requestContext,
        currentRoundEntries: entries,
        offeredTools: requestContext.options.toolsOffered(from: requestContext.tools)
    ) {
    case .stop(let calls):
        return (callsEntry, .stop(calls: calls))
    case .invocations(let invocations):
        return (callsEntry, .invocations(invocations.map { .init(call: $0.call, output: $0.output) }))
    }
}

// MARK: - Conversions

func convertOptions(_ options: GenerationOptions) -> [String: JSONValue]? {
    var ollamaOptions: [String: JSONValue] = [:]

    // Handle temperature
    if let temperature = options.temperature {
        ollamaOptions["temperature"] = .double(temperature)
    }

    // Greedy sampling uses temperature = 0 for deterministic output
    if case .greedy? = options.sampling?.mode {
        ollamaOptions["temperature"] = .double(0.0)
    }

    // Handle maximum response tokens
    if let maxTokens = options.maximumResponseTokens {
        ollamaOptions["num_predict"] = .int(maxTokens)
    }

    // Handle sampling mode specific parameters
    if let sampling = options.sampling {
        switch sampling.mode {
        case .greedy:
            break

        case .topK(let k, let seed):
            ollamaOptions["top_k"] = .int(k)
            if let seed = seed {
                ollamaOptions["seed"] = .int(Int(clamping: seed))
            }

        case .nucleus(let probabilityThreshold, let seed):
            ollamaOptions["top_p"] = .double(probabilityThreshold)
            if let seed = seed {
                ollamaOptions["seed"] = .int(Int(clamping: seed))
            }
        }
    }

    // Merge custom Ollama options
    if let customOptions: [String: JSONValue] = options[custom: OllamaLanguageModel.self] {
        for (key, value) in customOptions where !topLevelChatParameterKeys.contains(key) {
            ollamaOptions[key] = value
        }
    }

    return ollamaOptions.isEmpty ? nil : ollamaOptions
}

/// Custom option keys that Ollama's `/api/chat` endpoint reads from the top level
/// of the request body rather than from `options`.
private let topLevelChatParameterKeys: Set<String> = ["think", "keep_alive", "truncate", "shift"]

func extractTopLevelChatParameters(_ options: GenerationOptions) -> [String: JSONValue]? {
    guard let customOptions: [String: JSONValue] = options[custom: OllamaLanguageModel.self] else {
        return nil
    }
    let parameters = customOptions.filter { topLevelChatParameterKeys.contains($0.key) }
    return parameters.isEmpty ? nil : parameters
}

private func convertToolToOllamaFormat(_ tool: any Tool) throws -> [String: JSONValue] {
    return [
        "type": .string("function"),
        "function": .object([
            "name": .string(tool.name),
            "description": .string(tool.description),
            "parameters": try convertToolParametersToOllamaFormat(tool.parameters),
        ]),
    ]
}

/// The schema of a tool's arguments, with each nested type in place of a reference to it.
///
/// Ollama before 0.40.17 drops a property's `$ref`, so the model doesn't learn what the property takes.
/// Of a nested object, Ollama keeps the properties from 0.13.5 on.
///
/// A schema that can't be inlined, such as that of a type that contains itself,
/// keeps its references and their definitions, and only a reference at the root is replaced.
/// So does a schema whose root is a union:
/// Ollama before 0.40.17 drops the union, so only the definitions tell the model about the arguments.
private func convertToolParametersToOllamaFormat(_ parameters: GenerationSchema) throws -> JSONValue {
    if let inlined = try? parameters.inlinedJSONValue(constantsAsEnums: true),
        inlined.objectValue?["type"] == "object"
    {
        return inlined
    }
    return try (parameters.withResolvedRoot() ?? parameters).jsonValue(constantsAsEnums: true)
}

private func convertSchemaToOllamaFormat(_ schema: GenerationSchema) throws -> JSONSchema {
    // Ollama's documentation doesn't list `const`.
    try schema.inlinedJSONSchema(constantsAsEnums: true)
}

func createChatParams(
    model: String,
    messages: [OllamaMessage],
    tools: [[String: JSONValue]]?,
    options: [String: JSONValue]?,
    stream: Bool,
    format: JSONValue?,
    parameters: [String: JSONValue]? = nil
) throws -> [String: JSONValue] {
    var params: [String: JSONValue] = [
        "model": .string(model),
        "messages": try JSONValue(messages),
        "stream": .bool(stream),
    ]

    if let tools {
        params["tools"] = try JSONValue(tools)
    }

    if let options {
        params["options"] = .object(options)
    }

    if let format {
        params["format"] = format
    }

    if let parameters {
        for (key, value) in parameters where params[key] == nil {
            params[key] = value
        }
    }

    return params
}

// MARK: - Supporting Types

struct OllamaMessage: Hashable, Codable, Sendable {
    enum Role: String, Hashable, Codable, Sendable {
        case system
        case user
        case assistant
        case tool
    }

    let role: Role
    let content: String
    /// What the model reasoned before this message, given back so it goes on from it.
    let thinking: String?
    let images: [String]?
    let toolCalls: [JSONValue]?
    let toolName: String?

    enum CodingKeys: String, CodingKey {
        case role, content, thinking, images
        case toolCalls = "tool_calls"
        case toolName = "tool_name"
    }

    init(
        role: Role,
        content: String,
        thinking: String? = nil,
        images: [String]? = nil,
        toolCalls: [JSONValue]? = nil,
        toolName: String? = nil
    ) {
        self.role = role
        self.content = content
        self.thinking = thinking
        self.images = images
        self.toolCalls = toolCalls
        self.toolName = toolName
    }
}

private extension Transcript {
    func toOllamaMessages() throws -> [OllamaMessage] {
        // A model's reasoning goes back with the assistant message it came before, as Ollama
        // takes it: a reasoning model goes on from its reasoning, not from nothing.
        var reasoning: String?
        return try replayEntries.compactMap { entry -> OllamaMessage? in
            if case .reasoning(let entry) = entry {
                // Only Ollama's own: another provider's reasoning is its own to replay.
                if entry.origin == .ollama {
                    reasoning = [reasoning, entry.segments.ollamaText].compactMap { $0 }.joined(separator: "\n")
                }
                return nil
            }
            var thinking: String?
            switch entry {
            case .response, .toolCalls: (thinking, reasoning) = (reasoning, nil)
            // Reasoning no assistant message followed, from a turn that failed or was cancelled,
            // isn't the next turn's: a prompt or instructions start anew.
            case .prompt, .instructions: reasoning = nil
            default: break
            }
            let role: OllamaMessage.Role
            let segments: [Transcript.Segment]
            switch entry {
            case .instructions(let instructions):
                role = .system
                segments = instructions.segments
            case .prompt(let prompt):
                role = .user
                segments = prompt.segments
            case .reasoning:
                return nil
            case .response(let response):
                let (text, images) = convertSegmentsToOllama(response.segments)
                // Omit the empty response left by a stopped or tool-only turn.
                if text.isEmpty, images.isEmpty, thinking == nil,
                    response.providerMetadata?[assistantContentMetadataKey] == ""
                {
                    return nil
                }
                return .init(
                    role: .assistant,
                    content: text,
                    thinking: thinking,
                    images: images.isEmpty ? nil : images
                )
            case .toolCalls(let calls):
                return .init(
                    role: .assistant,
                    content: calls.providerMetadata?[assistantContentMetadataKey] ?? "",
                    thinking: thinking,
                    toolCalls: try calls.map { call in
                        try JSONValue(
                            OllamaToolCall(
                                id: call.id,
                                type: "function",
                                function: .init(name: call.toolName, arguments: call.arguments.jsonValue)
                            )
                        )
                    }
                )
            case .toolOutput(let output):
                let (text, images) = convertSegmentsToOllama(output.segments)
                return .init(
                    role: .tool,
                    content: text,
                    images: images.isEmpty ? nil : images,
                    toolName: output.toolName
                )
            }
            let (text, images) = convertSegmentsToOllama(segments)
            return .init(
                role: role,
                content: text,
                thinking: nil,
                images: images.isEmpty ? nil : images
            )
        }
    }
}

private extension Transcript.Reasoning {
    /// Ollama's reasoning, as it streamed.
    static func ollama(_ thinking: String) -> Self {
        .init(origin: .ollama, segments: [.text(.init(content: thinking))])
    }
}

private extension [Transcript.Segment] {
    /// A reasoning entry's text, as it's given back.
    var ollamaText: String? {
        let text = compactMap { segment -> String? in
            if case .text(let text) = segment { return text.content }
            return nil
        }.joined()
        return text.isEmpty ? nil : text
    }
}

/// A prompt as Ollama is sent it, the way a transcript replays one (a user message carries no
/// thinking), added to a response in progress (`pendingPrompts`).
private func ollamaUserMessage(_ prompt: Transcript.Prompt) -> OllamaMessage {
    let (text, images) = convertSegmentsToOllama(prompt.segments)
    return .init(role: .user, content: text, thinking: nil, images: images.isEmpty ? nil : images)
}

private func convertSegmentsToOllama(_ segments: [Transcript.Segment]) -> (String, [String]) {
    var textParts: [String] = []
    var images: [String] = []
    for segment in segments {
        switch segment {
        case .text(let t):
            textParts.append(t.content)
        case .structure(let s):
            textParts.append(s.content.jsonString)
        case .image(let img):
            switch img.attachment.source {
            case .data(let data, _):
                images.append(data.base64EncodedString())
            case .url(let url):
                // Ollama supports base64 images; include URL as text if provided
                textParts.append(url.absoluteString)
            }
        }
    }
    return (textParts.joined(separator: "\n"), images)
}

/// An error reported by Ollama or detected while reading its response.
struct OllamaError: Error, Sendable, CustomStringConvertible {
    static let incompleteResponse = Self(message: "The response ended before Ollama sent done: true.")

    let message: String

    var description: String { "Ollama: \(message)" }
}

/// What Ollama's chat endpoint replies with: a response, or an error it reports instead, as a
/// body or as a line of a stream.
private enum ChatReply: Decodable, Sendable {
    case response(ChatResponse)
    case error(String)

    private enum CodingKeys: String, CodingKey {
        case error
    }

    init(from decoder: any Decoder) throws {
        if let message = try decoder.container(keyedBy: CodingKeys.self).decodeIfPresent(String.self, forKey: .error) {
            self = .error(message)
        } else {
            self = .response(try ChatResponse(from: decoder))
        }
    }

    /// The response, or Ollama's error, thrown.
    func response() throws -> ChatResponse {
        switch self {
        case .response(let response): response
        case .error(let message):
            let error = OllamaError(message: message)
            throw error.asContextSizeError ?? error
        }
    }
}

private struct ChatResponse: Decodable, Sendable {
    let model: String
    let createdAt: Date
    let message: ChatMessageResponse
    let done: Bool
    /// Why the reply ended: `stop`, or `length` at the token limit or when the context is full.
    let doneReason: String?
    let promptEvalCount: Int?
    let evalCount: Int?

    var reportedUsage: ReportedUsage? {
        ReportedUsage(
            input: .init(totalTokenCount: promptEvalCount),
            output: .init(totalTokenCount: evalCount)
        ).normalized
    }

    private enum CodingKeys: String, CodingKey {
        case model
        case createdAt = "created_at"
        case message
        case done
        case doneReason = "done_reason"
        case promptEvalCount = "prompt_eval_count"
        case evalCount = "eval_count"
    }
}

private struct ChatMessageResponse: Decodable, Sendable {
    let role: OllamaMessage.Role
    let content: String?
    /// What a reasoning model reasoned, apart from its answer.
    let thinking: String?
    let toolCalls: [OllamaToolCall]?

    private enum CodingKeys: String, CodingKey {
        case role
        case content
        case thinking
        case toolCalls = "tool_calls"
    }
}

private struct OllamaToolCall: Codable, Sendable {
    let id: String?
    let type: String?
    let function: OllamaToolFunction
}

private struct OllamaToolFunction: Codable, Sendable {
    let name: String
    let arguments: JSONValue?

    private enum CodingKeys: String, CodingKey {
        case name
        case arguments
    }
}
