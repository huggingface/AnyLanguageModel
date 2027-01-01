import EventSource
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

/// A language model that connects to Anthropic's Claude API.
///
/// Use this model to generate text using Claude models from Anthropic.
///
/// ```swift
/// let model = AnthropicLanguageModel(
///     apiKey: "your-api-key",
///     model: "claude-3-5-sonnet-20241022"
/// )
/// ```
///
/// You can also specify beta headers to access experimental features:
///
/// ```swift
/// let model = AnthropicLanguageModel(
///     apiKey: "your-api-key",
///     model: "claude-3-5-sonnet-20241022",
///     betas: ["beta1", "beta2"]
/// )
/// ```
///
/// The Messages API requires a token limit in each request.
/// Without ``GenerationOptions/maximumResponseTokens``, this model asks for at most 1024 tokens,
/// and a response that is cut off at that limit throws
/// ``LanguageModelSession/GenerationError/decodingFailure(_:)``.
/// Set the option for longer answers.
public struct AnthropicLanguageModel: LanguageModel, ProfileRequestIdentifiedLanguageModel {
    /// Custom generation options specific to Anthropic's Claude API.
    ///
    /// Reached through `GenerationOptions[custom: AnthropicLanguageModel.self]`,
    /// an AnyLanguageModel extension.
    ///
    /// Use this type to pass additional parameters that are not part of the
    /// standard ``GenerationOptions``, such as Anthropic-specific sampling
    /// parameters and metadata.
    ///
    /// ```swift
    /// var options = GenerationOptions(temperature: 0.7)
    /// options[custom: AnthropicLanguageModel.self] = .init(
    ///     topP: 0.9,
    ///     topK: 40,
    ///     stopSequences: ["END", "STOP"]
    /// )
    /// ```
    public struct CustomGenerationOptions: AnyLanguageModel.CustomGenerationOptions, Codable {
        /// Use nucleus sampling with probability mass `topP`.
        ///
        /// In nucleus sampling, tokens are sorted by probability and added to a
        /// pool until the cumulative probability exceeds `topP`. A token is then
        /// sampled from the pool. We recommend altering either `temperature` or
        /// `topP`, but not both.
        ///
        /// Recommended range: `0.0` to `1.0`. Defaults to `nil` (not specified).
        public var topP: Double?

        /// Only sample from the top K options for each subsequent token.
        ///
        /// Used to remove "long tail" low probability responses. We recommend
        /// using `topP` instead, or combining `topK` with `topP`.
        ///
        /// Recommended range: `0` to `500`. Defaults to `nil` (not specified).
        public var topK: Int?

        /// Custom text sequences that will cause the model to stop generating.
        ///
        /// Our models will normally stop when they have naturally completed their turn,
        /// which will result in a response `stop_reason` of `"end_turn"`.
        ///
        /// If you want the model to stop generating when it encounters custom strings
        /// of text, you can use the `stop_sequences` parameter. If the model encounters
        /// one of the custom sequences, the response `stop_reason` value will be
        /// `"stop_sequence"` and the response `stop_sequence` value will contain the
        /// matched stop sequence.
        public var stopSequences: [String]?

        /// An object describing metadata about the request.
        public var metadata: Metadata?

        /// How the model should use the provided tools.
        ///
        /// Use ``ToolChoice/tool(name:)`` to make the model call a specific tool.
        /// To let the model choose whether to call tools,
        /// to require a tool call, or to prevent tool calls,
        /// set ``GenerationOptions/toolCallingMode`` instead;
        /// the cases of ``ToolChoice`` for those modes are deprecated.
        ///
        /// When set, it takes precedence over ``GenerationOptions/toolCallingMode``.
        public var toolChoice: ToolChoice?

        /// Configuration for extended thinking.
        ///
        /// When enabled, the model will use internal reasoning before responding,
        /// which can improve performance on complex tasks.
        public var thinking: Thinking?

        /// Specifies the tier of service to use for the request.
        ///
        /// The default is "auto", which will use the priority tier if available
        /// and fall back to standard.
        public var serviceTier: ServiceTier?

        /// Additional parameters to include in the request body.
        ///
        /// These parameters are merged into the top-level request JSON,
        /// allowing you to pass additional options not explicitly modeled.
        public var extraBody: [String: JSONValue]?

        /// How much effort the model should put into the response.
        ///
        /// Higher effort can improve results on difficult tasks but may use more tokens.
        /// Not every model accepts every effort level.
        /// When `nil`, the request omits this option and uses the API's default effort.
        public var effort: Effort?

        // MARK: - Nested Types

        /// Metadata about the request.
        public struct Metadata: Hashable, Codable, Sendable {
            /// An external identifier for the user who is associated with the request.
            ///
            /// This should be a UUID, hash value, or other opaque identifier.
            /// Anthropic may use this ID to help detect abuse. Do not include any
            /// identifying information such as name, email address, or phone number.
            public var userID: String?

            enum CodingKeys: String, CodingKey {
                case userID = "user_id"
            }

            /// Creates metadata for an Anthropic request.
            ///
            /// - Parameter userID: An external identifier for the user.
            public init(userID: String? = nil) {
                self.userID = userID
            }
        }

        /// Controls how the model uses tools.
        ///
        /// Use ``tool(name:)`` to make the model call a specific tool.
        /// The other cases are deprecated
        /// in favor of ``GenerationOptions/toolCallingMode``,
        /// which works with every model that supports tool calling.
        public enum ToolChoice: Hashable, Codable, Sendable {
            /// The model automatically decides whether to use tools.
            @available(*, deprecated, message: "Set `GenerationOptions.toolCallingMode` to `.allowed` instead.")
            case auto

            /// The model must use one of the provided tools.
            @available(*, deprecated, message: "Set `GenerationOptions.toolCallingMode` to `.required` instead.")
            case any

            /// The model must use the specified tool.
            case tool(name: String)

            /// The model will not be allowed to use tools.
            @available(*, deprecated, message: "Set `GenerationOptions.toolCallingMode` to `.disallowed` instead.")
            case disabled

            enum CodingKeys: String, CodingKey {
                case type
                case name
                case disableParallelToolUse = "disable_parallel_tool_use"
            }

            public init(from decoder: any Decoder) throws {
                let container = try decoder.container(keyedBy: CodingKeys.self)
                let type = try container.decode(String.self, forKey: .type)

                if type == "tool" {
                    let name = try container.decode(String.self, forKey: .name)
                    self = .tool(name: name)
                } else {
                    self = Self.decodedDeprecatedCase(type: type)
                }
            }

            public func encode(to encoder: any Encoder) throws {
                var container = encoder.container(keyedBy: CodingKeys.self)

                switch self {
                case .auto:
                    try container.encode("auto", forKey: .type)
                case .any:
                    try container.encode("any", forKey: .type)
                case .tool(let name):
                    try container.encode("tool", forKey: .type)
                    try container.encode(name, forKey: .name)
                case .disabled:
                    try container.encode("none", forKey: .type)
                }
            }
        }

        /// Configuration for extended thinking.
        ///
        /// Enabled thinking requires a token budget, and adaptive thinking must omit it.
        /// Encoding an invalid combination throws `EncodingError.invalidValue`.
        public struct Thinking: Hashable, Codable, Sendable {
            /// The type of thinking to use.
            public var type: ThinkingType

            /// The maximum number of tokens to use for thinking. Omitted for adaptive thinking.
            ///
            /// This budget is the maximum number of tokens the model can use for its
            /// internal reasoning process. Larger budgets can improve response quality
            /// for complex tasks but increase latency and cost.
            public var budgetTokens: Int?

            /// How thinking should be returned by the API.
            ///
            /// Thinking content is exposed as reasoning transcript entries.
            public var display: ThinkingDisplay?

            /// The type of thinking mode.
            public enum ThinkingType: String, Hashable, Codable, Sendable {
                /// Enables extended thinking.
                case enabled
                /// Enables adaptive thinking.
                case adaptive
            }

            /// How thinking should be returned during generation.
            public enum ThinkingDisplay: String, Hashable, Codable, Sendable {
                /// Thinking will be summarized.
                case summarized
                /// No thoughts will be returned.
                case omitted
            }

            enum CodingKeys: String, CodingKey {
                case type
                case budgetTokens = "budget_tokens"
                case display
            }

            public func encode(to encoder: any Encoder) throws {
                switch (type, budgetTokens) {
                case (.enabled, nil), (.adaptive, .some):
                    throw EncodingError.invalidValue(
                        self,
                        .init(
                            codingPath: encoder.codingPath,
                            debugDescription:
                                "Enabled thinking requires a token budget; adaptive thinking must omit it."
                        )
                    )
                default:
                    break
                }

                var container = encoder.container(keyedBy: CodingKeys.self)
                try container.encode(type, forKey: .type)
                try container.encodeIfPresent(budgetTokens, forKey: .budgetTokens)
                try container.encodeIfPresent(display, forKey: .display)
            }

            /// Creates a thinking configuration.
            ///
            /// - Parameters:
            ///   - type: The type of thinking to perform.
            ///   - budgetTokens: The maximum number of tokens to use for thinking. Only required when `type` == `.enabled`.
            ///   - display: The display type for thoughts.
            private init(type: ThinkingType, budgetTokens: Int?, display: ThinkingDisplay?) {
                self.type = type
                self.budgetTokens = budgetTokens
                self.display = display
            }

            /// Creates an enabled thinking configuration with a token budget.
            ///
            /// - Parameter budgetTokens: The maximum number of tokens to use for thinking.
            public init(budgetTokens: Int) {
                self.init(type: .enabled, budgetTokens: budgetTokens, display: nil)
            }

            /// Convenience function for enabling adaptive thinking on supported models.
            public static func adaptive(display: ThinkingDisplay? = nil) -> Thinking {
                Thinking(type: .adaptive, budgetTokens: nil, display: display)
            }

            /// Convenience function for enabling thinking with a token budget on supported models.
            public static func enabled(budgetTokens: Int, display: ThinkingDisplay? = nil) -> Thinking {
                Thinking(type: .enabled, budgetTokens: budgetTokens, display: display)
            }
        }

        /// The tier of service for processing the request.
        public enum ServiceTier: String, Hashable, Codable, Sendable {
            /// Automatically select the best available tier.
            case auto

            /// Standard tier processing.
            case standard

            /// Priority tier processing with faster response times.
            case priority
        }

        /// How much effort the model should put into a task.
        ///
        /// Supported levels vary by model. See the
        /// [Anthropic effort documentation](https://platform.claude.com/docs/en/build-with-claude/effort).
        public enum Effort: String, Hashable, Codable, Sendable {
            /// The highest effort level for the most demanding tasks.
            case max
            /// Extended effort for long-running agentic and coding tasks.
            case extraHigh = "xhigh"
            /// High effort, equivalent to omitting the parameter.
            case high
            /// Moderate effort that balances capability and token usage.
            case medium
            /// Lower effort that prioritizes speed and token efficiency.
            case low
        }

        /// Creates custom generation options for Anthropic's Claude API.
        ///
        /// - Parameters:
        ///   - topP: Use nucleus sampling with this probability mass.
        ///   - topK: Only sample from the top K options for each token.
        ///   - stopSequences: Custom text sequences that will cause the model to stop generating.
        ///   - metadata: An object describing metadata about the request.
        ///   - toolChoice: How the model should use the provided tools.
        ///   - thinking: Configuration for extended thinking.
        ///   - serviceTier: The tier of service to use for the request.
        ///   - extraBody: Additional parameters to include in the request body.
        ///   - effort: How much effort the model should put into the response.
        public init(
            topP: Double? = nil,
            topK: Int? = nil,
            stopSequences: [String]? = nil,
            metadata: Metadata? = nil,
            toolChoice: ToolChoice? = nil,
            thinking: Thinking? = nil,
            serviceTier: ServiceTier? = nil,
            extraBody: [String: JSONValue]? = nil,
            effort: Effort? = nil
        ) {
            self.topP = topP
            self.topK = topK
            self.stopSequences = stopSequences
            self.metadata = metadata
            self.toolChoice = toolChoice
            self.thinking = thinking
            self.serviceTier = serviceTier
            self.extraBody = extraBody
            self.effort = effort
        }
    }
    /// The reason the model is unavailable.
    /// This model is always available.
    public typealias UnavailableReason = Never

    /// The default base URL for Anthropic's API.
    public static let defaultBaseURL = URL(string: "https://api.anthropic.com")!

    /// The default API version for Anthropic's API.
    public static let defaultAPIVersion = "2023-06-01"

    /// The base URL for the API endpoint.
    public let baseURL: URL

    /// The closure providing the API key for authentication.
    private let tokenProvider: @Sendable () -> String

    /// The API version to use for requests.
    public let apiVersion: String

    /// Optional beta version(s) of the API to use.
    public let betas: [String]?

    /// The model identifier to use for generation.
    public let model: String

    /// How long to wait for a streamed response to start. With URLSession, it's how long to
    /// wait for each part of the response, so it applies while the response streams too.
    /// With AsyncHTTPClient's shared client, that wait is 180 seconds, or this long if it's longer.
    public let responseStartTimeout: Duration?

    private let transport: any HTTPTransport
    let profileRequestIdentity = UUID()

    /// Creates an Anthropic language model.
    ///
    /// - Parameters:
    ///   - baseURL: The base URL for the API endpoint. Defaults to Anthropic's official API.
    ///   - apiKey: Your Anthropic API key or a closure that returns it.
    ///   - apiVersion: The API version to use for requests. Defaults to `2023-06-01`.
    ///   - betas: Optional beta version(s) of the API to use.
    ///   - model: The model identifier (for example, "claude-3-5-sonnet-20241022").
    ///   - responseStartTimeout: How long to wait for a streamed response to start, or `nil`, the
    ///     default, for the transport to decide: a URL session waits as its configuration says, and
    ///     AsyncHTTPClient up to 180 seconds. On Linux, a URL session waits whole seconds, so it
    ///     rounds up to the next one.
    ///   - transport: How it sends its requests: by default ``makeDefaultTransport()``.
    public init(
        baseURL: URL = defaultBaseURL,
        apiKey tokenProvider: @escaping @autoclosure @Sendable () -> String,
        apiVersion: String = defaultAPIVersion,
        betas: [String]? = nil,
        model: String,
        responseStartTimeout: Duration? = nil,
        transport: any HTTPTransport = makeDefaultTransport(),
    ) {
        var baseURL = baseURL
        if !baseURL.path.hasSuffix("/") {
            baseURL = baseURL.appendingPathComponent("")
        }

        self.baseURL = baseURL
        self.tokenProvider = tokenProvider
        self.apiVersion = apiVersion
        self.betas = betas
        self.model = model
        self.responseStartTimeout = responseStartTimeout
        self.transport = transport
    }

    /// Creates a model that sends its requests with `session`.
    @available(*, deprecated, renamed: "init(baseURL:apiKey:apiVersion:betas:model:transport:)")
    public init(
        baseURL: URL = defaultBaseURL,
        apiKey tokenProvider: @escaping @autoclosure @Sendable () -> String,
        apiVersion: String = defaultAPIVersion,
        betas: [String]? = nil,
        model: String,
        session: HTTPSession
    ) {
        self.init(
            baseURL: baseURL,
            apiKey: tokenProvider(),
            apiVersion: apiVersion,
            betas: betas,
            model: model,
            transport: session
        )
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
        let url = baseURL.appendingPathComponent("v1/messages")
        let headers = buildHeaders()
        let responseSchema = type == String.self ? nil : try convertResponseSchemaToAnthropicFormat(schema)
        var entries: [Transcript.Entry] = []
        var usage = RequestsUsage()
        var earlierText = ""
        var inFlightMessages: [AnthropicMessage] = []
        let toolRounds = session.toolRoundLimit(for: "Anthropic", options: options)

        while true {
            // A transport may not stop for cancellation, so check before each request.
            try Task.checkCancellation()
            let completedEntries = entries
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
            let anthropicTools: [AnthropicTool] = try requestContext.tools.map {
                try convertToolToAnthropicFormat($0)
            }
            let params = try createMessageParams(
                model: model,
                system: requestContext.transcript.anthropicSystem,
                messages: try anthropicMessages(
                    from: requestContext.transcript.saying(schemaInstructions),
                    replacing: entries,
                    with: inFlightMessages,
                    hasDynamicProfile: requestContext.hasDynamicProfile
                ),
                tools: anthropicTools.isEmpty ? nil : anthropicTools,
                responseSchema: responseSchema,
                options: requestContext.options
            )
            let message: AnthropicMessageResponse = try await transport.fetch(
                HTTPRequest(method: .post, url: url, headerFields: headers),
                body: try encodeRequestBody(params)
            )
            usage.add(message.usage?.reportedUsage)

            let reasoningEntries: [Transcript.Entry] = message.content.compactMap { block in
                switch block {
                case .thinking(let thinking): return .reasoning(thinking.transcriptReasoning())
                case .redactedThinking(let redacted): return .reasoning(redacted.transcriptReasoning())
                default: return nil
                }
            }
            entries.append(contentsOf: reasoningEntries)
            let roundText = message.content.compactMap { block -> String? in
                if case .text(let text) = block { return text.text }
                return nil
            }.joined()
            let toolUses: [AnthropicToolUse] = message.content.compactMap { block in
                if case .toolUse(let use) = block { return use }
                return nil
            }
            try requireAnswer(
                generating: type,
                text: roundText,
                hasToolUse: !toolUses.isEmpty,
                stopReason: message.stopReason,
                options: requestContext.options
            )
            if !toolUses.isEmpty {
                try session.recordToolRound(toolRounds, completed: completedEntries)
                try await session.profileDidProduceEntries(
                    reasoningEntries,
                    requestContext: requestContext,
                    currentRoundEntries: entries
                )
                let (callsEntry, resolution) = try await resolveToolUses(
                    toolUses,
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
                        provider: "Anthropic",
                        transcriptEntries: entries,
                        requests: usage,
                        providerMetadata: stoppedResponseContentMetadata
                    )
                case .invocations(let invocations):
                    entries.append(.toolCalls(callsEntry))
                    for invocation in invocations {
                        entries.append(.toolOutput(invocation.output))
                    }
                    inFlightMessages.append(.init(role: .assistant, content: message.content))
                    let results: [AnthropicContent] = try invocations.map { invocation in
                        .toolResult(
                            .init(
                                toolUseId: invocation.call.id,
                                content: try convertSegmentsToAnthropicContent(
                                    invocation.output.segments,
                                    isToolOutput: true
                                )
                            )
                        )
                    }
                    inFlightMessages.append(.init(role: .user, content: results))
                    for prompt in try await pendingPrompts(in: session) {
                        entries.append(.prompt(prompt))
                        inFlightMessages.append(try anthropicUserMessage(prompt))
                    }
                    if type == String.self {
                        earlierText += roundText
                    }
                    continue
                }
            }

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
            let rawContent = try GeneratedContent(json: text)
            return .init(
                content: try Content(rawContent),
                rawContent: rawContent,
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
        let url = baseURL.appendingPathComponent("v1/messages")

        let stream: AsyncThrowingStream<LanguageModelSession.ResponseStream<Content>.Snapshot, any Error> = .init {
            continuation in
            let task = Task { @Sendable in
                var state = StreamingResponseState<Content>()
                do {
                    let headers = buildHeaders()
                    let responseSchema =
                        type == String.self ? nil : try convertResponseSchemaToAnthropicFormat(schema)
                    var inFlightMessages: [AnthropicMessage] = []
                    let toolRounds = session.toolRoundLimit(for: "Anthropic", options: options)
                    while true {
                        try Task.checkCancellation()
                        let completedEntries = state.entries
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
                        let anthropicTools: [AnthropicTool] = try requestContext.tools.map {
                            try convertToolToAnthropicFormat($0)
                        }
                        let messages = try anthropicMessages(
                            from: requestContext.transcript.saying(schemaInstructions),
                            replacing: state.entries,
                            with: inFlightMessages,
                            hasDynamicProfile: requestContext.hasDynamicProfile
                        )
                        var params = try createMessageParams(
                            model: model,
                            system: requestContext.transcript.anthropicSystem,
                            messages: messages,
                            tools: anthropicTools.isEmpty ? nil : anthropicTools,
                            responseSchema: responseSchema,
                            options: requestContext.options
                        )
                        params["stream"] = .bool(true)
                        let body = try encodeRequestBody(params)
                        let events: AsyncThrowingStream<AnthropicStreamEvent, any Error> =
                            transport.fetchEventStream(
                                HTTPRequest(method: .post, url: url, headerFields: headers),
                                body: body,
                                timeout: responseStartTimeout
                            )
                        var blocks: [Int: AnthropicStreamBlock] = [:]
                        var stopReason: String?
                        var isStopped = false
                        var lastSnapshot: LanguageModelSession.ResponseStream<Content>.Snapshot?

                        func metadata(roundText: String) -> [String: String]? {
                            guard type == String.self else { return nil }
                            return responseContentMetadata(state.responseText, roundText: roundText)
                        }

                        func snapshot(roundText: String? = nil) -> LanguageModelSession.ResponseStream<Content>
                            .Snapshot?
                        {
                            if type == String.self {
                                return state.snapshot(providerMetadata: metadata(roundText: roundText ?? state.text))
                            }
                            guard
                                var snapshot: LanguageModelSession.ResponseStream<Content>.Snapshot =
                                    try? partialSnapshot(from: state.text)
                            else { return nil }
                            snapshot.requests = state.requests
                            snapshot.transcriptEntries = ArraySlice(state.entries)
                            return snapshot
                        }

                        responseEvents: for try await event in events {
                            switch event {
                            case .contentBlockStart(let start):
                                blocks[start.index] = AnthropicStreamBlock(start.contentBlock)
                                if start.contentBlock.type == "text", let text = start.contentBlock.text, !text.isEmpty
                                {
                                    state.text += text
                                    if let current = snapshot() {
                                        lastSnapshot = current
                                        continuation.yield(current)
                                    }
                                } else if let reasoning = blocks[start.index]?.reasoningEntry {
                                    state.entries.append(.reasoning(reasoning))
                                    if let current = snapshot() { lastSnapshot = current; continuation.yield(current) }
                                }
                            case .contentBlockDelta(let delta):
                                switch delta.delta {
                                case .textDelta(let textDelta):
                                    state.text += textDelta.text
                                    blocks[delta.index]?.text += textDelta.text
                                    if let snapshot = snapshot() {
                                        lastSnapshot = snapshot
                                        continuation.yield(snapshot)
                                    }
                                case .inputJsonDelta(let input):
                                    blocks[delta.index]?.arguments += input.partialJson
                                case .thinkingDelta(let thinking):
                                    blocks[delta.index]?.thinking += thinking.thinking
                                    if let reasoning = blocks[delta.index]?.reasoningEntry,
                                        let index = state.entries.firstIndex(where: { $0.id == reasoning.id })
                                    {
                                        state.entries[index] = .reasoning(reasoning)
                                    }
                                    if let current = snapshot() { lastSnapshot = current; continuation.yield(current) }
                                case .signatureDelta(let signature):
                                    blocks[delta.index]?.signature += signature.signature
                                    if let reasoning = blocks[delta.index]?.reasoningEntry,
                                        let index = state.entries.firstIndex(where: { $0.id == reasoning.id })
                                    {
                                        state.entries[index] = .reasoning(reasoning)
                                    }
                                    if let current = snapshot() { lastSnapshot = current; continuation.yield(current) }
                                case .ignored:
                                    break
                                }
                            case .messageStart(let start):
                                stopReason = start.message.stopReason ?? stopReason
                                state.usage.merge(start.message.usage?.reportedUsage)
                            case .messageDelta(let delta):
                                stopReason = delta.delta.stopReason ?? stopReason
                                state.usage.merge(delta.usage?.reportedUsage)
                                if delta.usage?.reportedUsage != nil {
                                    if var current = lastSnapshot {
                                        current.requests = state.requests
                                        lastSnapshot = current
                                        continuation.yield(current)
                                    } else if let current = state.snapshot(
                                        providerMetadata: metadata(roundText: state.text)
                                    ) {
                                        lastSnapshot = current
                                        continuation.yield(current)
                                    }
                                }
                            case .messageStop:
                                isStopped = true
                                if lastSnapshot == nil, !state.usage.isEmpty,
                                    let snapshot = state.snapshot(providerMetadata: metadata(roundText: state.text))
                                {
                                    continuation.yield(snapshot)
                                }
                                break responseEvents
                            case .contentBlockStop, .ping, .ignored:
                                break
                            }
                        }
                        // Only a round with a client tool call sends its server-tool blocks back,
                        // so without one, a cut-off server-tool input doesn't fail the round.
                        let hasToolUse = blocks.values.contains { $0.start.type == "tool_use" }
                        try requireAnswer(
                            generating: type,
                            text: state.text,
                            hasToolUse: hasToolUse,
                            stopReason: stopReason,
                            options: requestContext.options
                        )
                        // Without its end, the stream may have lost a call's arguments, even all of them.
                        if hasToolUse, stopReason == nil, !isStopped {
                            throw incompleteReplyError(provider: "Anthropic", reason: "the stream ended early")
                        }
                        let content = try blocks.sorted { $0.key < $1.key }.compactMap { _, block in
                            hasToolUse || block.start.raw == nil ? try block.content() : nil
                        }
                        let toolUses = content.compactMap { block -> AnthropicToolUse? in
                            if case .toolUse(let use) = block { return use }
                            return nil
                        }
                        guard !toolUses.isEmpty else { break }
                        try Task.checkCancellation()
                        try session.recordToolRound(toolRounds, completed: completedEntries)
                        try await session.profileDidProduceEntries(
                            state.entries,
                            requestContext: requestContext,
                            currentRoundEntries: state.entries
                        )
                        let (callsEntry, resolution) = try await resolveToolUses(
                            toolUses,
                            requestContext: requestContext,
                            currentRoundEntries: state.entries,
                            providerMetadata: assistantContentMetadata(state.text),
                            session: session
                        )
                        switch resolution {
                        case .stop:
                            state.entries.append(.toolCalls(callsEntry))
                            continuation.yield(
                                try state.stoppedSnapshot(
                                    provider: "Anthropic",
                                    providerMetadata: metadata(roundText: "")
                                )
                            )
                            continuation.finish()
                            return
                        case .invocations(let invocations):
                            inFlightMessages.append(.init(role: .assistant, content: content))
                            state.entries.append(.toolCalls(callsEntry))
                            var results: [AnthropicContent] = []
                            for invocation in invocations {
                                state.entries.append(.toolOutput(invocation.output))
                                results.append(
                                    .toolResult(
                                        .init(
                                            toolUseId: invocation.call.id,
                                            content: try convertSegmentsToAnthropicContent(
                                                invocation.output.segments,
                                                isToolOutput: true
                                            )
                                        )
                                    )
                                )
                            }
                            inFlightMessages.append(.init(role: .user, content: results))
                            for prompt in try await pendingPrompts(in: session) {
                                state.entries.append(.prompt(prompt))
                                inFlightMessages.append(try anthropicUserMessage(prompt))
                            }
                        }
                        // The tool calls now carry this round's text.
                        if let snapshot = snapshot(roundText: "") { continuation.yield(snapshot) }
                        state.beginNextRound()
                    }

                    continuation.finish()
                } catch {
                    // message_start can report usage before the first snapshot.
                    RequestUsageChannel.countBeforeThrowing(state.requests)
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }

        return LanguageModelSession.ResponseStream(stream: stream)
    }

    private func buildHeaders() -> HTTPFields {
        var headers: HTTPFields = [
            .anthropicAPIKey: tokenProvider(),
            .anthropicVersion: apiVersion,
        ]

        if let betas = betas, !betas.isEmpty {
            headers[.anthropicBeta] = betas.joined(separator: ",")
        }

        return headers
    }
}

// MARK: - Deprecated Tool Choices

/// Creates the deprecated cases of the Anthropic tool choice for its decoder.
///
/// Swift warns wherever code creates a deprecated enum case,
/// except in a deprecated declaration.
/// The decoder must still create these cases,
/// so it calls a deprecated witness through this protocol's requirement,
/// which Swift doesn't report.
private protocol AnthropicDeprecatedToolChoices {
    /// Returns the deprecated case for a `type` value other than `"tool"`.
    static func deprecatedCase(type: String) -> Self
}

extension AnthropicDeprecatedToolChoices {
    /// Returns the deprecated case for a `type` value other than `"tool"`,
    /// without a deprecation warning.
    static func decodedDeprecatedCase(type: String) -> Self {
        deprecatedCase(type: type)
    }
}

extension AnthropicLanguageModel.CustomGenerationOptions.ToolChoice: AnthropicDeprecatedToolChoices {
    @available(*, deprecated)
    fileprivate static func deprecatedCase(type: String) -> Self {
        switch type {
        case "any": .any
        case "none": .disabled
        // An unknown type decodes as `auto`.
        default: .auto
        }
    }
}

// MARK: - Conversions

private func createMessageParams(
    model: String,
    system: String?,
    messages: [AnthropicMessage],
    tools: [AnthropicTool]?,
    responseSchema: JSONSchema?,
    options: GenerationOptions
) throws -> [String: JSONValue] {
    var params: [String: JSONValue] = [
        "model": .string(model),
        "messages": try JSONValue(messages),
        "max_tokens": .int(options.maximumResponseTokens ?? 1024),
    ]

    if let system {
        params["system"] = .string(system)
    }
    if let tools, !tools.isEmpty {
        params["tools"] = try JSONValue(tools)
        // Sent only with tools. A custom `toolChoice` or `extraBody` overrides it below.
        if let toolCallingMode = options.toolCallingMode {
            let type =
                switch toolCallingMode.kind {
                case .allowed: "auto"
                case .required: "any"
                case .disallowed: "none"
                }
            params["tool_choice"] = .object(["type": .string(type)])
        }
    }
    if let responseSchema {
        // Structured outputs: https://platform.claude.com/docs/en/build-with-claude/structured-outputs
        let schemaValue = try JSONValue(responseSchema)
        if case .object(let schemaObject) = schemaValue, schemaObject.isEmpty {
            // Anthropic rejects empty schemas; omit output_config in this case.
        } else {
            params["output_config"] = .object(
                [
                    "format": .object(
                        [
                            "type": .string("json_schema"),
                            "schema": schemaValue,
                        ]
                    )
                ]
            )
        }
    }
    if let temperature = options.temperature {
        params["temperature"] = .double(temperature)
    }

    // Apply Anthropic-specific custom options
    if let customOptions = options[custom: AnthropicLanguageModel.self] {
        if let topP = customOptions.topP {
            params["top_p"] = .double(topP)
        }
        if let topK = customOptions.topK {
            params["top_k"] = .int(topK)
        }
        if let stopSequences = customOptions.stopSequences, !stopSequences.isEmpty {
            params["stop_sequences"] = .array(stopSequences.map { .string($0) })
        }
        if let metadata = customOptions.metadata {
            var metadataObject: [String: JSONValue] = [:]
            if let userID = metadata.userID {
                metadataObject["user_id"] = .string(userID)
            }
            if !metadataObject.isEmpty {
                params["metadata"] = .object(metadataObject)
            }
        }
        if let toolChoice = customOptions.toolChoice {
            switch toolChoice {
            case .auto:
                params["tool_choice"] = .object(["type": .string("auto")])
            case .any:
                params["tool_choice"] = .object(["type": .string("any")])
            case .tool(let name):
                params["tool_choice"] = .object([
                    "type": .string("tool"),
                    "name": .string(name),
                ])
            case .disabled:
                params["tool_choice"] = .object(["type": .string("none")])
            }
        }
        if let serviceTier = customOptions.serviceTier {
            params["service_tier"] = .string(serviceTier.rawValue)
        }
        if let effort = customOptions.effort {
            // Preserve the structured output format when adding effort.
            var outputConfig = params["output_config"]?.objectValue ?? [:]
            outputConfig["effort"] = .string(effort.rawValue)
            params["output_config"] = .object(outputConfig)
        }
        if let thinking = customOptions.thinking {
            params["thinking"] = try JSONValue(thinking)
        }
        // Merge custom extraBody into the request
        if let extraBody = customOptions.extraBody {
            for (key, value) in extraBody {
                params[key] = value
            }
        }
    }

    return params
}

// MARK: - Tool Invocation Handling

private func anthropicMessages(
    from transcript: Transcript,
    replacing currentRoundEntries: [Transcript.Entry],
    with continuation: [AnthropicMessage],
    hasDynamicProfile: Bool
) throws -> [AnthropicMessage] {
    try toolContinuationMessages(
        from: transcript,
        replacing: currentRoundEntries,
        with: continuation,
        hasDynamicProfile: hasDynamicProfile,
        convert: { try $0.toAnthropicMessages() }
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

private func partialSnapshot<Content: Generable>(
    from accumulatedText: String
) throws -> LanguageModelSession.ResponseStream<Content>.Snapshot {
    let raw = try GeneratedContent(json: accumulatedText)
    let content = try Content.PartiallyGenerated(raw)
    return .init(content: content, rawContent: raw)
}

/// Converts the schema of a structured response to the JSON Schema that Anthropic accepts.
///
/// Structured outputs return a 400 error for the bounds of numbers and for array counts,
/// except a `minItems` of 0 or 1:
/// https://platform.claude.com/docs/en/build-with-claude/structured-outputs/schema-rules
/// The description of a value has its other constraints instead,
/// in the form that Anthropic's Python and TypeScript SDKs use.
/// A tool's schema keeps them: for tools, the rules apply only with `strict: true`.
private func convertResponseSchemaToAnthropicFormat(_ schema: GenerationSchema) throws -> JSONSchema {
    try GenerationSchema(
        root: schema.root.describingUnsupportedConstraints(),
        defs: schema.defs.mapValues { $0.describingUnsupportedConstraints() }
    ).inlinedJSONSchema()
}

extension GenerationSchema.Node {
    /// Returns this node with each constraint that Anthropic's structured outputs reject
    /// moved to the description of the value it constrains.
    fileprivate func describingUnsupportedConstraints() -> Self {
        switch self {
        case .object(var object):
            object.properties = object.properties.mapValues { $0.describingUnsupportedConstraints() }
            return .object(object)
        case .array(var array):
            array.items = array.items.describingUnsupportedConstraints()
            let minItems = array.minItems.flatMap { $0 > 1 ? $0 : nil }
            array.description = appendConstraints(
                [("minItems", minItems.map(String.init)), ("maxItems", array.maxItems.map(String.init))],
                to: array.description
            )
            if minItems != nil { array.minItems = nil }
            array.maxItems = nil
            return .array(array)
        case .number(.integer(let description, let bounds)):
            let constraints = [
                ("minimum", bounds.minimum.map(String.init)), ("maximum", bounds.maximum.map(String.init)),
            ]
            return .number(
                .integer(description: appendConstraints(constraints, to: description), bounds: .unbounded)
            )
        case .number(.floatingPoint(let description, let bounds)):
            let constraints = [
                ("minimum", bounds.minimum.map { "\($0)" }), ("maximum", bounds.maximum.map { "\($0)" }),
            ]
            return .number(
                .floatingPoint(description: appendConstraints(constraints, to: description), bounds: .unbounded)
            )
        case .anyOf(let choices):
            return .anyOf(choices.map { $0.describingUnsupportedConstraints() })
        case .string, .boolean, .null, .ref:
            return self
        }
    }
}

/// Adds the constraints that have a value to a description, such as `{minimum: 1, maximum: 5}`.
private func appendConstraints(_ constraints: [(name: String, value: String?)], to description: String?) -> String? {
    let listed = constraints.compactMap { name, value in value.map { "\(name): \($0)" } }
    guard !listed.isEmpty else { return description }
    let text = "{\(listed.joined(separator: ", "))}"
    guard let description, !description.isEmpty else { return text }
    return "\(description)\n\n\(text)"
}

private func resolveToolUses(
    _ toolUses: [AnthropicToolUse],
    requestContext: LanguageModelSession.RequestContext,
    currentRoundEntries: [Transcript.Entry],
    providerMetadata: [String: String]?,
    session: LanguageModelSession
) async throws -> (calls: Transcript.ToolCalls, outcome: ToolResolutionOutcome) {
    var transcriptCalls: [Transcript.ToolCall] = []
    transcriptCalls.reserveCapacity(toolUses.count)
    for use in toolUses {
        let args = GeneratedContent(.object(use.input ?? [:]))
        let callID = use.id
        transcriptCalls.append(
            Transcript.ToolCall(
                id: callID,
                toolName: use.name,
                arguments: args
            )
        )
    }

    let callsEntry = Transcript.ToolCalls(transcriptCalls, providerMetadata: providerMetadata)
    let entries = currentRoundEntries + [.toolCalls(callsEntry)]
    switch try await session.resolveProfileToolCalls(
        transcriptCalls,
        requestContext: requestContext,
        currentRoundEntries: entries
    ) {
    case .stop(let calls):
        return (callsEntry, .stop(calls: calls))
    case .invocations(let invocations):
        return (callsEntry, .invocations(invocations.map { .init(call: $0.call, output: $0.output) }))
    }
}

/// A prompt as Anthropic is sent it: in a transcript's history, and added to a response in
/// progress (`pendingPrompts`), in the same form.
private func anthropicUserMessage(_ prompt: Transcript.Prompt) throws -> AnthropicMessage {
    .init(role: .user, content: try convertSegmentsToAnthropicContent(prompt.segments))
}

// Convert our GenerationSchema into Anthropic's expected JSON Schema payload
private func convertToolToAnthropicFormat(_ tool: any Tool) throws -> AnthropicTool {
    let schema = try tool.parameters.inlinedJSONSchema()
    return AnthropicTool(name: tool.name, description: tool.description, inputSchema: schema)
}

// MARK: - Supporting Types

extension Transcript {
    /// The text of the transcript's instructions, for the top-level `system` field,
    /// or `nil` if it has none.
    ///
    /// The Messages API has no `system` role, so instructions don't go in `messages`.
    /// The field takes only text, so image segments are left out.
    /// Each instructions entry is kept, in order.
    fileprivate var anthropicSystem: String? {
        let text = compactMap { entry -> String? in
            guard case .instructions(let instructions) = entry else { return nil }
            return instructions.segments.compactMap { segment -> String? in
                switch segment {
                case .text(let text): text.content
                case .structure(let structure): structure.content.jsonString
                case .image: nil
                }
            }.joined(separator: "\n")
        }.filter { !$0.isEmpty }.joined(separator: "\n")
        return text.isEmpty ? nil : text
    }

    fileprivate func toAnthropicMessages() throws -> [AnthropicMessage] {
        var messages = [AnthropicMessage]()
        func appendAssistant(_ content: [AnthropicContent]) {
            if let last = messages.last, last.role == .assistant {
                messages[messages.count - 1] = .init(role: .assistant, content: last.content + content)
            } else {
                messages.append(.init(role: .assistant, content: content))
            }
        }
        for item in replayEntries {
            switch item {
            case .instructions:
                // Sent in the top-level `system` field; see `anthropicSystem`.
                continue
            case .prompt(let prompt):
                messages.append(try anthropicUserMessage(prompt))
            case .reasoning(let reasoning):
                guard reasoning.origin == .anthropic else {
                    // Foreign reasoning remains display history, not Anthropic replay state.
                    continue
                }
                // A server compatible with Anthropic's, such as llama-server,
                // can sign its thinking with an empty signature,
                // which goes back as it came.
                // A missing signature, or redacted thinking without its data, can't.
                guard let data = reasoning.signature, let signature = String(data: data, encoding: .utf8) else {
                    throw Transcript.ReasoningReplayError.invalidSignature
                }
                if reasoning.metadata["isRedacted"] == GeneratedContent(true) {
                    guard !signature.isEmpty else { throw Transcript.ReasoningReplayError.invalidSignature }
                    appendAssistant([.redactedThinking(.init(data: signature))])
                    continue
                }
                let text = try reasoning.segments.map { segment -> String in
                    guard case .text(let text) = segment else {
                        throw Transcript.ReasoningReplayError.unsupportedSegment
                    }
                    return text.content
                }.joined()
                appendAssistant([.thinking(.init(thinking: text, signature: signature))])
            case .response(let response):
                // Anthropic rejects text blocks without non-whitespace text,
                // such as the empty response of a turn that only called tools.
                let content = try convertSegmentsToAnthropicContent(response.segments).filter { block in
                    guard case .text(let text) = block else { return true }
                    return !text.text.allSatisfy(\.isWhitespace)
                }
                guard !content.isEmpty else { continue }
                appendAssistant(content)
            case .toolCalls(let toolCalls):
                if let text = toolCalls.providerMetadata?[assistantContentMetadataKey], !text.allSatisfy(\.isWhitespace)
                {
                    appendAssistant([.text(.init(text: text))])
                }
                // Add assistant message with tool use blocks
                let toolUseBlocks: [AnthropicContent] = toolCalls.map { call in
                    let input = call.arguments.jsonValue.objectValue ?? [:]
                    return .toolUse(
                        AnthropicToolUse(
                            id: call.id,
                            name: call.toolName,
                            input: input
                        )
                    )
                }
                appendAssistant(toolUseBlocks)
            case .toolOutput(let toolOutput):
                // Coalesce consecutive tool outputs into a single user message so every
                // tool_use in a parallel round has its tool_result in the immediately
                // following user message, matching in-flight tool continuation.
                let result: AnthropicContent = .toolResult(
                    AnthropicToolResult(
                        toolUseId: toolOutput.id,
                        content: try convertSegmentsToAnthropicContent(
                            toolOutput.segments,
                            isToolOutput: true
                        )
                    )
                )
                if let last = messages.last,
                    last.role == .user,
                    !last.content.isEmpty,
                    last.content.allSatisfy({
                        if case .toolResult = $0 { true } else { false }
                    })
                {
                    messages[messages.count - 1] = .init(role: .user, content: last.content + [result])
                } else {
                    messages.append(.init(role: .user, content: [result]))
                }
            }
        }
        return messages
    }
}

private struct AnthropicTool: Codable, Sendable {
    let name: String
    let description: String
    let inputSchema: JSONSchema

    enum CodingKeys: String, CodingKey {
        case name
        case description
        case inputSchema = "input_schema"
    }
}

private struct AnthropicMessage: Codable, Sendable {
    enum Role: String, Codable, Sendable { case user, assistant }

    let role: Role
    let content: [AnthropicContent]
}

private enum AnthropicContent: Codable, Sendable {
    case text(AnthropicText)
    case image(AnthropicImage)
    case toolUse(AnthropicToolUse)
    case toolResult(AnthropicToolResult)
    case thinking(AnthropicThinking)
    case redactedThinking(AnthropicRedactedThinking)
    case other(JSONValue)

    enum CodingKeys: String, CodingKey { case type }

    init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let type = try container.decode(String.self, forKey: .type)
        switch type {
        case "text":
            self = .text(try AnthropicText(from: decoder))
        case "image":
            self = .image(try AnthropicImage(from: decoder))
        case "tool_use":
            self = .toolUse(try AnthropicToolUse(from: decoder))
        case "tool_result":
            self = .toolResult(try AnthropicToolResult(from: decoder))
        case "thinking":
            self = .thinking(try AnthropicThinking(from: decoder))
        case "redacted_thinking":
            self = .redactedThinking(try AnthropicRedactedThinking(from: decoder))
        default:
            // Preserve server-tool and future block types (such as `server_tool_use`,
            // `web_search_tool_result`, and `compaction`) so decoding succeeds and
            // in-flight tool continuation sends them back.
            // A streamed block keeps only its start and its input deltas.
            self = .other(try JSONValue(from: decoder))
        }
    }

    func encode(to encoder: any Encoder) throws {
        switch self {
        case .text(let t): try t.encode(to: encoder)
        case .image(let i): try i.encode(to: encoder)
        case .toolUse(let u): try u.encode(to: encoder)
        case .toolResult(let r): try r.encode(to: encoder)
        case .thinking(let h): try h.encode(to: encoder)
        case .redactedThinking(let value): try value.encode(to: encoder)
        case .other(let value): try value.encode(to: encoder)
        }
    }
}

private struct AnthropicRedactedThinking: Codable, Sendable {
    let type: String
    let data: String
    init(data: String) { self.type = "redacted_thinking"; self.data = data }
    func transcriptReasoning(id: String = UUID().uuidString) -> Transcript.Reasoning {
        .init(
            id: id,
            origin: .anthropic,
            metadata: ["isRedacted": GeneratedContent(true)],
            segments: [],
            signature: Data(data.utf8)
        )
    }
}

private struct AnthropicThinking: Codable, Sendable {
    let type: String
    let thinking: String
    let signature: String

    init(thinking: String, signature: String) {
        self.type = "thinking"
        self.thinking = thinking
        self.signature = signature
    }
}

private struct AnthropicText: Codable, Sendable {
    let type: String
    let text: String

    init(text: String) {
        self.type = "text"
        self.text = text
    }
}

private struct AnthropicImage: Codable, Sendable {
    struct Source: Codable, Sendable {
        let type: String
        let mediaType: String?
        let data: String?
        let url: String?

        enum CodingKeys: String, CodingKey {
            case type
            case mediaType = "media_type"
            case data
            case url
        }
    }

    let type: String
    let source: Source

    init(base64Data: String, mimeType: String) {
        self.type = "image"
        self.source = Source(type: "base64", mediaType: mimeType, data: base64Data, url: nil)
    }

    init(url: String) {
        self.type = "image"
        self.source = Source(type: "url", mediaType: nil, data: nil, url: url)
    }
}

private extension AnthropicThinking {
    /// The thinking as a transcript entry.
    ///
    /// A block that the server has signed keeps its signature, even an empty one,
    /// which llama-server sends;
    /// a streamed block that isn't signed yet has none.
    func transcriptReasoning(id: String = UUID().uuidString, isSigned: Bool = true) -> Transcript.Reasoning {
        .init(
            id: id,
            origin: .anthropic,
            segments: [.text(.init(id: id + ":text", content: thinking))],
            signature: isSigned ? Data(signature.utf8) : nil
        )
    }
}

private func convertSegmentsToAnthropicContent(
    _ segments: [Transcript.Segment],
    isToolOutput: Bool = false
) throws -> [AnthropicContent] {
    var blocks: [AnthropicContent] = []
    blocks.reserveCapacity(segments.count)
    for segment in segments {
        switch segment {
        case .text(let t):
            blocks.append(.text(AnthropicText(text: t.content)))
        case .structure(let s):
            blocks.append(.text(AnthropicText(text: s.content.jsonString)))
        case .image(let img):
            switch img.attachment.source {
            case .url(let url):
                if url.isFileURL {
                    let mimeType: String
                    switch url.pathExtension.lowercased() {
                    case "jpg", "jpeg": mimeType = "image/jpeg"
                    case "png": mimeType = "image/png"
                    case "gif": mimeType = "image/gif"
                    case "webp": mimeType = "image/webp"
                    default:
                        if isToolOutput {
                            blocks.append(.text(AnthropicText(text: "<image>")))
                            continue
                        }
                        throw AnthropicImageAttachmentError.unsupportedImageType(url)
                    }
                    blocks.append(
                        .image(
                            AnthropicImage(
                                base64Data: try Data(contentsOf: url).base64EncodedString(),
                                mimeType: mimeType
                            )
                        )
                    )
                } else {
                    blocks.append(.image(AnthropicImage(url: url.absoluteString)))
                }
            case .data(let data, let givenType):
                let mimeType = normalizedImageMIMEType(givenType)
                if isToolOutput && !["image/jpeg", "image/png", "image/gif", "image/webp"].contains(mimeType) {
                    blocks.append(.text(AnthropicText(text: "<image>")))
                    continue
                }
                blocks.append(.image(AnthropicImage(base64Data: data.base64EncodedString(), mimeType: mimeType)))
            }
        }
    }
    return blocks
}

private enum AnthropicImageAttachmentError: LocalizedError {
    case unsupportedImageType(URL)

    var errorDescription: String? {
        switch self {
        case .unsupportedImageType(let url):
            "Anthropic image attachments support PNG, JPEG, GIF, and WebP files; cannot determine a supported MIME type for \(url.lastPathComponent)."
        }
    }
}

private struct AnthropicToolUse: Codable, Sendable {
    let type: String
    let id: String
    let name: String
    let input: [String: JSONValue]?

    init(id: String, name: String, input: [String: JSONValue]?) {
        self.type = "tool_use"
        self.id = id
        self.name = name
        self.input = input
    }
}

private struct AnthropicToolResult: Codable, Sendable {
    let type: String
    let toolUseId: String
    let content: [AnthropicContent]

    enum CodingKeys: String, CodingKey {
        case type
        case toolUseId = "tool_use_id"
        case content
    }

    init(toolUseId: String, content: [AnthropicContent]) {
        self.type = "tool_result"
        self.toolUseId = toolUseId
        self.content = content
    }
}

private struct AnthropicMessageResponse: Codable, Sendable {
    let id: String
    let type: String
    let role: String
    let content: [AnthropicContent]
    let model: String
    let stopReason: String?
    let usage: AnthropicUsage?

    enum CodingKeys: String, CodingKey {
        case id, type, role, content, model, usage
        case stopReason = "stop_reason"
    }
}

/// Whether the caller set the token limit that the API requires in each request.
private func setsMaxTokens(_ options: GenerationOptions) -> Bool {
    options.maximumResponseTokens != nil
        || options[custom: AnthropicLanguageModel.self]?.extraBody?["max_tokens"] != nil
}

/// Throws an error that names the stop reason
/// if a round ended abnormally and the part that arrived isn't usable.
///
/// Claude gives `tool_use` when it wants a tool to run.
/// A compatible server may give `end_turn` or no reason instead, but any other reason stops the tool.
/// Without a tool call, an empty round that ended with `end_turn` or `stop_sequence`, or without a reason,
/// is a valid empty reply.
private func requireAnswer<Content>(
    generating type: Content.Type,
    text: String,
    hasToolUse: Bool,
    stopReason: String?,
    options: GenerationOptions
) throws {
    let endedNormally =
        switch stopReason {
        case nil, "end_turn": true
        case "tool_use": hasToolUse
        case "stop_sequence": !hasToolUse
        default: false
        }
    switch stopReason {
    case "refusal" where hasToolUse || type != String.self || text.isEmpty:
        throw LanguageModelSession.GenerationError.refusal(
            .init(transcriptEntries: []),
            .init(debugDescription: "Anthropic model refused to respond, with stop reason refusal")
        )
    // Anthropic says to discard the response, even if it's complete.
    case "schema_enforcement_failed":
        throw incompleteReplyError(provider: "Anthropic", reason: "schema_enforcement_failed")
    // The caller didn't ask for this limit, so the text that it cut off isn't the answer they expect.
    // Without this case, the text returns as it does at a limit that the caller set.
    case "max_tokens" where type == String.self && !setsMaxTokens(options):
        throw incompleteReplyError(provider: "Anthropic", reason: "max_tokens")
    // Claude paused a long turn that runs server tools, so the answer can still be to come.
    // Its text so far can be only an introduction, whatever limit the caller set.
    case "pause_turn" where type == String.self:
        throw incompleteReplyError(provider: "Anthropic", reason: "pause_turn")
    default:
        break
    }
    do {
        try requireUsableReply(
            generating: type,
            provider: "Anthropic",
            cutOffReason: endedNormally ? nil : stopReason,
            text: text,
            hasToolCalls: hasToolUse
        )
    } catch is LanguageModelSession.GenerationError where stopReason == "model_context_window_exceeded" {
        throw contextSizeError(
            details: "No answer in response, which ended with stop reason model_context_window_exceeded"
        )
    }
}

private struct AnthropicErrorResponse: Codable { let error: AnthropicErrorDetail }
private struct AnthropicErrorDetail: Codable {
    let type: String
    let message: String
}

// MARK: - Streaming Event Types

private struct AnthropicStreamBlock {
    let reasoningID = UUID().uuidString
    var reasoningEntry: Transcript.Reasoning? {
        if start.type == "redacted_thinking", let data = start.data {
            return AnthropicRedactedThinking(data: data).transcriptReasoning(id: reasoningID)
        }
        guard start.type == "thinking" else { return nil }
        return AnthropicThinking(thinking: thinking, signature: signature)
            .transcriptReasoning(id: reasoningID, isSigned: isSigned)
    }
    let start: AnthropicStreamEvent.ContentBlockStartEvent.ContentBlock
    var text: String
    var arguments = ""
    var thinking: String
    var signature: String {
        didSet { isSigned = true }
    }
    /// Whether the server has signed the thinking:
    /// with a nonempty signature in the block's start,
    /// or with a `signature_delta`, even an empty one.
    private(set) var isSigned: Bool

    init(_ start: AnthropicStreamEvent.ContentBlockStartEvent.ContentBlock) {
        self.start = start
        text = start.text ?? ""
        thinking = start.thinking ?? ""
        signature = start.signature ?? ""
        isSigned = start.signature?.isEmpty == false
    }

    func content() throws -> AnthropicContent? {
        switch start.type {
        case "text": return .text(.init(text: text))
        case "thinking": return .thinking(.init(thinking: thinking, signature: signature))
        case "redacted_thinking":
            guard let data = start.data else { throw Transcript.ReasoningReplayError.invalidSignature }
            return .redactedThinking(.init(data: data))
        case "tool_use":
            guard let id = start.id, let name = start.name else { return nil }
            let input =
                arguments.isEmpty
                ? start.input
                : try decodeToolArguments(arguments, tool: name, provider: "Anthropic")
            return .toolUse(.init(id: id, name: name, input: input))
        default:
            guard var raw = start.raw else { return nil }
            if !arguments.isEmpty, case .object(var object) = raw {
                object["input"] = try JSONDecoder().decode(JSONValue.self, from: Data(arguments.utf8))
                raw = .object(object)
            }
            return .other(raw)
        }
    }
}

private enum AnthropicStreamEvent: Codable, Sendable {
    case messageStart(MessageStartEvent)
    case contentBlockStart(ContentBlockStartEvent)
    case contentBlockDelta(ContentBlockDeltaEvent)
    case contentBlockStop(ContentBlockStopEvent)
    case messageDelta(MessageDeltaEvent)
    case messageStop
    case ping
    case ignored

    enum CodingKeys: String, CodingKey { case type }

    init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let type = try container.decode(String.self, forKey: .type)

        switch type {
        case "message_start":
            self = .messageStart(try MessageStartEvent(from: decoder))
        case "content_block_start":
            self = .contentBlockStart(try ContentBlockStartEvent(from: decoder))
        case "content_block_delta":
            self = .contentBlockDelta(try ContentBlockDeltaEvent(from: decoder))
        case "content_block_stop":
            self = .contentBlockStop(try ContentBlockStopEvent(from: decoder))
        case "message_delta":
            self = .messageDelta(try MessageDeltaEvent(from: decoder))
        case "message_stop":
            self = .messageStop
        case "ping":
            self = .ping
        default:
            self = .ignored
        }
    }

    func encode(to encoder: any Encoder) throws {
        switch self {
        case .messageStart(let event): try event.encode(to: encoder)
        case .contentBlockStart(let event): try event.encode(to: encoder)
        case .contentBlockDelta(let event): try event.encode(to: encoder)
        case .contentBlockStop(let event): try event.encode(to: encoder)
        case .messageDelta(let event): try event.encode(to: encoder)
        case .messageStop:
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode("message_stop", forKey: .type)
        case .ping:
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode("ping", forKey: .type)
        case .ignored:
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode("ignored", forKey: .type)
        }
    }

    struct MessageStartEvent: Codable, Sendable {
        let type: String
        let message: AnthropicMessageResponse
    }

    struct ContentBlockStartEvent: Codable, Sendable {
        let type: String
        let index: Int
        let contentBlock: ContentBlock

        enum CodingKeys: String, CodingKey {
            case type, index
            case contentBlock = "content_block"
        }

        struct ContentBlock: Codable, Sendable {
            let type: String
            let text: String?
            let id: String?
            let name: String?
            let input: [String: JSONValue]?
            let thinking: String?
            let signature: String?
            let data: String?
            let raw: JSONValue?

            enum CodingKeys: String, CodingKey {
                case type, text, id, name, input, thinking, signature, data
            }

            init(from decoder: any Decoder) throws {
                let container = try decoder.container(keyedBy: CodingKeys.self)
                let type = try container.decode(String.self, forKey: .type)
                self.type = type
                switch type {
                case "text":
                    text = try container.decodeIfPresent(String.self, forKey: .text)
                    id = nil
                    name = nil
                    input = nil
                    thinking = nil
                    signature = nil
                    data = nil
                    raw = nil
                case "tool_use":
                    text = nil
                    id = try container.decodeIfPresent(String.self, forKey: .id)
                    name = try container.decodeIfPresent(String.self, forKey: .name)
                    input = try container.decodeIfPresent([String: JSONValue].self, forKey: .input)
                    thinking = nil
                    signature = nil
                    data = nil
                    raw = nil
                case "thinking":
                    text = nil
                    id = nil
                    name = nil
                    input = nil
                    thinking = try container.decodeIfPresent(String.self, forKey: .thinking)
                    signature = try container.decodeIfPresent(String.self, forKey: .signature)
                    data = nil
                    raw = nil
                case "redacted_thinking":
                    text = nil
                    id = nil
                    name = nil
                    input = nil
                    thinking = nil
                    signature = nil
                    data = try container.decodeIfPresent(String.self, forKey: .data)
                    raw = nil
                default:
                    text = nil
                    id = nil
                    name = nil
                    input = nil
                    thinking = nil
                    signature = nil
                    data = nil
                    raw = try JSONValue(from: decoder)
                }
            }

            func encode(to encoder: any Encoder) throws {
                if let raw {
                    try raw.encode(to: encoder)
                    return
                }
                var container = encoder.container(keyedBy: CodingKeys.self)
                try container.encode(type, forKey: .type)
                try container.encodeIfPresent(text, forKey: .text)
                try container.encodeIfPresent(id, forKey: .id)
                try container.encodeIfPresent(name, forKey: .name)
                try container.encodeIfPresent(input, forKey: .input)
                try container.encodeIfPresent(thinking, forKey: .thinking)
                try container.encodeIfPresent(signature, forKey: .signature)
                try container.encodeIfPresent(data, forKey: .data)
            }
        }
    }

    struct ContentBlockDeltaEvent: Codable, Sendable {
        let type: String
        let index: Int
        let delta: Delta

        enum Delta: Codable, Sendable {
            case textDelta(TextDelta)
            case inputJsonDelta(InputJsonDelta)
            case thinkingDelta(ThinkingDelta)
            case signatureDelta(SignatureDelta)
            case ignored

            enum CodingKeys: String, CodingKey { case type }

            init(from decoder: any Decoder) throws {
                let container = try decoder.container(keyedBy: CodingKeys.self)
                let type = try container.decode(String.self, forKey: .type)

                switch type {
                case "text_delta":
                    self = .textDelta(try TextDelta(from: decoder))
                case "input_json_delta":
                    self = .inputJsonDelta(try InputJsonDelta(from: decoder))
                case "thinking_delta":
                    self = .thinkingDelta(try ThinkingDelta(from: decoder))
                case "signature_delta":
                    self = .signatureDelta(try SignatureDelta(from: decoder))
                default:
                    self = .ignored
                }
            }

            func encode(to encoder: any Encoder) throws {
                switch self {
                case .textDelta(let delta): try delta.encode(to: encoder)
                case .inputJsonDelta(let delta): try delta.encode(to: encoder)
                case .ignored:
                    var container = encoder.container(keyedBy: CodingKeys.self)
                    try container.encode("ignored", forKey: .type)
                case .thinkingDelta(let delta): try delta.encode(to: encoder)
                case .signatureDelta(let delta): try delta.encode(to: encoder)
                }
            }

            struct TextDelta: Codable, Sendable {
                let type: String
                let text: String
            }

            struct InputJsonDelta: Codable, Sendable {
                let type: String
                let partialJson: String

                enum CodingKeys: String, CodingKey {
                    case type
                    case partialJson = "partial_json"
                }
            }

            struct ThinkingDelta: Codable, Sendable {
                let type: String
                let thinking: String
            }

            /// Cryptographic signature for a completed thinking block.
            struct SignatureDelta: Codable, Sendable {
                let type: String
                let signature: String
            }
        }
    }

    struct ContentBlockStopEvent: Codable, Sendable {
        let type: String
        let index: Int
    }

    struct MessageDeltaEvent: Codable, Sendable {
        let usage: AnthropicUsage?
        let type: String
        let delta: Delta

        struct Delta: Codable, Sendable {
            let stopReason: String?
            let stopSequence: String?

            enum CodingKeys: String, CodingKey {
                case stopReason = "stop_reason"
                case stopSequence = "stop_sequence"
            }
        }
    }
}

private struct AnthropicUsage: Codable, Sendable {
    let inputTokens: Int?
    let outputTokens: Int?
    let cacheReadInputTokens: Int?
    let cacheCreationInputTokens: Int?

    enum CodingKeys: String, CodingKey {
        case inputTokens = "input_tokens"
        case outputTokens = "output_tokens"
        case cacheReadInputTokens = "cache_read_input_tokens"
        case cacheCreationInputTokens = "cache_creation_input_tokens"
    }

    var reportedUsage: ReportedUsage? {
        // Anthropic reports uncached input, cache reads, and cache writes separately.
        let inputCounts = [inputTokens, cacheReadInputTokens, cacheCreationInputTokens].compactMap { $0 }
        var metadata: [String: GeneratedContent] = [:]
        if let cacheCreationInputTokens {
            metadata["cache_creation_input_tokens"] = GeneratedContent(cacheCreationInputTokens)
        }
        return ReportedUsage(
            input: .init(
                totalTokenCount: inputCounts.isEmpty ? nil : inputCounts.reduce(0, +),
                cachedTokenCount: cacheReadInputTokens
            ),
            output: .init(totalTokenCount: outputTokens),
            metadata: metadata
        ).normalized
    }
}

extension HTTPField.Name {
    fileprivate static let anthropicAPIKey = Self("x-api-key")!
    fileprivate static let anthropicVersion = Self("anthropic-version")!
    fileprivate static let anthropicBeta = Self("anthropic-beta")!
}
