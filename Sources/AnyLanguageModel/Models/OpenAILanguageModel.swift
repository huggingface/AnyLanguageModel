import Foundation
import HTTPTypes
#if !os(WASI)
    import HTTPTypesFoundation
#endif
import JSONSchema

#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

/// A language model that connects to OpenAI-compatible APIs.
///
/// Use this model to generate text using OpenAI's Chat Completions or Responses APIs.
/// You can specify a custom base URL to work with OpenAI-compatible services.
/// Chat Completions streaming usage is requested only for the official OpenAI endpoint.
///
/// ```swift
/// let model = OpenAILanguageModel(
///     apiKey: "your-api-key",
///     model: "gpt-4"
/// )
/// ```
public struct OpenAILanguageModel: LanguageModel, ProfileRequestIdentifiedLanguageModel {
    /// The reason the model is unavailable.
    /// This model is always available.
    public typealias UnavailableReason = Never

    /// The default base URL for OpenAI's API.
    public static let defaultBaseURL = URL(string: "https://api.openai.com/v1/")!

    /// The OpenAI API variant to use.
    public enum APIVariant: Sendable {
        /// When selected, use the Chat Completions API.
        /// https://platform.openai.com/docs/api-reference/chat/create
        case chatCompletions

        /// When selected, use the Responses API.
        /// https://platform.openai.com/docs/api-reference/responses
        case responses
    }

    /// Custom generation options specific to OpenAI-compatible APIs.
    ///
    /// Reached through `GenerationOptions[custom: OpenAILanguageModel.self]`,
    /// an AnyLanguageModel extension.
    ///
    /// Use this type to pass additional parameters that are not part of the
    /// standard ``GenerationOptions``, such as sampling parameters, penalties,
    /// and vendor-specific extensions.
    ///
    /// ```swift
    /// var options = GenerationOptions(temperature: 0.7)
    /// options[custom: OpenAILanguageModel.self] = .init(
    ///     topP: 0.9,
    ///     frequencyPenalty: 0.5,
    ///     presencePenalty: 0.5,
    ///     stopSequences: ["END"]
    /// )
    /// ```
    ///
    /// - Important: The model never sends ``GenerationOptions/sampling`` or its seed to the API.
    ///   To set nucleus sampling or a seed, use ``topP`` and ``seed`` in this type.
    ///   The model sends ``GenerationOptions/temperature`` and the options in this type
    ///   as separate request parameters, so neither overrides the other;
    ///   a key in ``extraBody`` replaces the request parameter with the same name.
    ///   The Responses API variant sends only the options that the Responses API takes,
    ///   so it ignores ``seed``, the penalties, ``stopSequences``, and ``logitBias``.
    public struct CustomGenerationOptions: AnyLanguageModel.CustomGenerationOptions, Codable {
        // MARK: - Sampling Parameters

        /// An alternative to sampling with temperature, called nucleus sampling.
        ///
        /// The model considers the results of the tokens with `topP` probability mass.
        /// So `0.1` means only the tokens comprising the top 10% probability mass
        /// are considered.
        ///
        /// We generally recommend altering this or `temperature` but not both.
        ///
        /// Range: `0.0` to `1.0`. Defaults to `1.0`.
        public var topP: Double?

        /// Number between `-2.0` and `2.0`. Positive values penalize new tokens based
        /// on their existing frequency in the text so far, decreasing the model's
        /// likelihood to repeat the same line verbatim.
        public var frequencyPenalty: Double?

        /// Number between `-2.0` and `2.0`. Positive values penalize new tokens based
        /// on whether they appear in the text so far, increasing the model's likelihood
        /// to talk about new topics.
        public var presencePenalty: Double?

        /// Up to 4 sequences where the API will stop generating further tokens.
        /// The returned text will not contain the stop sequence.
        ///
        /// Not supported with latest reasoning models (o3 and o4-mini).
        public var stopSequences: [String]?

        /// Modify the likelihood of specified tokens appearing in the completion.
        ///
        /// Maps token IDs to an associated bias value from `-100` to `100`.
        /// Values between `-1` and `1` should decrease or increase likelihood of selection;
        /// values like `-100` or `100` should result in a ban or exclusive selection.
        public var logitBias: [Int: Int]?

        /// If specified, the system will make a best effort to sample deterministically,
        /// such that repeated requests with the same `seed` and parameters should return
        /// the same result.
        ///
        /// Determinism is not guaranteed.
        public var seed: Int?

        // MARK: - Output Configuration

        /// Whether to return log probabilities of the output tokens.
        ///
        /// If `true`, returns the log probabilities of each output token.
        public var logprobs: Bool?

        /// An integer between `0` and `20` specifying the number of most likely tokens
        /// to return at each token position, each with an associated log probability.
        ///
        /// `logprobs` must be set to `true` if this parameter is used.
        public var topLogprobs: Int?

        /// How many chat completion choices to generate for each input message.
        ///
        /// Note that you will be charged based on the number of generated tokens
        /// across all choices. Keep `n` as `1` to minimize costs.
        ///
        /// Only applicable to Chat Completions API.
        public var numberOfCompletions: Int?

        /// Constrains the verbosity of the model's response.
        ///
        /// Lower values will result in more concise responses, while higher values
        /// will result in more verbose responses.
        public var verbosity: Verbosity?

        // MARK: - Reasoning Configuration

        /// Constrains effort on reasoning for reasoning models.
        ///
        /// Reducing reasoning effort can result in faster responses and fewer tokens
        /// used on reasoning in a response.
        public var reasoningEffort: ReasoningEffort?

        /// Configuration options for reasoning models (Responses API).
        ///
        /// Use this for `gpt-5` and `o-series` models to configure reasoning behavior.
        public var reasoning: ReasoningConfiguration?

        // MARK: - Tool Configuration

        /// Whether to allow the model to run tool calls in parallel.
        ///
        /// Defaults to `true`.
        public var parallelToolCalls: Bool?

        /// The maximum number of total calls to built-in tools that can be processed
        /// in a response.
        ///
        /// This maximum number applies across all built-in tool calls, not per
        /// individual tool. Any further attempts to call a tool by the model will
        /// be ignored.
        ///
        /// Only applicable to Responses API.
        public var maxToolCalls: Int?

        // MARK: - Service Configuration

        /// Specifies the processing type used for serving the request.
        public var serviceTier: ServiceTier?

        /// Whether to store the generated model response for later retrieval via API.
        ///
        /// Chat Completions defaults to `false`. Responses API defaults to `true`.
        public var store: Bool?

        /// Set of up to 16 key-value pairs that can be attached to an object.
        ///
        /// This can be useful for storing additional information about the object
        /// in a structured format, and querying for objects via API or the dashboard.
        ///
        /// Keys have a maximum length of 64 characters.
        /// Values have a maximum length of 512 characters.
        public var metadata: [String: String]?

        /// A stable identifier used to help detect users of your application
        /// that may be violating OpenAI's usage policies.
        ///
        /// The IDs should be a string that uniquely identifies each user.
        /// We recommend hashing their username or email address to avoid
        /// sending any identifying information.
        public var safetyIdentifier: String?

        /// Used by OpenAI to cache responses for similar requests to optimize
        /// your cache hit rates.
        public var promptCacheKey: String?

        /// The retention policy for the prompt cache.
        ///
        /// Set to `"24h"` to enable extended prompt caching, which keeps cached
        /// prefixes active for longer, up to a maximum of 24 hours.
        public var promptCacheRetention: String?

        // MARK: - Truncation

        /// The truncation strategy to use for the model response.
        ///
        /// Only applicable to Responses API.
        public var truncation: Truncation?

        // MARK: - Extra Body

        /// Additional parameters to include in the request body.
        ///
        /// These parameters are merged into the top-level request JSON,
        /// allowing you to pass vendor-specific options like `reasoning`
        /// for Grok models via OpenRouter, or any parameters not explicitly
        /// modeled in this type.
        public var extraBody: [String: JSONValue]?

        // MARK: - Nested Types

        /// The verbosity level for model responses.
        public enum Verbosity: String, Hashable, Codable, Sendable {
            /// Produces more concise responses.
            case low
            /// The default verbosity level.
            case medium
            /// Produces more verbose responses.
            case high
        }

        /// The reasoning effort level for reasoning models.
        public enum ReasoningEffort: String, Hashable, Codable, Sendable {
            /// No reasoning (supported by gpt-5.1).
            case none
            /// Minimal reasoning effort.
            case minimal
            /// Low reasoning effort.
            case low
            /// Medium reasoning effort (default for most models).
            case medium
            /// High reasoning effort.
            case high
        }

        /// Configuration options for reasoning models (Responses API).
        public struct ReasoningConfiguration: Hashable, Codable, Sendable {
            /// The reasoning effort level.
            public var effort: ReasoningEffort?

            /// Optional summary mode for reasoning output.
            ///
            /// When set, provides a summary of the reasoning process.
            public var summary: String?

            enum CodingKeys: String, CodingKey {
                case effort
                case summary
            }

            /// Creates a reasoning configuration.
            ///
            /// - Parameters:
            ///   - effort: The reasoning effort level.
            ///   - summary: Optional summary mode.
            public init(effort: ReasoningEffort? = nil, summary: String? = nil) {
                self.effort = effort
                self.summary = summary
            }
        }

        /// The service tier for request processing.
        public enum ServiceTier: String, Hashable, Codable, Sendable {
            /// Uses the service tier configured in the Project settings.
            case auto
            /// Standard pricing and performance.
            case `default`
            /// Flex processing tier.
            case flex
            /// Priority processing tier.
            case priority
        }

        /// The truncation strategy for model responses.
        public enum Truncation: String, Hashable, Codable, Sendable {
            /// If the input exceeds the model's context window size, truncate
            /// the response by dropping items from the beginning.
            case auto
            /// If the input size exceeds the context window, fail with a 400 error.
            case disabled
        }

        enum CodingKeys: String, CodingKey {
            case topP = "top_p"
            case frequencyPenalty = "frequency_penalty"
            case presencePenalty = "presence_penalty"
            case stopSequences = "stop"
            case logitBias = "logit_bias"
            case seed
            case logprobs
            case topLogprobs = "top_logprobs"
            case numberOfCompletions = "n"
            case verbosity
            case reasoningEffort = "reasoning_effort"
            case reasoning
            case parallelToolCalls = "parallel_tool_calls"
            case maxToolCalls = "max_tool_calls"
            case serviceTier = "service_tier"
            case store
            case metadata
            case safetyIdentifier = "safety_identifier"
            case promptCacheKey = "prompt_cache_key"
            case promptCacheRetention = "prompt_cache_retention"
            case truncation
            case extraBody = "extra_body"
        }

        /// Creates custom generation options for OpenAI-compatible APIs.
        ///
        /// - Parameters:
        ///   - topP: Nucleus sampling probability threshold.
        ///   - frequencyPenalty: Penalty for token frequency (-2.0 to 2.0).
        ///   - presencePenalty: Penalty for token presence (-2.0 to 2.0).
        ///   - stopSequences: Up to 4 sequences that stop generation.
        ///   - logitBias: Token ID to bias value mapping.
        ///   - seed: Seed for deterministic sampling.
        ///   - logprobs: Whether to return log probabilities.
        ///   - topLogprobs: Number of most likely tokens to return (0-20).
        ///   - numberOfCompletions: Number of completions to generate.
        ///   - verbosity: Response verbosity level.
        ///   - reasoningEffort: Reasoning effort for reasoning models.
        ///   - reasoning: Reasoning configuration (Responses API).
        ///   - parallelToolCalls: Whether to allow parallel tool calls.
        ///   - maxToolCalls: Maximum number of tool calls (Responses API).
        ///   - serviceTier: Service tier for request processing.
        ///   - store: Whether to store the response.
        ///   - metadata: Key-value pairs for additional information.
        ///   - safetyIdentifier: User identifier for safety detection.
        ///   - promptCacheKey: Key for response caching.
        ///   - promptCacheRetention: Cache retention policy.
        ///   - truncation: Truncation strategy (Responses API).
        ///   - extraBody: Additional parameters for the request body.
        public init(
            topP: Double? = nil,
            frequencyPenalty: Double? = nil,
            presencePenalty: Double? = nil,
            stopSequences: [String]? = nil,
            logitBias: [Int: Int]? = nil,
            seed: Int? = nil,
            logprobs: Bool? = nil,
            topLogprobs: Int? = nil,
            numberOfCompletions: Int? = nil,
            verbosity: Verbosity? = nil,
            reasoningEffort: ReasoningEffort? = nil,
            reasoning: ReasoningConfiguration? = nil,
            parallelToolCalls: Bool? = nil,
            maxToolCalls: Int? = nil,
            serviceTier: ServiceTier? = nil,
            store: Bool? = nil,
            metadata: [String: String]? = nil,
            safetyIdentifier: String? = nil,
            promptCacheKey: String? = nil,
            promptCacheRetention: String? = nil,
            truncation: Truncation? = nil,
            extraBody: [String: JSONValue]? = nil
        ) {
            self.topP = topP
            self.frequencyPenalty = frequencyPenalty
            self.presencePenalty = presencePenalty
            self.stopSequences = stopSequences
            self.logitBias = logitBias
            self.seed = seed
            self.logprobs = logprobs
            self.topLogprobs = topLogprobs
            self.numberOfCompletions = numberOfCompletions
            self.verbosity = verbosity
            self.reasoningEffort = reasoningEffort
            self.reasoning = reasoning
            self.parallelToolCalls = parallelToolCalls
            self.maxToolCalls = maxToolCalls
            self.serviceTier = serviceTier
            self.store = store
            self.metadata = metadata
            self.safetyIdentifier = safetyIdentifier
            self.promptCacheKey = promptCacheKey
            self.promptCacheRetention = promptCacheRetention
            self.truncation = truncation
            self.extraBody = extraBody
        }
    }

    /// The base URL for the API endpoint.
    public let baseURL: URL

    /// The closure providing the API key for authentication.
    private let tokenProvider: @Sendable () -> String

    /// The model identifier to use for generation.
    public let model: String

    /// The API variant to use.
    public let apiVariant: APIVariant

    /// How long to wait for a streamed response to start. With URLSession, it's how long to
    /// wait for each part of the response, so it applies while the response streams too.
    /// With AsyncHTTPClient's shared client, that wait is 180 seconds, or this long if it's longer.
    public let responseStartTimeout: Duration?

    private let transport: any HTTPTransport
    let profileRequestIdentity = UUID()

    /// Creates an OpenAI language model.
    ///
    /// - Parameters:
    ///   - baseURL: The base URL for the API endpoint. Defaults to OpenAI's official API.
    ///   - apiKey: Your OpenAI API key or a closure that returns it.
    ///   - model: The model identifier (for example, "gpt-4" or "gpt-3.5-turbo").
    ///   - apiVariant: The API variant to use. Defaults to `.chatCompletions`.
    ///   - responseStartTimeout: How long to wait for a streamed response to start, or `nil`, the
    ///     default, for the transport to decide: a URL session waits as its configuration says, and
    ///     AsyncHTTPClient up to 180 seconds. On Linux, a URL session waits whole seconds, so it
    ///     rounds up to the next one.
    ///   - transport: How it sends its requests: by default ``makeDefaultTransport()``.
    public init(
        baseURL: URL = defaultBaseURL,
        apiKey tokenProvider: @escaping @autoclosure @Sendable () -> String,
        model: String,
        apiVariant: APIVariant = .chatCompletions,
        responseStartTimeout: Duration? = nil,
        transport: any HTTPTransport = makeDefaultTransport(),
    ) {
        var baseURL = baseURL
        if !baseURL.path.hasSuffix("/") {
            baseURL = baseURL.appendingPathComponent("")
        }

        self.baseURL = baseURL
        self.tokenProvider = tokenProvider
        self.model = model
        self.apiVariant = apiVariant
        self.responseStartTimeout = responseStartTimeout
        self.transport = transport
    }

    /// Creates a model that sends its requests with `session`.
    @available(*, deprecated, renamed: "init(baseURL:apiKey:model:apiVariant:transport:)")
    public init(
        baseURL: URL = defaultBaseURL,
        apiKey tokenProvider: @escaping @autoclosure @Sendable () -> String,
        model: String,
        apiVariant: APIVariant = .chatCompletions,
        session: HTTPSession
    ) {
        self.init(baseURL: baseURL, apiKey: tokenProvider(), model: model, apiVariant: apiVariant, transport: session)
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

    private func buildHeaders() -> HTTPFields {
        let apiKey = tokenProvider()
        // A server that takes no key, given an empty one, is sent none.
        return apiKey.isEmpty ? [:] : [.authorization: "Bearer \(apiKey)"]
    }

    private func respond<Content>(
        within session: LanguageModelSession,
        to prompt: Prompt,
        generating type: Content.Type,
        schema: GenerationSchema,
        includeSchemaInPrompt: Bool,
        options: GenerationOptions
    ) async throws -> LanguageModelSession.Response<Content> where Content: Generable {
        switch apiVariant {
        case .chatCompletions:
            return try await respondWithChatCompletions(
                prompt: prompt,
                generating: type,
                schema: schema,
                includeSchemaInPrompt: includeSchemaInPrompt,
                options: options,
                session: session
            )
        case .responses:
            return try await respondWithResponses(
                prompt: prompt,
                generating: type,
                schema: schema,
                includeSchemaInPrompt: includeSchemaInPrompt,
                options: options,
                session: session
            )
        }
    }

    private func respondWithChatCompletions<Content>(
        prompt: Prompt,
        generating type: Content.Type,
        schema: GenerationSchema,
        includeSchemaInPrompt: Bool,
        options: GenerationOptions,
        session: LanguageModelSession
    ) async throws -> LanguageModelSession.Response<Content> where Content: Generable {
        // Structured outputs need an object root.
        let responseSchema = ProviderResponseSchema(schema, generating: type, wrapping: .nonObjectRoots)
        var entries: [Transcript.Entry] = []
        var usage = RequestsUsage()
        var text = ""
        // The text of earlier tool rounds, which string responses include.
        var earlierText = ""
        // The text of the final round alone.
        var roundText = ""
        var inFlightMessages: [OpenAIMessage] = []

        let toolRounds = session.toolRoundLimit(for: "OpenAI", options: options)
        // Loop until no more tool calls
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
                schema: responseSchema.schema,
                includeSchemaInPrompt: includeSchemaInPrompt
            )
            let tools =
                requestContext.tools.isEmpty
                ? nil : requestContext.tools.map(convertToolToOpenAIFormat)
            let messages = openAIMessages(
                from: requestContext.transcript.saying(schemaInstructions),
                replacing: entries,
                with: inFlightMessages,
                hasDynamicProfile: requestContext.hasDynamicProfile,
                host: baseURL.host
            )
            let params = try ChatCompletions.createRequestBody(
                baseURL: baseURL,
                model: model,
                messages: messages,
                tools: tools,
                generating: type,
                schema: responseSchema.schema,
                options: requestContext.options,
                stream: false
            )

            let url = baseURL.appendingPathComponent("chat/completions")
            let body = try encodeRequestBody(params)
            let resp: ChatCompletions.Response = try await transport.fetch(
                HTTPRequest(method: .post, url: url, headerFields: buildHeaders()),
                body: body
            )

            usage.add(resp.usage?.reportedUsage)

            guard let choice = resp.choices.first else {
                throw OpenAILanguageModelError.noResponseGenerated
            }

            if let refusalMessage = choice.message.refusal, !refusalMessage.isEmpty {
                throw providerRefusalError(provider: "OpenAI", message: refusalMessage)
            }

            let toolCallMessage = choice.message
            let reasoning = toolCallMessage.reasoningEntry(host: baseURL.host)
            try requireUsableReply(
                generating: type,
                provider: "OpenAI",
                cutOffReason: cutOffReason(choice.finishReason),
                text: toolCallMessage.content ?? "",
                hasToolCalls: toolCallMessage.toolCalls?.isEmpty == false
            )
            if let toolCalls = toolCallMessage.toolCalls, !toolCalls.isEmpty {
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
                    toolCalls.map(\.removingEmptyID),
                    requestContext: requestContext,
                    currentRoundEntries: entries,
                    providerMetadata: assistantContentMetadata(toolCallMessage.content),
                    session: session
                )
                switch resolution {
                case .stop(let calls):
                    if !calls.isEmpty {
                        entries.append(.toolCalls(callsEntry))
                    }
                    return try stoppedResponse(
                        generating: type,
                        provider: "OpenAI",
                        transcriptEntries: entries,
                        requests: usage,
                        providerMetadata: stoppedResponseContentMetadata
                    )
                case .invocations(let invocations):
                    if !invocations.isEmpty {
                        let calls = callsEntry
                        entries.append(.toolCalls(calls))
                        inFlightMessages.append(toolCallsMessage(calls, reasoning: reasoning, host: baseURL.host))
                        for invocation in invocations {
                            let output = invocation.output
                            entries.append(.toolOutput(output))
                            inFlightMessages.append(
                                OpenAIMessage(
                                    role: .tool(id: invocation.call.id),
                                    content: .text(convertSegmentsToToolContentString(output.segments))
                                )
                            )
                        }
                        for prompt in try await pendingPrompts(in: session) {
                            entries.append(.prompt(prompt))
                            inFlightMessages.append(openAIUserMessage(prompt))
                        }
                        if type == String.self { earlierText += toolCallMessage.content ?? "" }
                        continue
                    }
                }
            }

            // Kept for the response that follows these entries, so replay sends it back.
            if let reasoning { entries.append(.reasoning(reasoning)) }
            roundText = choice.message.content ?? ""
            text = earlierText + roundText
            break
        }

        if type == String.self {
            return LanguageModelSession.Response(
                content: text as! Content,
                rawContent: GeneratedContent(text),
                transcriptEntries: ArraySlice(entries),
                requests: usage,
                providerMetadata: responseContentMetadata(text, roundText: roundText)
            )
        }

        let generatedContent = try responseSchema.content(json: text)
        let content = try type.init(generatedContent)
        return LanguageModelSession.Response(
            content: content,
            rawContent: generatedContent,
            transcriptEntries: ArraySlice(entries),
            requests: usage
        )
    }

    private func respondWithResponses<Content>(
        prompt: Prompt,
        generating type: Content.Type,
        schema: GenerationSchema,
        includeSchemaInPrompt: Bool,
        options: GenerationOptions,
        session: LanguageModelSession
    ) async throws -> LanguageModelSession.Response<Content> where Content: Generable {
        // Structured outputs need an object root.
        let responseSchema = ProviderResponseSchema(schema, generating: type, wrapping: .nonObjectRoots)
        var entries: [Transcript.Entry] = []
        var usage = RequestsUsage()
        var text = ""
        // The text of earlier tool rounds, which string responses include.
        var earlierText = ""
        // The text of the final round, which replay sends as the response.
        var roundText = ""
        var structuredText: String?
        var inFlightMessages: [OpenAIMessage] = []

        let url = baseURL.appendingPathComponent("responses")

        let toolRounds = session.toolRoundLimit(for: "OpenAI", options: options)
        // Loop until no more tool calls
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
                schema: responseSchema.schema,
                includeSchemaInPrompt: includeSchemaInPrompt
            )
            let tools =
                requestContext.tools.isEmpty
                ? nil : requestContext.tools.map(convertToolToOpenAIFormat)
            let messages = openAIMessages(
                from: requestContext.transcript.saying(schemaInstructions),
                replacing: entries,
                with: inFlightMessages,
                hasDynamicProfile: requestContext.hasDynamicProfile,
                host: baseURL.host
            )
            let params = try Responses.createRequestBody(
                baseURL: baseURL,
                model: model,
                messages: messages,
                tools: tools,
                generating: type,
                schema: responseSchema.schema,
                options: requestContext.options,
                stream: false
            )

            let body = try encodeRequestBody(params)
            let resp: Responses.Response = try await transport.fetch(
                HTTPRequest(method: .post, url: url, headerFields: buildHeaders()),
                body: body
            )

            usage.add(resp.usage?.reportedUsage)

            if let refusalMessage = extractRefusalFromOutput(resp.output) {
                throw providerRefusalError(provider: "OpenAI", message: refusalMessage)
            }

            let toolCalls = extractToolCallsFromOutput(resp.output)
            roundText = extractResponseText(outputText: resp.outputText, output: resp.output) ?? ""
            if resp.status == "failed" {
                throw resp.error?.asContextSizeError(errorType: resp.errorType?.stringValue)
                    ?? OpenAILanguageModelError.streamFailed(code: resp.error?.code, message: resp.error?.message)
            }
            if type != String.self {
                structuredText = structuredResponseText(outputText: resp.outputText, output: resp.output)
            }
            try requireUsableReply(
                generating: type,
                provider: "OpenAI",
                cutOffReason: resp.cutOffReason,
                text: type == String.self ? roundText : structuredText ?? "",
                hasToolCalls: !toolCalls.isEmpty
            )
            if !toolCalls.isEmpty {
                if let output = resp.output {
                    for msg in output {
                        inFlightMessages.append(OpenAIMessage(role: .raw(rawContent: msg), content: .text("")))
                    }
                }
                try session.recordToolRound(toolRounds, completed: entries)
                let (callsEntry, resolution) = try await resolveToolCalls(
                    toolCalls,
                    requestContext: requestContext,
                    currentRoundEntries: entries,
                    providerMetadata: assistantContentMetadata(roundText),
                    session: session
                )
                switch resolution {
                case .stop(let calls):
                    if !calls.isEmpty {
                        entries.append(.toolCalls(callsEntry))
                    }
                    return try stoppedResponse(
                        generating: type,
                        provider: "OpenAI",
                        transcriptEntries: entries,
                        requests: usage,
                        providerMetadata: stoppedResponseContentMetadata
                    )
                case .invocations(let invocations):
                    if !invocations.isEmpty {
                        entries.append(.toolCalls(callsEntry))

                        for invocation in invocations {
                            let output = invocation.output
                            entries.append(.toolOutput(output))
                            inFlightMessages.append(
                                OpenAIMessage(
                                    role: .tool(id: invocation.call.id),
                                    content: .text(convertSegmentsToToolContentString(output.segments))
                                )
                            )
                        }
                        for prompt in try await pendingPrompts(in: session) {
                            entries.append(.prompt(prompt))
                            inFlightMessages.append(openAIUserMessage(prompt))
                        }
                        if type == String.self { earlierText += roundText }
                        continue
                    }
                }
            }

            text = earlierText + roundText

            break
        }

        if type == String.self {
            return LanguageModelSession.Response(
                content: text as! Content,
                rawContent: GeneratedContent(text),
                transcriptEntries: ArraySlice(entries),
                requests: usage,
                providerMetadata: responseContentMetadata(text, roundText: roundText)
            )
        }

        if let structuredText {
            let generatedContent = try responseSchema.content(json: structuredText)
            let content = try type.init(generatedContent)
            return LanguageModelSession.Response(
                content: content,
                rawContent: generatedContent,
                transcriptEntries: ArraySlice(entries),
                requests: usage
            )
        }
        throw OpenAILanguageModelError.noResponseGenerated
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
        // Structured outputs need an object root.
        let responseSchema = ProviderResponseSchema(schema, generating: type, wrapping: .nonObjectRoots)
        let stream = AsyncThrowingStream<LanguageModelSession.ResponseStream<Content>.Snapshot, any Error> {
            continuation in
            let task = Task {
                var state = StreamingResponseState<Content>(wrapperProperty: responseSchema.wrapperProperty)
                do {
                    var inFlightMessages: [OpenAIMessage] = []
                    let toolRounds = session.toolRoundLimit(for: "OpenAI", options: options)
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
                            schema: responseSchema.schema,
                            includeSchemaInPrompt: includeSchemaInPrompt
                        )
                        let tools =
                            requestContext.tools.isEmpty
                            ? nil : requestContext.tools.map(convertToolToOpenAIFormat)
                        let messages = openAIMessages(
                            from: requestContext.transcript.saying(schemaInstructions),
                            replacing: state.entries,
                            with: inFlightMessages,
                            hasDynamicProfile: requestContext.hasDynamicProfile,
                            host: baseURL.host
                        )
                        let params: JSONValue
                        let path: String
                        switch apiVariant {
                        case .responses:
                            path = "responses"
                            params = try Responses.createRequestBody(
                                baseURL: baseURL,
                                model: model,
                                messages: messages,
                                tools: tools,
                                generating: type,
                                schema: responseSchema.schema,
                                options: requestContext.options,
                                stream: true
                            )
                        case .chatCompletions:
                            path = "chat/completions"
                            params = try ChatCompletions.createRequestBody(
                                baseURL: baseURL,
                                model: model,
                                messages: messages,
                                tools: tools,
                                generating: type,
                                schema: responseSchema.schema,
                                options: requestContext.options,
                                stream: true,
                                includeUsage: baseURL.host == Self.defaultBaseURL.host
                            )
                        }
                        let body = try encodeRequestBody(params)
                        let url = baseURL.appendingPathComponent(path)
                        let headers: HTTPFields = buildHeaders()
                        var toolCalls: [OpenAIToolCall] = []
                        var roundCutOffReason: String?
                        var roundReasoning = ChatCompletionsReasoning(host: baseURL.host)

                        switch apiVariant {
                        case .responses:
                            let events: AsyncThrowingStream<OpenAIResponsesServerEvent, any Error> =
                                transport.fetchEventStream(
                                    HTTPRequest(method: .post, url: url, headerFields: headers),
                                    body: body,
                                    timeout: responseStartTimeout
                                )
                            var refusal = ResponsesStreamRefusal()
                            var streamedText = ResponsesStreamText()
                            responseEvents: for try await event in events {
                                switch event {
                                case .outputTextDelta(let delta):
                                    state.text += delta.text
                                    if type != String.self {
                                        streamedText.append(delta)
                                        state.answer = streamedText.answerSoFar
                                    }
                                    let metadata = responseContentMetadata(state.responseText, roundText: state.text)
                                    if let snapshot = state.snapshot(providerMetadata: metadata) {
                                        state.hasRoundSnapshot = true
                                        continuation.yield(snapshot)
                                    }
                                case .refusalDelta(let delta):
                                    refusal.appendDelta(delta)
                                case .refusalDone(let message):
                                    refusal.appendDone(message)
                                case .completed(let response, let isIncomplete):
                                    state.usage.merge(response?.usage?.reportedUsage)
                                    roundCutOffReason = response?.cutOffReason ?? (isIncomplete ? "incomplete" : nil)
                                    refusal.recordCompletedOutput(response?.output)
                                    if refusal.message != nil {
                                        if !state.usage.isEmpty {
                                            let metadata = responseContentMetadata(
                                                state.responseText,
                                                roundText: state.text
                                            )
                                            if let snapshot = state.snapshot(providerMetadata: metadata) {
                                                continuation.yield(snapshot)
                                            }
                                        }
                                        break responseEvents
                                    }
                                    // The completed response contains full tool arguments and
                                    // the output items required by the next request.
                                    toolCalls = extractToolCallsFromOutput(response?.output)
                                    if !toolCalls.isEmpty, let output = response?.output {
                                        for item in output {
                                            inFlightMessages.append(
                                                .init(role: .raw(rawContent: item), content: .text(""))
                                            )
                                        }
                                    }
                                    if state.text.isEmpty,
                                        let completedText = extractResponseText(
                                            outputText: response?.outputText,
                                            output: response?.output
                                        ),
                                        !completedText.isEmpty
                                    {
                                        state.text = completedText
                                    }
                                    if type != String.self {
                                        state.answer = streamedText.answer(
                                            outputText: response?.outputText,
                                            output: response?.output
                                        )
                                    }
                                    let metadata = responseContentMetadata(state.responseText, roundText: state.text)
                                    if let snapshot = state.snapshot(providerMetadata: metadata) {
                                        state.hasRoundSnapshot = true
                                        continuation.yield(snapshot)
                                    }
                                    break responseEvents
                                case .failed(let response):
                                    state.usage.merge(response?.usage?.reportedUsage)
                                    throw response?.error?.asContextSizeError(errorType: response?.errorType)
                                        ?? OpenAILanguageModelError.streamFailed(
                                            code: response?.error?.code,
                                            message: response?.error?.message
                                        )
                                case .ignored:
                                    break
                                }
                            }
                            if let refusalMessage = refusal.message {
                                throw providerRefusalError(provider: "OpenAI", message: refusalMessage)
                            }
                        case .chatCompletions:
                            let events: AsyncThrowingStream<OpenAIChatCompletionsChunk, any Error> =
                                transport.fetchEventStream(
                                    HTTPRequest(method: .post, url: url, headerFields: headers),
                                    body: body,
                                    timeout: responseStartTimeout
                                )
                            // With several completions, each chunk has a delta of one of them.
                            // Otherwise the index means nothing, and some servers send one besides 0.
                            let hasSeveralCompletions = (params.objectValue?["n"]?.doubleValue ?? 1) > 1
                            var calls = OpenAIStreamedToolCalls()
                            var finishReason: String?
                            var roundRefusal = ""
                            for try await chunk in events {
                                state.usage.merge(chunk.usage?.reportedUsage)
                                let choice = chunk.choices.first { !hasSeveralCompletions || ($0.index ?? 0) == 0 }
                                finishReason = choice?.finishReason ?? finishReason
                                let delta = choice?.delta
                                if let piece = delta?.content { state.text += piece }
                                if let piece = delta?.refusal { roundRefusal += piece }
                                roundReasoning.add(delta)
                                for toolCallDelta in delta?.toolCalls ?? [] {
                                    calls.append(toolCallDelta)
                                }
                                if delta?.content?.isEmpty == false || chunk.usage?.reportedUsage != nil {
                                    let metadata = responseContentMetadata(state.responseText, roundText: state.text)
                                    if let snapshot = state.snapshot(providerMetadata: metadata) {
                                        continuation.yield(snapshot)
                                    }
                                }
                            }
                            if !roundRefusal.isEmpty {
                                throw providerRefusalError(provider: "OpenAI", message: roundRefusal)
                            }
                            toolCalls = try calls.toolCalls
                            roundCutOffReason = cutOffReason(finishReason)
                            // Without its end, the stream may have lost all the arguments of a call.
                            if finishReason == nil,
                                toolCalls.contains(where: { $0.function?.arguments?.isEmpty != false })
                            {
                                roundCutOffReason = "the stream ended early"
                            }
                        }
                        try requireUsableReply(
                            generating: type,
                            provider: "OpenAI",
                            cutOffReason: roundCutOffReason,
                            text: state.answer ?? state.text,
                            hasToolCalls: !toolCalls.isEmpty
                        )

                        let reasoning = roundReasoning.entry
                        guard !toolCalls.isEmpty else {
                            if apiVariant == .responses { try state.requireContent() }
                            // The final round's reasoning, for the response that follows it.
                            if let reasoning {
                                state.entries.append(.reasoning(reasoning))
                                let metadata = responseContentMetadata(state.responseText, roundText: state.text)
                                if let snapshot = state.snapshot(providerMetadata: metadata) {
                                    continuation.yield(snapshot)
                                }
                            }
                            break
                        }
                        try Task.checkCancellation()
                        try session.recordToolRound(toolRounds, completed: state.entries)
                        if let reasoning {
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
                            // The text of a tool round goes back whole with its calls,
                            // so the response takes its text only if all of it is the answer.
                            state.answer = nil
                            continuation.yield(
                                try state.stoppedSnapshot(
                                    provider: "OpenAI",
                                    providerMetadata: responseContentMetadata(state.responseText, roundText: "")
                                )
                            )
                            continuation.finish()
                            return
                        case .invocations(let invocations):
                            guard !invocations.isEmpty else {
                                continuation.finish()
                                return
                            }
                            let calls = callsEntry
                            state.entries.append(.toolCalls(calls))
                            if apiVariant == .chatCompletions {
                                inFlightMessages.append(
                                    toolCallsMessage(calls, reasoning: reasoning, host: baseURL.host)
                                )
                            }
                            for invocation in invocations {
                                state.entries.append(.toolOutput(invocation.output))
                                inFlightMessages.append(
                                    .init(
                                        role: .tool(id: invocation.call.id),
                                        content: .text(convertSegmentsToToolContentString(invocation.output.segments))
                                    )
                                )
                            }
                            for prompt in try await pendingPrompts(in: session) {
                                state.entries.append(.prompt(prompt))
                                inFlightMessages.append(openAIUserMessage(prompt))
                            }
                        }
                        // This round's text now goes with its tool calls, so a response that
                        // ends here has no text of its own to replay.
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

// MARK: - API Variants

private enum ChatCompletions {
    static func createRequestBody<Content: Generable>(
        baseURL: URL,
        model: String,
        messages: [OpenAIMessage],
        tools: [OpenAITool]?,
        generating type: Content.Type,
        schema: GenerationSchema,
        options: GenerationOptions,
        stream: Bool,
        includeUsage: Bool = false
    ) throws -> JSONValue {
        var body: [String: JSONValue] = [
            "model": .string(model),
            "messages": .array(
                try messages.map { try $0.readingLocalImages(sentTo: baseURL).jsonValue(for: .chatCompletions) }
            ),
            "stream": .bool(stream),
        ]

        if stream && includeUsage {
            body["stream_options"] = .object(["include_usage": .bool(true)])
        }

        if let tools {
            body["tools"] = .array(tools.map { $0.jsonValue(for: .chatCompletions) })
            // Sent only with tools. `extraBody` can override it.
            if let toolCallingMode = options.toolCallingMode {
                body["tool_choice"] = .string(toolCallingMode.kind.openAIToolChoice)
            }
        }

        if type != String.self {
            let jsonSchemaValue = try schema.strictModeJSONValue()
            body["response_format"] = .object([
                "type": .string("json_schema"),
                "json_schema": .object([
                    "name": .string("response_schema"),
                    "strict": .bool(true),
                    "schema": jsonSchemaValue,
                ]),
            ])
        }

        if let temperature = options.temperature {
            body["temperature"] = .double(temperature)
        }
        if let maxTokens = options.maximumResponseTokens {
            body["max_completion_tokens"] = .int(maxTokens)
        }

        // Apply custom options
        if let customOptions = options[custom: OpenAILanguageModel.self] {
            // Sampling parameters
            if let topP = customOptions.topP {
                body["top_p"] = .double(topP)
            }
            if let frequencyPenalty = customOptions.frequencyPenalty {
                body["frequency_penalty"] = .double(frequencyPenalty)
            }
            if let presencePenalty = customOptions.presencePenalty {
                body["presence_penalty"] = .double(presencePenalty)
            }
            if let stopSequences = customOptions.stopSequences, !stopSequences.isEmpty {
                body["stop"] = .array(stopSequences.map { .string($0) })
            }
            if let logitBias = customOptions.logitBias, !logitBias.isEmpty {
                body["logit_bias"] = .object(
                    Dictionary(uniqueKeysWithValues: logitBias.map { (String($0.key), JSONValue.int($0.value)) })
                )
            }
            if let seed = customOptions.seed {
                body["seed"] = .int(seed)
            }

            // Output configuration
            if let logprobs = customOptions.logprobs {
                body["logprobs"] = .bool(logprobs)
            }
            if let topLogprobs = customOptions.topLogprobs {
                body["top_logprobs"] = .int(topLogprobs)
            }
            if let n = customOptions.numberOfCompletions {
                body["n"] = .int(n)
            }
            if let verbosity = customOptions.verbosity {
                body["verbosity"] = .string(verbosity.rawValue)
            }

            // Reasoning configuration
            if let reasoningEffort = customOptions.reasoningEffort {
                body["reasoning_effort"] = .string(reasoningEffort.rawValue)
            }

            // Tool configuration
            if let parallelToolCalls = customOptions.parallelToolCalls {
                body["parallel_tool_calls"] = .bool(parallelToolCalls)
            }

            // Service configuration
            if let serviceTier = customOptions.serviceTier {
                body["service_tier"] = .string(serviceTier.rawValue)
            }
            if let store = customOptions.store {
                body["store"] = .bool(store)
            }
            if let metadata = customOptions.metadata, !metadata.isEmpty {
                body["metadata"] = .object(
                    Dictionary(uniqueKeysWithValues: metadata.map { ($0.key, JSONValue.string($0.value)) })
                )
            }
            if let safetyIdentifier = customOptions.safetyIdentifier {
                body["safety_identifier"] = .string(safetyIdentifier)
            }
            if let promptCacheKey = customOptions.promptCacheKey {
                body["prompt_cache_key"] = .string(promptCacheKey)
            }
            if let promptCacheRetention = customOptions.promptCacheRetention {
                body["prompt_cache_retention"] = .string(promptCacheRetention)
            }

            // Merge extraBody last to allow overrides
            if let extraBody = customOptions.extraBody {
                for (key, value) in extraBody {
                    body[key] = value
                }
            }
        }

        return .object(body)
    }

    struct Response: Decodable, Sendable {
        let id: String
        let choices: [Choice]
        let usage: ChatCompletionsUsage?

        struct Choice: Codable, Sendable {
            let message: Message
            let finishReason: String?

            private enum CodingKeys: String, CodingKey {
                case message
                case finishReason = "finish_reason"
            }
        }

        struct Message: Codable, Sendable {
            let role: String
            let content: String?
            let refusal: String?
            let toolCalls: [OpenAIToolCall]?
            let reasoning: String?
            let reasoningContent: String?
            let reasoningDetails: JSONValue?

            private enum CodingKeys: String, CodingKey {
                case role
                case content
                case refusal
                case toolCalls = "tool_calls"
                case reasoning
                case reasoningContent = "reasoning_content"
                case reasoningDetails = "reasoning_details"
            }

            /// The message's reasoning as a transcript entry, from the API at `host`.
            func reasoningEntry(host: String?) -> Transcript.Reasoning? {
                ChatCompletionsReasoning(
                    reasoning: reasoning,
                    reasoningContent: reasoningContent,
                    details: reasoningDetails.map { [$0] } ?? [],
                    host: host
                ).entry
            }
        }
    }
}

private enum Responses {
    static func createRequestBody<Content: Generable>(
        baseURL: URL,
        model: String,
        messages: [OpenAIMessage],
        tools: [OpenAITool]?,
        generating type: Content.Type,
        schema: GenerationSchema,
        options: GenerationOptions,
        stream: Bool
    ) throws -> JSONValue {
        // Build input blocks from the user message content

        var body: [String: JSONValue] = [
            "model": .string(model),
            "stream": .bool(stream),
        ]

        var outputs: [JSONValue] = []
        var instructionParts: [String] = []
        for msg in messages {
            switch msg.role {
            case .user:

                let userMessage = try msg.readingLocalImages(sentTo: baseURL)
                // Wrap user content into a single top-level message as required by Responses API
                let contentBlocks: [JSONValue]
                switch userMessage.content {
                case .text(let text):
                    contentBlocks = [
                        .object(["type": .string("input_text"), "text": .string(text)])
                    ]
                case .blocks(let blocks):
                    contentBlocks = blocks.map { block in
                        switch block {
                        case .text(let text):
                            return .object(["type": .string("input_text"), "text": .string(text)])
                        case .imageURL(let url):
                            return .object([
                                "type": .string("input_image"),
                                "image_url": .string(url),
                            ])
                        }
                    }
                }
                let object = JSONValue.object([
                    "type": .string("message"),
                    "role": .string("user"),
                    "content": .array(contentBlocks),
                ])
                outputs.append(object)

            case .tool(let id):
                let outputValue: JSONValue
                switch msg.content {
                case .text(let text):
                    outputValue = .string(text)
                case .blocks(let blocks):
                    outputValue = .array(
                        blocks.map { block in
                            switch block {
                            case .text(let text):
                                return .object(["type": .string("input_text"), "text": .string(text)])
                            case .imageURL(let url):
                                return .object([
                                    "type": .string("input_image"),
                                    "image_url": .string(url),
                                ])
                            }
                        }
                    )
                }
                outputs.append(
                    .object([
                        "type": .string("function_call_output"),
                        "call_id": .string(id),
                        "output": outputValue,
                    ])
                )

            case .raw(rawContent: let rawContent):
                // Convert Chat Completions assistant+tool_calls to Responses API function_call items
                if case .object(let assistantMessageObject) = rawContent,
                    case .string(let messageRole) = assistantMessageObject["role"],
                    messageRole == "assistant",
                    case .array(let assistantToolCalls) = assistantMessageObject["tool_calls"]
                {
                    // The round's text goes before its calls, as a message of its own.
                    if case .string(let text) = assistantMessageObject["content"], !text.isEmpty {
                        outputs.append(assistantInputItem(text: text))
                    }
                    for assistantToolCall in assistantToolCalls {
                        if case .object(let toolCallObject) = assistantToolCall,
                            case .string(let toolCallID) = toolCallObject["id"],
                            case .object(let functionCallObject) = toolCallObject["function"],
                            case .string(let functionName) = functionCallObject["name"],
                            case .string(let functionArguments) = functionCallObject["arguments"]
                        {
                            outputs.append(
                                .object([
                                    "type": .string("function_call"),
                                    "call_id": .string(toolCallID),
                                    "name": .string(functionName),
                                    "arguments": .string(functionArguments),
                                ])
                            )
                        }
                    }
                } else {
                    outputs.append(rawContent)
                }

            case .system:
                let systemMessage = msg
                switch systemMessage.content {
                case .text(let text):
                    if !text.isEmpty { instructionParts.append(text) }
                case .blocks(let blocks):
                    // Concatenate text blocks for instructions; ignore images
                    let text = blocks.compactMap { if case .text(let t) = $0 { return t } else { return nil } }.joined(
                        separator: "\n"
                    )
                    if !text.isEmpty { instructionParts.append(text) }
                }

            case .assistant:
                let text = msg.responsesAssistantText
                if !text.isEmpty { outputs.append(assistantInputItem(text: text)) }
            }
        }
        if !instructionParts.isEmpty {
            body["instructions"] = .string(instructionParts.joined(separator: "\n"))
        }
        body["input"] = .array(outputs)

        if let tools {
            body["tools"] = .array(tools.map { $0.jsonValue(for: .responses) })
            // Sent only with tools. `extraBody` can override it.
            if let toolCallingMode = options.toolCallingMode {
                body["tool_choice"] = .string(toolCallingMode.kind.openAIToolChoice)
            }
        }

        if type != String.self {
            let jsonSchemaValue = try schema.strictModeJSONValue()
            body["text"] = .object([
                "format": .object([
                    "type": .string("json_schema"),
                    "name": .string("response_schema"),
                    "strict": .bool(true),
                    "schema": jsonSchemaValue,
                ])
            ])
        }

        if let temperature = options.temperature {
            body["temperature"] = .double(temperature)
        }
        if let maxTokens = options.maximumResponseTokens {
            body["max_output_tokens"] = .int(maxTokens)
        }

        // Apply custom options
        if let customOptions = options[custom: OpenAILanguageModel.self] {
            // Sampling parameters
            if let topP = customOptions.topP {
                body["top_p"] = .double(topP)
            }

            // Output configuration
            if let topLogprobs = customOptions.topLogprobs {
                body["top_logprobs"] = .int(topLogprobs)
            }

            // Reasoning configuration
            if let reasoning = customOptions.reasoning {
                var reasoningObj: [String: JSONValue] = [:]
                if let effort = reasoning.effort {
                    reasoningObj["effort"] = .string(effort.rawValue)
                }
                if let summary = reasoning.summary {
                    reasoningObj["summary"] = .string(summary)
                }
                if !reasoningObj.isEmpty {
                    body["reasoning"] = .object(reasoningObj)
                }
            }

            // Tool configuration
            if let parallelToolCalls = customOptions.parallelToolCalls {
                body["parallel_tool_calls"] = .bool(parallelToolCalls)
            }
            if let maxToolCalls = customOptions.maxToolCalls {
                body["max_tool_calls"] = .int(maxToolCalls)
            }

            // Service configuration
            if let serviceTier = customOptions.serviceTier {
                body["service_tier"] = .string(serviceTier.rawValue)
            }
            if let store = customOptions.store {
                body["store"] = .bool(store)
            }
            if let metadata = customOptions.metadata, !metadata.isEmpty {
                body["metadata"] = .object(
                    Dictionary(uniqueKeysWithValues: metadata.map { ($0.key, JSONValue.string($0.value)) })
                )
            }
            if let safetyIdentifier = customOptions.safetyIdentifier {
                body["safety_identifier"] = .string(safetyIdentifier)
            }
            if let promptCacheKey = customOptions.promptCacheKey {
                body["prompt_cache_key"] = .string(promptCacheKey)
            }
            if let promptCacheRetention = customOptions.promptCacheRetention {
                body["prompt_cache_retention"] = .string(promptCacheRetention)
            }

            // Truncation
            if let truncation = customOptions.truncation {
                body["truncation"] = .string(truncation.rawValue)
            }

            // Merge extraBody last to allow overrides
            if let extraBody = customOptions.extraBody {
                for (key, value) in extraBody {
                    body[key] = value
                }
            }
        }

        return .object(body)
    }

    /// An assistant message as an input item, in the `EasyInputMessage` form.
    /// This form takes string content, without the `id` and `status` of an output message.
    private static func assistantInputItem(text: String) -> JSONValue {
        .object([
            "type": .string("message"),
            "role": .string("assistant"),
            "content": .string(text),
        ])
    }

    struct Response: Decodable, Sendable {
        let id: String
        let output: [JSONValue]?
        let usage: ResponsesUsage?
        let error: ResponseStreamFailure?
        /// OpenRouter's own code for the error.
        let errorType: JSONValue?
        let outputText: String?
        let finishReason: String?
        let status: String?
        let incompleteDetails: ResponsesIncompleteDetails?

        var cutOffReason: String? { responsesCutOffReason(status: status, details: incompleteDetails) }

        private enum CodingKeys: String, CodingKey {
            case id
            case output
            case usage
            case outputText = "output_text"
            case finishReason = "finish_reason"
            case error = "error"
            case errorType = "error_type"
            case status
            case incompleteDetails = "incomplete_details"
        }
    }
}

// MARK: - Supporting Types

/// The assistant message that carries a round of tool calls.
///
/// Built from the transcript's calls both for the round in flight and when the history is
/// replayed on the next turn, so the two are byte-for-byte the same and a provider's prompt
/// cache (Anthropic's is an exact prefix match) keeps matching past the first tool call.
/// The arguments are their JSON, with sorted keys (`stableJSON`), not `GeneratedContent`'s
/// `Codable` form (`{"kind":…}`), which models copy into their next calls.
///
/// The model's text from this round is stored on the transcript's `ToolCalls`, so replay
/// sends the same `content` as the in-flight request, including when that text is empty
/// (both paths send `null`). Its reasoning is the transcript's reasoning entry before the
/// calls (``ChatCompletionsReasoning``), sent back the same way on both paths, when the
/// request goes to `host`, the API that wrote it.
private func toolCallsMessage(
    _ calls: Transcript.ToolCalls,
    reasoning: Transcript.Reasoning? = nil,
    host: String? = nil
) -> OpenAIMessage {
    let text = calls.providerMetadata?[assistantContentMetadataKey]
    let toolCalls: [JSONValue] = calls.map { call in
        .object([
            "id": .string(call.id),
            "type": .string("function"),
            "function": .object([
                "name": .string(call.toolName),
                "arguments": .string(stableJSON(call.arguments)),
            ]),
        ])
    }
    var message: [String: JSONValue] = [
        "role": .string("assistant"),
        "content": text.map { .string($0) } ?? .null,
        "tool_calls": .array(toolCalls),
    ]
    message.merge(ChatCompletionsReasoning(reasoning, sentTo: host).fields) { current, _ in current }
    return OpenAIMessage(role: .raw(rawContent: .object(message)), content: .text(""))
}

/// The content's JSON with its keys sorted, so the same arguments are always the same bytes.
/// `jsonString` goes through an unordered dictionary, so its key order can change from one
/// call to the next.
private func stableJSON(_ content: GeneratedContent) -> String {
    guard let object = try? JSONSerialization.jsonObject(with: content.jsonData, options: [.fragmentsAllowed]),
        let data = try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys, .fragmentsAllowed])
    else { return content.jsonString }
    return String(decoding: data, as: UTF8.self)
}

/// The reasoning a Chat Completions provider returns on an assistant message, in whichever
/// fields it uses: `reasoning_content` (DeepSeek), or `reasoning` and `reasoning_details`
/// (OpenRouter, Vercel AI Gateway). OpenAI's own API returns none.
///
/// It's kept in the transcript as a reasoning entry, just before the tool calls or response
/// of the message it came with, and sent back on that message as received: in the tool loop,
/// and whenever the transcript is replayed. Both requests build the message from the entry,
/// so they stay the same, and a prompt cache keeps matching. DeepSeek requires this: when a
/// request has tools, every earlier assistant message must carry its `reasoning_content`,
/// including ones without tool calls, or the request fails with a 400. Other providers
/// accept the fields, and the model keeps its train of thought between rounds.
///
/// The fields are stored as received in the entry's metadata — `reasoning_details` as its
/// JSON text — and the reasoning text is the entry's segment, for display.
///
/// Hosts that serve Chat Completions don't agree on these fields: Groq rejects `reasoning`
/// on an assistant message, and Mistral rejects `reasoning_content`. So the entry records the
/// host of the API that wrote it, and the fields go back only to that host. A transcript
/// carried to another one replays the messages without them.
private struct ChatCompletionsReasoning {
    private enum Field {
        static let reasoning = "reasoning"
        static let reasoningContent = "reasoning_content"
        static let reasoningDetails = "reasoning_details"
        /// Metadata only: the host of the API that wrote the reasoning.
        static let host = "host"
    }

    private var reasoning = ""
    private var reasoningContent = ""
    /// The `reasoning_details` arrays received, in order; streamed chunks each carry some.
    private var details: [JSONValue] = []
    private var host = ""

    /// Reasoning to collect from a stream from the API at `host`.
    init(host: String?) {
        self.host = host ?? ""
    }

    init(reasoning: String?, reasoningContent: String?, details: [JSONValue], host: String?) {
        self.reasoning = reasoning ?? ""
        self.reasoningContent = reasoningContent ?? ""
        self.details = details
        self.host = host ?? ""
    }

    /// The fields kept in `entry`, for a request to `host`: empty for a missing entry,
    /// another provider's, or one written by another host.
    init(_ entry: Transcript.Reasoning?, sentTo host: String?) {
        guard let entry, entry.origin == .chatCompletions else { return }
        func string(_ key: String) -> String { (try? entry.metadata[key]?.value(String.self)) ?? "" }
        guard let host, !host.isEmpty, string(Field.host) == host else { return }
        self.host = host
        reasoning = string(Field.reasoning)
        reasoningContent = string(Field.reasoningContent)
        let json = string(Field.reasoningDetails)
        if !json.isEmpty, let value = try? JSONDecoder().decode(JSONValue.self, from: Data(json.utf8)) {
            details = [value]
        }
    }

    /// Adds a streamed chunk's reasoning. Text arrives in pieces, and `reasoning_details` in
    /// arrays to concatenate in order (OpenRouter's streaming).
    mutating func add(_ delta: OpenAIChatCompletionsChunk.Choice.Delta?) {
        guard let delta else { return }
        reasoning += delta.reasoning ?? ""
        reasoningContent += delta.reasoningContent ?? ""
        if let piece = delta.reasoningDetails { details.append(piece) }
    }

    /// The details as one array, as a provider expects them back.
    private var detailsValue: JSONValue? {
        var items: [JSONValue] = []
        for value in details {
            if case .array(let array) = value { items += array } else { items.append(value) }
        }
        return items.isEmpty ? nil : .array(items)
    }

    /// A reasoning entry for the transcript; `nil` when the message had no reasoning.
    var entry: Transcript.Reasoning? {
        var metadata: [String: GeneratedContent] = [:]
        if !reasoning.isEmpty { metadata[Field.reasoning] = GeneratedContent(reasoning) }
        if !reasoningContent.isEmpty { metadata[Field.reasoningContent] = GeneratedContent(reasoningContent) }
        if let detailsValue, let data = try? JSONEncoder().encode(detailsValue) {
            metadata[Field.reasoningDetails] = GeneratedContent(String(decoding: data, as: UTF8.self))
        }
        guard !metadata.isEmpty else { return nil }
        if !host.isEmpty { metadata[Field.host] = GeneratedContent(host) }
        let id = UUID().uuidString
        let text = reasoningContent.isEmpty ? reasoning : reasoningContent
        return Transcript.Reasoning(
            id: id,
            origin: .chatCompletions,
            metadata: metadata,
            segments: text.isEmpty ? [] : [.text(.init(id: id + ":text", content: text))]
        )
    }

    /// The fields to send back on the assistant message.
    var fields: [String: JSONValue] {
        var fields: [String: JSONValue] = [:]
        if !reasoning.isEmpty { fields[Field.reasoning] = .string(reasoning) }
        if !reasoningContent.isEmpty { fields[Field.reasoningContent] = .string(reasoningContent) }
        if let detailsValue { fields[Field.reasoningDetails] = detailsValue }
        return fields
    }
}

/// A prompt as OpenAI is sent it: in a transcript's history, and added to a response in
/// progress (`pendingPrompts`), in the same form.
private func openAIUserMessage(_ prompt: Transcript.Prompt) -> OpenAIMessage {
    OpenAIMessage(role: .user, content: .blocks(convertSegmentsToOpenAIBlocks(prompt.segments)))
}

extension Transcript {
    /// The transcript as messages for a request to the API at `host`.
    fileprivate func toOpenAIMessages(host: String?) -> [OpenAIMessage] {
        var messages = [OpenAIMessage]()
        // A Chat Completions reasoning entry goes back on the assistant message right after
        // it, when the request goes to the host that wrote it.
        var pendingReasoning: Transcript.Reasoning?
        for item in replayEntries {
            let reasoning = pendingReasoning
            pendingReasoning = nil
            switch item {
            case .instructions(let instructions):
                messages.append(
                    .init(
                        role: .system,
                        content: .blocks(convertSegmentsToOpenAIBlocks(instructions.segments))
                    )
                )
            case .prompt(let prompt):
                messages.append(openAIUserMessage(prompt))
            case .reasoning(let entry):
                // Other providers' and hosts' reasoning stays display history.
                pendingReasoning = entry
                continue
            case .response(let response):
                messages.append(
                    .init(
                        role: .assistant,
                        content: .blocks(convertSegmentsToOpenAIBlocks(response.segments)),
                        reasoning: ChatCompletionsReasoning(reasoning, sentTo: host).fields
                    )
                )
            case .toolCalls(let toolCalls):
                messages.append(toolCallsMessage(toolCalls, reasoning: reasoning, host: host))
            case .toolOutput(let toolOutput):
                messages.append(
                    .init(
                        role: .tool(id: toolOutput.id),
                        content: .text(convertSegmentsToToolContentString(toolOutput.segments))
                    )
                )
            }
        }
        return messages
    }
}

private struct OpenAIMessage: Hashable, Codable, Sendable {
    enum Role: Hashable, Codable, Sendable {
        case system, user, assistant, raw(rawContent: JSONValue), tool(id: String)

        var description: String {
            switch self {
            case .system: return "system"
            case .user: return "user"
            case .assistant: return "assistant"
            case .tool(id: _): return "tool"
            case .raw(rawContent: _): return "raw"
            }
        }
    }

    enum Content: Hashable, Codable, Sendable {
        case text(String)
        case blocks([Block])
    }

    let role: Role
    let content: Content
    /// Reasoning fields sent back on an assistant message (``ChatCompletionsReasoning``).
    var reasoning: [String: JSONValue] = [:]

    /// This message with the data of its local image files in place of their URLs,
    /// for a request to `baseURL` that sends the message's images.
    func readingLocalImages(sentTo baseURL: URL) throws -> OpenAIMessage {
        guard case .blocks(let blocks) = content else { return self }
        let readBlocks = try blocks.map { block in
            guard case .imageURL(let url) = block else { return block }
            return .imageURL(try LocalImageFile.sendableURL(for: url, provider: "OpenAI", baseURL: baseURL))
        }
        return OpenAIMessage(role: role, content: .blocks(readBlocks), reasoning: reasoning)
    }

    /// The message's content as the Responses API's text-only assistant content,
    /// with an `<image>` placeholder for each image, as in tool outputs.
    var responsesAssistantText: String {
        switch content {
        case .text(let text):
            return text
        case .blocks(let blocks):
            return blocks.map { block in
                switch block {
                case .text(let text): return text
                case .imageURL: return "<image>"
                }
            }.joined(separator: "\n")
        }
    }

    func contentAsJsonValue(for apiVariant: OpenAILanguageModel.APIVariant) -> JSONValue {
        switch content {
        case .text(let text):
            switch apiVariant {
            case .chatCompletions:
                return .string(text)
            case .responses:
                return .array([.object(["type": .string("text"), "text": .string(text)])])
            }
        case .blocks(let blocks):
            switch apiVariant {
            case .chatCompletions:
                return .array(blocks.map { $0.jsonValueForChatCompletions })
            case .responses:
                return .array(blocks.map { $0.jsonValueForResponses })
            }
        }
    }

    func jsonValue(for apiVariant: OpenAILanguageModel.APIVariant) -> JSONValue {
        switch role {
        case .raw(rawContent: let rawContent):
            return rawContent

        case .tool(id: let id):
            switch apiVariant {
            case .chatCompletions:
                return .object([
                    "role": .string(role.description),
                    "tool_call_id": .string(id),
                    "content": contentAsJsonValue(for: apiVariant),
                ])
            case .responses:
                return .object([
                    "type": .string("function_call_output"),
                    "call_id": .string(id),
                    "content": contentAsJsonValue(for: apiVariant),
                ])
            }

        case .system, .user, .assistant:
            var message: [String: JSONValue] = [
                "role": .string(role.description),
                "content": contentAsJsonValue(for: apiVariant),
            ]
            if apiVariant == .chatCompletions {
                message.merge(reasoning) { current, _ in current }
            }
            return .object(message)
        }
    }

}

private enum Block: Hashable, Codable, Sendable {
    case text(String)
    case imageURL(String)

    var jsonValueForChatCompletions: JSONValue {
        switch self {
        case .text(let text):
            return .object(["type": .string("text"), "text": .string(text)])
        case .imageURL(let url):
            return .object([
                "type": .string("image_url"),
                "image_url": .object(["url": .string(url)]),
            ])
        }
    }

    var jsonValueForResponses: JSONValue {
        switch self {
        case .text(let text):
            return .object(["type": .string("text"), "text": .string(text)])
        case .imageURL(let url):
            // Responses API uses input_image at top-level input, but inside messages we mirror block
            return .object([
                "type": .string("input_image"),
                "image_url": .object(["url": .string(url)]),
            ])
        }
    }
}

private func convertSegmentsToOpenAIBlocks(_ segments: [Transcript.Segment]) -> [Block] {
    var blocks: [Block] = []
    blocks.reserveCapacity(segments.count)
    for segment in segments {
        switch segment {
        case .text(let text):
            blocks.append(.text(text.content))
        case .structure(let structured):
            switch structured.content.kind {
            case .string(let text):
                blocks.append(.text(text))
            default:
                blocks.append(.text(structured.content.jsonString))
            }
        case .image(let image):
            switch image.attachment.source {
            case .url(let url):
                blocks.append(.imageURL(url.absoluteString))
            case .data(let data, let mimeType):
                let b64 = data.base64EncodedString()
                let dataURL = "data:\(normalizedImageMIMEType(mimeType));base64,\(b64)"
                blocks.append(.imageURL(dataURL))
            }
        }
    }
    return blocks
}

/// Converts a list of transcript segments to a string representation suitable for tool message content.
private func convertSegmentsToToolContentString(_ segments: [Transcript.Segment]) -> String {
    // Tool message content must be string (or text-only parts) per API spec.
    // String is used for broad provider compatibility.
    // Tool outputs only support text,
    // so an image segment becomes an `<image>` placeholder at its position.
    segments.map { segment in
        switch segment {
        case .text(let textSegment):
            return textSegment.content
        case .structure(let structuredSegment):
            switch structuredSegment.content.kind {
            case .string(let text): return text
            default: return structuredSegment.content.jsonString
            }
        case .image:
            return "<image>"
        }
    }.joined(separator: "\n")
}

private struct OpenAITool: Hashable, Codable, Sendable {
    let type: String
    let function: OpenAIFunction

    func jsonValue(for apiVariant: OpenAILanguageModel.APIVariant) -> JSONValue {
        switch apiVariant {
        case .chatCompletions:
            return .object([
                "type": .string(type),
                "function": function.jsonValue,
            ])
        case .responses:
            // Responses API expects name, description, and parameters at the top level
            var obj: [String: JSONValue] = [
                "type": .string(type),
                "name": .string(function.name),
                "description": .string(function.description),
            ]
            if let rawParameters = function.rawParameters {
                obj["parameters"] = rawParameters
            } else if let parameters = function.parameters {
                obj["parameters"] = parameters.jsonValue
            }
            return .object(obj)
        }
    }
}

private struct OpenAIFunction: Hashable, Codable, Sendable {
    let name: String
    let description: String
    let parameters: OpenAIParameters?
    // When available, prefer passing raw JSON Schema converted from GenerationSchema
    // to preserve nested object structures.
    let rawParameters: JSONValue?

    var jsonValue: JSONValue {
        var obj: [String: JSONValue] = [
            "name": .string(name),
            "description": .string(description),
        ]
        if let rawParameters {
            obj["parameters"] = rawParameters
        } else if let parameters {
            obj["parameters"] = parameters.jsonValue
        }
        return .object(obj)
    }
}

private struct OpenAIParameters: Hashable, Codable, Sendable {
    let type: String
    let properties: [String: OpenAISchema]
    let required: [String]

    var jsonValue: JSONValue {
        return .object([
            "type": .string(type),
            "properties": .object(properties.mapValues { $0.jsonValue }),
            "required": .array(required.map { .string($0) }),
        ])
    }
}

private struct OpenAISchema: Hashable, Codable, Sendable {
    let type: String
    let description: String?
    let enumValues: [String]?

    var jsonValue: JSONValue {
        var obj: [String: JSONValue] = ["type": .string(type)]
        if let description { obj["description"] = .string(description) }
        if let enumValues { obj["enum"] = .array(enumValues.map { .string($0) }) }
        return .object(obj)
    }
}

private struct OpenAIToolCall: Codable, Sendable {
    let id: String?
    let type: String?
    let function: OpenAIToolFunction?

    /// This call without an empty ID,
    /// which some Chat Completions servers send instead of omitting the field,
    /// so the call gets a generated ID.
    var removingEmptyID: OpenAIToolCall {
        id?.isEmpty == true ? .init(id: nil, type: type, function: function) : self
    }
}

private struct OpenAIToolFunction: Codable, Sendable {
    let name: String
    let arguments: String?
}

private enum OpenAIResponsesServerEvent: Decodable, Sendable {
    case outputTextDelta(ResponsesTextDelta)
    case refusalDelta(String)
    case refusalDone(String)
    case completed(Responses.Response?, isIncomplete: Bool)
    case failed(FailedResponse?)
    case ignored

    init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let type = try container.decodeIfPresent(String.self, forKey: .type)
        switch type {
        case "response.output_text.delta":
            self = .outputTextDelta(try ResponsesTextDelta(from: decoder))
        case "response.refusal.delta":
            if let delta = try container.decodeIfPresent(String.self, forKey: .delta) {
                self = .refusalDelta(delta)
            } else {
                self = .ignored
            }
        case "response.refusal.done":
            self = .refusalDone(try container.decodeIfPresent(String.self, forKey: .refusal) ?? "")
        case "response.completed", "response.incomplete":
            self = .completed(
                try container.decodeIfPresent(Responses.Response.self, forKey: .response),
                isIncomplete: type == "response.incomplete"
            )
        case "response.failed":
            self = .failed(try container.decodeIfPresent(FailedResponse.self, forKey: .response))
        default:
            self = .ignored
        }
    }

    private enum CodingKeys: String, CodingKey {
        case type
        case delta
        case refusal
        case response, usage
        case toolCall = "tool_call"
        case finishReason = "finish_reason"
    }
}

private struct OpenAIChatCompletionsChunk: Decodable, Sendable {
    struct Choice: Decodable, Sendable {
        struct Delta: Decodable, Sendable {
            let role: String?
            let content: String?
            let refusal: String?
            let toolCalls: [OpenAIStreamedToolCall.Delta]?
            let reasoning: String?
            let reasoningContent: String?
            let reasoningDetails: JSONValue?

            enum CodingKeys: String, CodingKey {
                case role, content, refusal, reasoning
                case toolCalls = "tool_calls"
                case reasoningContent = "reasoning_content"
                case reasoningDetails = "reasoning_details"
            }
        }
        /// Which completion the delta belongs to. Some compatible servers leave it out.
        let index: Int?
        let delta: Delta
        let finishReason: String?

        private enum CodingKeys: String, CodingKey {
            case index
            case delta
            case finishReason = "finish_reason"
        }
    }

    let id: String
    let choices: [Choice]
    let usage: ChatCompletionsUsage?
}

/// Tool arguments arrive in fragments, indexed within the assistant message.
private struct OpenAIStreamedToolCall {
    struct Delta: Decodable, Sendable {
        struct Function: Decodable, Sendable {
            let name: String?
            let arguments: String?
        }
        let index: Int?
        let id: String?
        let function: Function?
    }
    var id: String?
    var name = ""
    var arguments = ""

    var toolCall: OpenAIToolCall {
        .init(id: id, type: "function", function: .init(name: name, arguments: arguments))
    }
}

/// Accumulates streamed Chat Completions tool call deltas across OpenAI-compatible servers,
/// preserving non-empty IDs on continuation deltas, handling omitted indices, and keeping
/// distinct IDs separate when a server reuses an index,
/// and distinct indexes separate when a server reuses an ID.
///
/// A nameless, indexless delta that first supplies an ID continues
/// the one open call that has no ID yet.
/// If more than one such call is open, the delta can't be routed,
/// and ``toolCalls`` throws instead of returning split fragments.
private struct OpenAIStreamedToolCalls {
    private struct Entry {
        var index: Int?
        var call: OpenAIStreamedToolCall
    }

    private var entries: [Entry] = []
    private var slotByID: [String: Int] = [:]
    private var activeSlotByIndex: [Int: Int] = [:]
    private var lastSlot: Int?
    private var unresolvedID: String?

    mutating func append(_ delta: OpenAIStreamedToolCall.Delta) {
        let deltaID = delta.id.flatMap { $0.isEmpty ? nil : $0 }
        let startsNamedCall = delta.function?.name?.isEmpty == false
        let slot = resolveSlot(index: delta.index, id: deltaID, startsNamedCall: startsNamedCall)

        if let deltaID {
            entries[slot].call.id = deltaID
            slotByID[deltaID] = slot
        }
        if let name = delta.function?.name {
            entries[slot].call.name += name
        }
        if let arguments = delta.function?.arguments {
            entries[slot].call.arguments += arguments
        }
        if let index = delta.index {
            entries[slot].index = entries[slot].index ?? index
            activeSlotByIndex[index] = slot
        }
        lastSlot = slot
    }

    var toolCalls: [OpenAIToolCall] {
        get throws {
            if let unresolvedID {
                throw LanguageModelSession.GenerationError.decodingFailure(
                    .init(
                        debugDescription:
                            "Streamed tool call delta with ID '\(unresolvedID)' has no index or name "
                            + "and matches more than one open tool call"
                    )
                )
            }
            return orderedToolCalls
        }
    }

    private var orderedToolCalls: [OpenAIToolCall] {
        if entries.allSatisfy({ $0.index != nil }) {
            return entries.enumerated()
                .sorted { lhs, rhs in
                    let leftIndex = lhs.element.index!
                    let rightIndex = rhs.element.index!
                    return leftIndex != rightIndex ? leftIndex < rightIndex : lhs.offset < rhs.offset
                }
                .map(\.element.call.toolCall)
        }
        return entries.map(\.call.toolCall)
    }

    private mutating func resolveSlot(index: Int?, id: String?, startsNamedCall: Bool) -> Int {
        // Calls at different indexes can share an ID, so an index that differs decides.
        // Some servers send every call at one index, so there the ID decides.
        if let index {
            let active = activeSlotByIndex[index]
            // A name at an index without a call starts one.
            if let id, active != nil || !startsNamedCall,
                let existing = entries.lastIndex(where: {
                    $0.call.id == id && ($0.index == nil || $0.index == index)
                })
            {
                return existing
            }
            if let active, id == nil || entries[active].call.id == nil {
                return active
            }
            return createSlot(index: index)
        }
        if let id, let existing = slotByID[id] {
            return existing
        }
        if let id {
            if !startsNamedCall {
                let candidates = openSlotsWithoutID
                if candidates.count == 1 {
                    return candidates[0]
                }
                if candidates.count > 1 {
                    unresolvedID = unresolvedID ?? id
                }
            }
            return createSlot(index: nil)
        }
        if let lastSlot {
            return lastSlot
        }
        return createSlot(index: nil)
    }

    /// Calls without an ID that can still receive deltas:
    /// the active call for each index, and the most recent call.
    private var openSlotsWithoutID: [Int] {
        var slots = Set(activeSlotByIndex.values)
        if let lastSlot { slots.insert(lastSlot) }
        return slots.filter { entries[$0].call.id == nil }.sorted()
    }

    private mutating func createSlot(index: Int?) -> Int {
        let slot = entries.count
        entries.append(Entry(index: index, call: OpenAIStreamedToolCall()))
        return slot
    }
}

private struct OpenAIToolInvocationResult {
    let call: Transcript.ToolCall
    let output: Transcript.ToolOutput
}

private enum OpenAIToolResolutionOutcome {
    case stop(calls: [Transcript.ToolCall])
    case invocations([OpenAIToolInvocationResult])
}

private func resolveToolCalls(
    _ toolCalls: [OpenAIToolCall],
    requestContext: LanguageModelSession.RequestContext,
    currentRoundEntries: [Transcript.Entry],
    providerMetadata: [String: String]? = nil,
    session: LanguageModelSession
) async throws -> (calls: Transcript.ToolCalls, outcome: OpenAIToolResolutionOutcome) {
    var transcriptCalls: [Transcript.ToolCall] = []
    transcriptCalls.reserveCapacity(toolCalls.count)
    for call in toolCalls {
        guard let function = call.function else { continue }
        let args = try toolArguments(json: function.arguments, tool: function.name, provider: "OpenAI")
        let callID = call.id ?? UUID().uuidString
        transcriptCalls.append(
            Transcript.ToolCall(
                id: callID,
                toolName: function.name,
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
        return (
            callsEntry,
            .invocations(invocations.map { .init(call: $0.call, output: $0.output) })
        )
    }
}

// MARK: - Converters

private func openAIMessages(
    from transcript: Transcript,
    replacing currentRoundEntries: [Transcript.Entry],
    with continuation: [OpenAIMessage],
    hasDynamicProfile: Bool,
    host: String?
) -> [OpenAIMessage] {
    toolContinuationMessages(
        from: transcript,
        replacing: currentRoundEntries,
        with: continuation,
        hasDynamicProfile: hasDynamicProfile,
        convert: { $0.toOpenAIMessages(host: host) }
    )
}

private func convertToolToOpenAIFormat(_ tool: any Tool) -> OpenAITool {
    // Prefer passing through a JSONSchema value built from GenerationSchema
    // where possible; fallback to minimal type/required map.
    let rawParameters: JSONValue?

    // Handle the case where the schema has a root reference
    if let resolvedSchema = tool.parameters.withResolvedRoot() {
        rawParameters = try? resolvedSchema.jsonValue(constantsAsEnums: true)
    } else {
        rawParameters = try? tool.parameters.jsonValue(constantsAsEnums: true)
    }

    let fn = OpenAIFunction(
        name: tool.name,
        description: tool.description,
        parameters: nil,
        rawParameters: rawParameters
    )
    return OpenAITool(type: "function", function: fn)
}

/// The finish reason of a Chat Completions reply, if it says that the reply was cut off.
private func cutOffReason(_ finishReason: String?) -> String? {
    // Compatible servers have reasons of their own:
    // DeepSeek sends `insufficient_system_resource` and `aborted`,
    // Mistral sends `model_length` and `error`, and OpenRouter sends `error`.
    let cutOffReasons = [
        "length", "content_filter", "insufficient_system_resource", "aborted", "model_length", "error",
    ]
    return finishReason.flatMap { cutOffReasons.contains($0) ? $0 : nil }
}

private func extractTextFromOutput(_ output: [JSONValue]?) -> String? {
    guard let output else { return nil }

    var textParts: [String] = []
    for block in output {
        if case let .object(obj) = block,
            case let .string(type)? = obj["type"],
            type == "message",
            case let .array(contentBlocks)? = obj["content"]
        {
            for contentBlock in contentBlocks {
                if case let .object(contentObj) = contentBlock,
                    case let .string(contentType)? = contentObj["type"],
                    contentType == "output_text",
                    case let .string(text)? = contentObj["text"]
                {
                    textParts.append(text)
                }
            }
        }
    }

    return textParts.isEmpty ? nil : textParts.joined()
}

private func extractResponseText(outputText: String?, output: [JSONValue]?) -> String? {
    if let outputText, !outputText.isEmpty { return outputText }
    return extractTextFromOutput(output)
}

private func extractToolCallsFromOutput(_ output: [JSONValue]?) -> [OpenAIToolCall] {
    guard let output else { return [] }

    var toolCalls: [OpenAIToolCall] = []
    for block in output {
        if case let .object(obj) = block,
            case let .string(type)? = obj["type"]
        {
            // Handle direct function_call at top level
            if type == "function_call" {
                // Responses API uses "call_id", Chat Completions uses "id"
                guard
                    let id = (obj["call_id"] ?? obj["id"]).flatMap({
                        if case .string(let s) = $0 { return s } else { return nil }
                    }),
                    let name = obj["name"].flatMap({ if case .string(let s) = $0 { return s } else { return nil } })
                else { continue }

                let argsString: String?
                if let args = obj["arguments"] {
                    if case let .object(argObj) = args {
                        let argsData = try? JSONEncoder().encode(JSONValue.object(argObj))
                        argsString = argsData.flatMap { String(data: $0, encoding: .utf8) }
                    } else if case let .string(str) = args {
                        argsString = str
                    } else {
                        argsString = nil
                    }
                } else {
                    argsString = nil
                }

                let toolCall = OpenAIToolCall(
                    id: id,
                    type: "function",
                    function: OpenAIToolFunction(name: name, arguments: argsString)
                )
                toolCalls.append(toolCall)
            }
            // Handle message with nested content blocks
            else if type == "message", case let .array(contentBlocks)? = obj["content"] {
                for contentBlock in contentBlocks {
                    if case let .object(contentObj) = contentBlock,
                        case let .string(contentType)? = contentObj["type"],
                        (contentType == "tool_call" || contentType == "tool_use")
                    {
                        guard
                            let id = contentObj["id"].flatMap({
                                if case .string(let s) = $0 { return s } else { return nil }
                            }),
                            let name = contentObj["name"].flatMap({
                                if case .string(let s) = $0 { return s } else { return nil }
                            })
                        else { continue }

                        let argsString: String?
                        if let args = contentObj["arguments"] {
                            if case let .object(argObj) = args {
                                let argsData = try? JSONEncoder().encode(JSONValue.object(argObj))
                                argsString = argsData.flatMap { String(data: $0, encoding: .utf8) }
                            } else if case let .string(str) = args {
                                argsString = str
                            } else {
                                argsString = nil
                            }
                        } else if let input = contentObj["input"] {
                            if case let .object(argObj) = input {
                                let argsData = try? JSONEncoder().encode(JSONValue.object(argObj))
                                argsString = argsData.flatMap { String(data: $0, encoding: .utf8) }
                            } else if case let .string(str) = input {
                                argsString = str
                            } else {
                                argsString = nil
                            }
                        } else {
                            argsString = nil
                        }

                        let toolCall = OpenAIToolCall(
                            id: id,
                            type: "function",
                            function: OpenAIToolFunction(name: name, arguments: argsString)
                        )
                        toolCalls.append(toolCall)
                    }
                }
            }
        }
    }

    return toolCalls
}

// MARK: - Errors

/// Errors that can occur when using ``OpenAILanguageModel``.
///
/// - Note: This API is exclusive to AnyLanguageModel
///   and using it means your code is no longer drop-in compatible
///   with the Foundation Models framework.
public enum OpenAILanguageModelError: LocalizedError {
    /// The response contained no output to use.
    ///
    /// The Chat Completions API returned no choices,
    /// or the Responses API returned no JSON for structured output.
    case noResponseGenerated

    /// The Responses API sent a `response.failed` event while streaming,
    /// or a response with the status `failed`.
    ///
    /// A request that is too long for the model throws
    /// ``LanguageModelSession/GenerationError/exceededContextWindowSize(_:)`` instead.
    ///
    /// - Parameters:
    ///   - code: The error code from the failed response, if the server sent one.
    ///   - message: The error message from the failed response, if the server sent one.
    case streamFailed(code: String?, message: String?)

    public var errorDescription: String? {
        switch self {
        case .noResponseGenerated:
            return "No response was generated by the model"
        case .streamFailed(let code, let message):
            return streamFailureDescription(code: code, message: message)
        }
    }
}

private struct ChatCompletionsUsage: Decodable, Sendable {
    let promptTokens: Int?
    let completionTokens: Int?
    let promptTokensDetails: ResponsesUsage.InputDetails?
    let completionTokensDetails: ResponsesUsage.OutputDetails?

    enum CodingKeys: String, CodingKey {
        case promptTokens = "prompt_tokens"
        case completionTokens = "completion_tokens"
        case promptTokensDetails = "prompt_tokens_details"
        case completionTokensDetails = "completion_tokens_details"
    }

    var reportedUsage: ReportedUsage? {
        ReportedUsage(
            input: .init(totalTokenCount: promptTokens, cachedTokenCount: promptTokensDetails?.cachedTokens),
            output: .init(
                totalTokenCount: completionTokens,
                reasoningTokenCount: completionTokensDetails?.reasoningTokens
            )
        ).normalized
    }
}
