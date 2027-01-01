import Foundation
import HTTPTypes
#if !os(WASI)
    import HTTPTypesFoundation
#endif
import JSONSchema

#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

/// A language model that connects to APIs conforming to the
/// [Open Responses](https://www.openresponses.org) specification.
///
/// Open Responses defines a shared schema for multi-provider, interoperable LLM
/// interfaces based on the OpenAI Responses API. Use this model with any
/// provider that implements the Open Responses spec (e.g. OpenAI, OpenRouter,
/// or other compatible endpoints).
///
/// ```swift
/// let model = OpenResponsesLanguageModel(
///     baseURL: URL(string: "https://openrouter.ai/api/v1/")!,
///     apiKey: "your-api-key",
///     model: "openai/gpt-4o-mini"
/// )
/// ```
public struct OpenResponsesLanguageModel: LanguageModel, ProfileRequestIdentifiedLanguageModel {
    /// The reason the model is unavailable.
    /// This model is always available.
    public typealias UnavailableReason = Never

    /// Custom generation options for Open Responses–compatible APIs.
    ///
    /// Reached through `GenerationOptions[custom: OpenResponsesLanguageModel.self]`,
    /// an AnyLanguageModel extension.
    ///
    /// Includes Open Responses–specific fields such as ``toolChoice`` (including
    /// ``ToolChoice/allowedTools(tools:mode:)``), ``allowedTools``, and
    /// reasoning/text options. Use ``extraBody`` for parameters not yet modeled.
    public struct CustomGenerationOptions: AnyLanguageModel.CustomGenerationOptions, Codable, Sendable {
        /// Controls which tool the model should use, if any.
        ///
        /// Use ``ToolChoice/function(name:)`` to make the model call a specific function,
        /// or ``ToolChoice/allowedTools(tools:mode:)``
        /// to restrict the model to some of the tools.
        /// To let the model choose whether to call tools,
        /// to require a tool call, or to prevent tool calls,
        /// set ``GenerationOptions/toolCallingMode`` instead;
        /// the cases of ``ToolChoice`` for those modes are deprecated.
        ///
        /// When set, it takes precedence over ``GenerationOptions/toolCallingMode``.
        public var toolChoice: ToolChoice?

        /// The list of tools that are permitted for this request.
        /// When set, the model may only call tools in this list.
        public var allowedTools: [String]?

        /// Nucleus sampling parameter, between 0 and 1.
        /// The model considers only the tokens with the top cumulative probability.
        public var topP: Double?

        /// Penalizes new tokens based on whether they appear in the text so far.
        public var presencePenalty: Double?

        /// Penalizes new tokens based on their frequency in the text so far.
        public var frequencyPenalty: Double?

        /// Whether the model may call multiple tools in parallel.
        public var parallelToolCalls: Bool?

        /// The maximum number of tool calls the model may make while generating the response.
        public var maxToolCalls: Int?

        /// Reasoning effort for reasoning-capable models.
        public var reasoningEffort: ReasoningEffort?

        /// Configuration options for reasoning behavior.
        public var reasoning: ReasoningConfiguration?

        /// Controls the level of detail in generated text output.
        public var verbosity: Verbosity?

        /// The maximum number of tokens the model may generate for this response.
        public var maxOutputTokens: Int?

        /// Whether to store the response so it can be retrieved later.
        public var store: Bool?

        /// Set of key-value pairs attached to the request.
        /// Keys are strings with a maximum length of 64 characters;
        /// values are strings with a maximum length of 512 characters.
        public var metadata: [String: String]?

        /// A stable identifier used for safety monitoring and abuse detection.
        public var safetyIdentifier: String?

        /// Controls how the service truncates the input when it exceeds the model context window.
        public var truncation: Truncation?

        /// Additional parameters merged into the request body (applied last).
        public var extraBody: [String: JSONValue]?

        /// Controls which tool the model should use, if any.
        /// See [tool_choice](https://www.openresponses.org/reference#tool_choice) in the Open Responses reference.
        ///
        /// Use ``function(name:)`` to make the model call a specific function,
        /// or ``allowedTools(tools:mode:)`` to restrict the model to some of the tools.
        /// The other cases are deprecated
        /// in favor of ``GenerationOptions/toolCallingMode``,
        /// which works with every model that supports tool calling.
        public enum ToolChoice: Hashable, Codable, Sendable {
            /// Restrict the model from calling any tools.
            @available(*, deprecated, message: "Set `GenerationOptions.toolCallingMode` to `.disallowed` instead.")
            case none
            /// Let the model choose the tools from among the provided set.
            @available(*, deprecated, message: "Set `GenerationOptions.toolCallingMode` to `.allowed` instead.")
            case auto
            /// Require the model to call a tool.
            @available(*, deprecated, message: "Set `GenerationOptions.toolCallingMode` to `.required` instead.")
            case required
            /// Require the model to call the named function.
            case function(name: String)
            /// Restrict tool calls to the given tools with the specified mode.
            case allowedTools(tools: [String], mode: AllowedToolsMode = .auto)

            private enum CodingKeys: String, CodingKey {
                case type
                case name
                case tools
                case mode
            }

            private enum ToolType: String {
                case function
                case allowedTools = "allowed_tools"
            }

            private static func decodeToolDescriptorArray(
                container: KeyedDecodingContainer<CodingKeys>,
                key: CodingKeys
            ) throws -> [String] {
                var arr = try container.nestedUnkeyedContainer(forKey: key)
                var names: [String] = []
                while !arr.isAtEnd {
                    if let name = try? arr.decode(String.self) {
                        names.append(name)
                        continue
                    }
                    let nested = try arr.nestedContainer(keyedBy: ToolDescriptorCodingKeys.self)
                    let typeStr = try nested.decode(String.self, forKey: .type)
                    guard typeStr == "function" else {
                        throw DecodingError.dataCorruptedError(
                            forKey: key,
                            in: container,
                            debugDescription: "Unsupported tool descriptor type: \(typeStr)"
                        )
                    }
                    names.append(try nested.decode(String.self, forKey: .name))
                }
                return names
            }

            private enum ToolDescriptorCodingKeys: String, CodingKey {
                case type
                case name
            }

            private struct ToolDescriptorEncodable: Encodable {
                let name: String
                func encode(to encoder: Encoder) throws {
                    var c = encoder.container(keyedBy: ToolDescriptorCodingKeys.self)
                    try c.encode(ToolType.function.rawValue, forKey: .type)
                    try c.encode(name, forKey: .name)
                }
            }

            public init(from decoder: Decoder) throws {
                if let singleValueContainer = try? decoder.singleValueContainer(),
                    let stringValue = try? singleValueContainer.decode(String.self)
                {
                    guard let choice = Self.decodedDeprecatedCase(stringValue) else {
                        throw DecodingError.dataCorruptedError(
                            in: singleValueContainer,
                            debugDescription: "Invalid tool_choice string value: \(stringValue)"
                        )
                    }
                    self = choice
                    return
                }
                let container = try decoder.container(keyedBy: CodingKeys.self)
                let typeString = try container.decode(String.self, forKey: .type)
                switch ToolType(rawValue: typeString) {
                case .function?:
                    let name = try container.decode(String.self, forKey: .name)
                    self = .function(name: name)
                case .allowedTools?:
                    let tools = try Self.decodeToolDescriptorArray(container: container, key: .tools)
                    let mode = try container.decodeIfPresent(AllowedToolsMode.self, forKey: .mode) ?? .auto
                    self = .allowedTools(tools: tools, mode: mode)
                case nil:
                    throw DecodingError.dataCorruptedError(
                        forKey: .type,
                        in: container,
                        debugDescription: "Unsupported tool_choice type: \(typeString)"
                    )
                }
            }

            public func encode(to encoder: Encoder) throws {
                switch self {
                case .none:
                    var container = encoder.singleValueContainer()
                    try container.encode("none")
                case .auto:
                    var container = encoder.singleValueContainer()
                    try container.encode("auto")
                case .required:
                    var container = encoder.singleValueContainer()
                    try container.encode("required")
                case .function(let name):
                    var container = encoder.container(keyedBy: CodingKeys.self)
                    try container.encode(ToolType.function.rawValue, forKey: .type)
                    try container.encode(name, forKey: .name)
                case .allowedTools(let tools, let mode):
                    var container = encoder.container(keyedBy: CodingKeys.self)
                    try container.encode(ToolType.allowedTools.rawValue, forKey: .type)
                    try container.encode(
                        tools.map { ToolDescriptorEncodable(name: $0) },
                        forKey: .tools
                    )
                    if mode != .auto {
                        try container.encode(mode, forKey: .mode)
                    }
                }
            }

            /// How to select a tool from the allowed set.
            /// See [AllowedToolChoice](https://www.openresponses.org/reference#allowedtoolchoice) in the Open Responses reference.
            public enum AllowedToolsMode: String, Hashable, Codable, Sendable {
                /// Restrict the model from calling any tools.
                case none
                /// Let the model choose the tools from among the provided set.
                case auto
                /// Require the model to call a tool.
                case required
            }
        }

        /// Reasoning effort level for models that support extended reasoning.
        /// See [ReasoningEffortEnum](https://www.openresponses.org/reference#reasoningeffortenum) in the Open Responses reference.
        public enum ReasoningEffort: String, Hashable, Codable, Sendable {
            /// Restrict the model from performing any reasoning before emitting a final answer.
            case none
            /// Use a lower reasoning effort for faster responses.
            case low
            /// Use a balanced reasoning effort.
            case medium
            /// Use a higher reasoning effort to improve answer quality.
            case high
            /// Use the maximum reasoning effort available.
            case xhigh
        }

        /// Configuration options for reasoning behavior.
        /// See [ReasoningParam](https://www.openresponses.org/reference#reasoningparam) in the Open Responses reference.
        public struct ReasoningConfiguration: Hashable, Codable, Sendable {
            /// The level of reasoning effort the model should apply.
            /// Higher effort may increase latency and cost.
            public var effort: ReasoningEffort?
            /// Controls whether the response includes a reasoning summary
            /// (e.g. `concise`, `detailed`, or `auto`).
            public var summary: String?

            /// Creates a reasoning configuration.
            ///
            /// - Parameters:
            ///   - effort: The level of reasoning effort the model should apply.
            ///   - summary: Optional reasoning summary preference for the model.
            public init(effort: ReasoningEffort? = nil, summary: String? = nil) {
                self.effort = effort
                self.summary = summary
            }
        }

        /// Controls the level of detail in generated text output.
        /// See [VerbosityEnum](https://www.openresponses.org/reference#verbosityenum) in the Open Responses reference.
        public enum Verbosity: String, Hashable, Codable, Sendable {
            /// Instruct the model to emit less verbose final responses.
            case low
            /// Use the model's default verbosity setting.
            case medium
            /// Instruct the model to emit more verbose final responses.
            case high
        }

        /// Controls how the service truncates the input when it exceeds the model context window.
        /// See [TruncationEnum](https://www.openresponses.org/reference#truncationenum) in the Open Responses reference.
        public enum Truncation: String, Hashable, Codable, Sendable {
            /// Let the service decide how to truncate.
            case auto
            /// Disable service truncation.
            /// Context over the model's context limit will result in a 400 error.
            case disabled
        }

        enum CodingKeys: String, CodingKey {
            case toolChoice = "tool_choice"
            case allowedTools = "allowed_tools"
            case topP = "top_p"
            case presencePenalty = "presence_penalty"
            case frequencyPenalty = "frequency_penalty"
            case parallelToolCalls = "parallel_tool_calls"
            case maxToolCalls = "max_tool_calls"
            case reasoningEffort = "reasoning_effort"
            case reasoning
            case verbosity
            case maxOutputTokens = "max_output_tokens"
            case store
            case metadata
            case safetyIdentifier = "safety_identifier"
            case truncation
            case extraBody = "extra_body"
        }

        /// Creates custom generation options with the given Open Responses–specific parameters.
        ///
        /// - Parameters:
        ///   - toolChoice: Controls which tool the model should use, if any.
        ///   - allowedTools: The list of tools that are permitted for this request.
        ///   - topP: Nucleus sampling parameter, between 0 and 1.
        ///   - presencePenalty: Penalizes new tokens based on whether they appear in the text so far.
        ///   - frequencyPenalty: Penalizes new tokens based on their frequency in the text so far.
        ///   - parallelToolCalls: Whether the model may call multiple tools in parallel.
        ///   - maxToolCalls: The maximum number of tool calls the model may make while generating the response.
        ///   - reasoningEffort: Reasoning effort for reasoning-capable models.
        ///   - reasoning: Configuration options for reasoning behavior.
        ///   - verbosity: Controls the level of detail in generated text output.
        ///   - maxOutputTokens: The maximum number of tokens the model may generate for this response.
        ///   - store: Whether to store the response so it can be retrieved later.
        ///   - metadata: Key-value pairs (keys max 64 chars, values max 512 chars).
        ///   - safetyIdentifier: A stable identifier used for safety monitoring and abuse detection.
        ///   - truncation: Controls how the service truncates input when it exceeds the context window.
        ///   - extraBody: Additional parameters merged into the request body.
        public init(
            toolChoice: ToolChoice? = nil,
            allowedTools: [String]? = nil,
            topP: Double? = nil,
            presencePenalty: Double? = nil,
            frequencyPenalty: Double? = nil,
            parallelToolCalls: Bool? = nil,
            maxToolCalls: Int? = nil,
            reasoningEffort: ReasoningEffort? = nil,
            reasoning: ReasoningConfiguration? = nil,
            verbosity: Verbosity? = nil,
            maxOutputTokens: Int? = nil,
            store: Bool? = nil,
            metadata: [String: String]? = nil,
            safetyIdentifier: String? = nil,
            truncation: Truncation? = nil,
            extraBody: [String: JSONValue]? = nil
        ) {
            self.toolChoice = toolChoice
            self.allowedTools = allowedTools
            self.topP = topP
            self.presencePenalty = presencePenalty
            self.frequencyPenalty = frequencyPenalty
            self.parallelToolCalls = parallelToolCalls
            self.maxToolCalls = maxToolCalls
            self.reasoningEffort = reasoningEffort
            self.reasoning = reasoning
            self.verbosity = verbosity
            self.maxOutputTokens = maxOutputTokens
            self.store = store
            self.metadata = metadata
            self.safetyIdentifier = safetyIdentifier
            self.truncation = truncation
            self.extraBody = extraBody
        }
    }

    /// Base URL for the API endpoint.
    public let baseURL: URL

    /// Closure that provides the API key for authentication.
    private let tokenProvider: @Sendable () -> String

    /// Model identifier to use for generation.
    public let model: String

    /// How long to wait for a streamed response to start. With URLSession, it's how long to
    /// wait for each part of the response, so it applies while the response streams too.
    /// With AsyncHTTPClient's shared client, that wait is 180 seconds, or this long if it's longer.
    public let responseStartTimeout: Duration?

    private let transport: any HTTPTransport
    let profileRequestIdentity = UUID()

    /// Creates an Open Responses language model.
    ///
    /// - Parameters:
    ///   - baseURL: Base URL for the API (e.g. `https://api.openai.com/v1/` or `https://openrouter.ai/api/v1/`). Must end with `/`.
    ///   - apiKey: API key or closure that returns it.
    ///   - model: Model identifier (e.g. `gpt-4o-mini` or provider-specific id).
    ///   - responseStartTimeout: How long to wait for a streamed response to start, or `nil`, the
    ///     default, for the transport to decide: a URL session waits as its configuration says, and
    ///     AsyncHTTPClient up to 180 seconds. On Linux, a URL session waits whole seconds, so it
    ///     rounds up to the next one.
    ///   - transport: How it sends its requests: by default ``makeDefaultTransport()``.
    public init(
        baseURL: URL,
        apiKey tokenProvider: @escaping @autoclosure @Sendable () -> String,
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
        self.model = model
        self.responseStartTimeout = responseStartTimeout
        self.transport = transport
    }

    /// Creates a model that sends its requests with `session`.
    @available(*, deprecated, renamed: "init(baseURL:apiKey:model:transport:)")
    public init(
        baseURL: URL,
        apiKey tokenProvider: @escaping @autoclosure @Sendable () -> String,
        model: String,
        session: HTTPSession
    ) {
        self.init(baseURL: baseURL, apiKey: tokenProvider(), model: model, transport: session)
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
        return try await respondWithOpenResponses(
            prompt: prompt,
            generating: type,
            schema: schema,
            includeSchemaInPrompt: includeSchemaInPrompt,
            options: options,
            session: session
        )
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
        let url = baseURL.appendingPathComponent("responses")
        // Open Responses follows OpenAI's structured outputs, which need an object root.
        let responseSchema = ProviderResponseSchema(schema, generating: type, wrapping: .nonObjectRoots)
        let stream = AsyncThrowingStream<LanguageModelSession.ResponseStream<Content>.Snapshot, any Error> {
            continuation in
            let task = Task {
                var state = StreamingResponseState<Content>(wrapperProperty: responseSchema.wrapperProperty)
                do {
                    var inFlightMessages: [OpenResponsesMessage] = []
                    let toolRounds = session.toolRoundLimit(for: "Open Responses", options: options)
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
                        let tools: [OpenResponsesTool]? =
                            requestContext.tools.isEmpty
                            ? nil : requestContext.tools.map(convertToolToOpenResponsesFormat)
                        let messages = openResponsesMessages(
                            from: requestContext.transcript.saying(schemaInstructions),
                            replacing: state.entries,
                            with: inFlightMessages,
                            hasDynamicProfile: requestContext.hasDynamicProfile
                        )
                        let params = try OpenResponsesAPI.createRequestBody(
                            baseURL: baseURL,
                            model: model,
                            messages: messages,
                            tools: tools,
                            generating: type,
                            schema: responseSchema.schema,
                            options: requestContext.options,
                            stream: true
                        )
                        let body = try encodeRequestBody(params)
                        let events: AsyncThrowingStream<OpenResponsesStreamEvent, any Error> =
                            transport.fetchEventStream(
                                HTTPRequest(
                                    method: .post,
                                    url: url,
                                    headerFields: buildHeaders()
                                ),
                                body: body,
                                timeout: responseStartTimeout
                            )
                        var toolCalls: [OpenResponsesToolCall] = []
                        var refusal = ResponsesStreamRefusal()
                        var streamedText = ResponsesStreamText()
                        var cutOffReason: String?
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
                                cutOffReason = response?.cutOffReason ?? (isIncomplete ? "incomplete" : nil)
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
                                    ?? OpenResponsesLanguageModelError.streamFailed(
                                        code: response?.error?.code,
                                        message: response?.error?.message
                                    )
                            case .ignored:
                                break
                            }
                        }
                        if let refusalMessage = refusal.message {
                            throw providerRefusalError(provider: "Open Responses", message: refusalMessage)
                        }
                        try requireUsableReply(
                            generating: type,
                            provider: "Open Responses",
                            cutOffReason: cutOffReason,
                            text: state.answer ?? state.text,
                            hasToolCalls: !toolCalls.isEmpty
                        )
                        guard !toolCalls.isEmpty else {
                            try state.requireContent()
                            break
                        }
                        try Task.checkCancellation()
                        try session.recordToolRound(toolRounds, completed: state.entries)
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
                                    provider: "Open Responses",
                                    providerMetadata: responseContentMetadata(state.responseText, roundText: "")
                                )
                            )
                            continuation.finish()
                            return
                        case .invocations(let invocations):
                            state.entries.append(.toolCalls(callsEntry))
                            for invocation in invocations {
                                state.entries.append(.toolOutput(invocation.output))
                                inFlightMessages.append(
                                    .init(
                                        role: .tool(id: invocation.call.id),
                                        content: .text(
                                            openResponsesConvertSegmentsToToolContentString(invocation.output.segments)
                                        )
                                    )
                                )
                            }
                            for prompt in try await pendingPrompts(in: session) {
                                state.entries.append(.prompt(prompt))
                                inFlightMessages.append(openResponsesUserMessage(prompt))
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

    /// Sends a non-streaming request to the Open Responses API and returns the parsed response.
    private func respondWithOpenResponses<Content>(
        prompt: Prompt,
        generating type: Content.Type,
        schema: GenerationSchema,
        includeSchemaInPrompt: Bool,
        options: GenerationOptions,
        session: LanguageModelSession
    ) async throws -> LanguageModelSession.Response<Content> where Content: Generable {
        // Open Responses follows OpenAI's structured outputs, which need an object root.
        let responseSchema = ProviderResponseSchema(schema, generating: type, wrapping: .nonObjectRoots)
        var entries: [Transcript.Entry] = []
        var usage = RequestsUsage()
        var text = ""
        // The text of earlier tool rounds, which string responses include.
        var earlierText = ""
        // The text of the final round, which replay sends as the response.
        var roundText = ""
        var structuredText: String?
        var inFlightMessages: [OpenResponsesMessage] = []
        let url = baseURL.appendingPathComponent("responses")

        let toolRounds = session.toolRoundLimit(for: "Open Responses", options: options)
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
            let tools: [OpenResponsesTool]? =
                requestContext.tools.isEmpty
                ? nil : requestContext.tools.map(convertToolToOpenResponsesFormat)
            let messages = openResponsesMessages(
                from: requestContext.transcript.saying(schemaInstructions),
                replacing: entries,
                with: inFlightMessages,
                hasDynamicProfile: requestContext.hasDynamicProfile
            )
            let params = try OpenResponsesAPI.createRequestBody(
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
            let resp: OpenResponsesAPI.Response = try await transport.fetch(
                HTTPRequest(method: .post, url: url, headerFields: buildHeaders()),
                body: body
            )

            usage.add(resp.usage?.reportedUsage)

            if let refusalMessage = extractRefusalFromOutput(resp.output) {
                throw providerRefusalError(provider: "Open Responses", message: refusalMessage)
            }

            let toolCalls = extractToolCallsFromOutput(resp.output)
            roundText = extractResponseText(outputText: resp.outputText, output: resp.output) ?? ""
            if resp.status == "failed" {
                throw resp.error?.asContextSizeError(errorType: resp.errorType?.stringValue)
                    ?? OpenResponsesLanguageModelError.streamFailed(
                        code: resp.error?.code,
                        message: resp.error?.message
                    )
            }
            if type != String.self {
                structuredText = structuredResponseText(outputText: resp.outputText, output: resp.output)
            }
            try requireUsableReply(
                generating: type,
                provider: "Open Responses",
                cutOffReason: resp.cutOffReason,
                text: type == String.self ? roundText : structuredText ?? "",
                hasToolCalls: !toolCalls.isEmpty
            )
            if !toolCalls.isEmpty {
                if let output = resp.output {
                    for item in output {
                        inFlightMessages.append(
                            OpenResponsesMessage(role: .raw(rawContent: item), content: .text(""))
                        )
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
                        provider: "Open Responses",
                        transcriptEntries: entries,
                        requests: usage,
                        providerMetadata: stoppedResponseContentMetadata
                    )
                case .invocations(let invocations):
                    if !invocations.isEmpty {
                        entries.append(.toolCalls(callsEntry))
                        for inv in invocations {
                            entries.append(.toolOutput(inv.output))
                            inFlightMessages.append(
                                OpenResponsesMessage(
                                    role: .tool(id: inv.call.id),
                                    content: .text(openResponsesConvertSegmentsToToolContentString(inv.output.segments))
                                )
                            )
                        }
                        for prompt in try await pendingPrompts(in: session) {
                            entries.append(.prompt(prompt))
                            inFlightMessages.append(openResponsesUserMessage(prompt))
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
        throw OpenResponsesLanguageModelError.noResponseGenerated
    }

}

// MARK: - API Request / Response

private enum OpenResponsesAPI {
    static func createRequestBody<Content: Generable>(
        baseURL: URL,
        model: String,
        messages: [OpenResponsesMessage],
        tools: [OpenResponsesTool]?,
        generating type: Content.Type,
        schema: GenerationSchema,
        options: GenerationOptions,
        stream: Bool
    ) throws -> JSONValue {
        var body: [String: JSONValue] = [
            "model": .string(model),
            "stream": .bool(stream),
        ]
        var input: [JSONValue] = []
        var instructionParts: [String] = []
        for msg in messages {
            switch msg.role {
            case .user:
                let contentBlocks: [JSONValue]
                switch msg.content {
                case .text(let t):
                    contentBlocks = [.object(["type": .string("input_text"), "text": .string(t)])]
                case .blocks(let blocks):
                    contentBlocks = try blocks.map { b in
                        switch b {
                        case .text(let t): return .object(["type": .string("input_text"), "text": .string(t)])
                        case .imageURL(let url):
                            let url = try LocalImageFile.sendableURL(
                                for: url,
                                provider: "Open Responses",
                                baseURL: baseURL
                            )
                            return .object(["type": .string("input_image"), "image_url": .string(url)])
                        }
                    }
                }
                input.append(
                    .object([
                        "type": .string("message"),
                        "role": .string("user"),
                        "content": .array(contentBlocks),
                    ])
                )
            case .tool(let id):
                input.append(
                    .object([
                        "type": .string("function_call_output"),
                        "call_id": .string(id),
                        "output": .string(msg.text),
                    ])
                )
            case .raw(rawContent: let raw):
                input.append(raw)
            case .system:
                switch msg.content {
                case .text(let t):
                    if !t.isEmpty { instructionParts.append(t) }
                case .blocks(let blocks):
                    let t = blocks.compactMap { if case .text(let s) = $0 { return s } else { return nil } }.joined(
                        separator: "\n"
                    )
                    if !t.isEmpty { instructionParts.append(t) }
                }
            case .assistant(let id):
                let text = msg.text
                if !text.isEmpty {
                    // `AssistantMessageItemParam` also takes string content without `id` and `status`,
                    // but OpenRouter requires both on assistant messages and shows `output_text` parts.
                    input.append(
                        .object([
                            "type": .string("message"),
                            "role": .string("assistant"),
                            "id": .string(id),
                            "status": .string("completed"),
                            "content": .array([
                                .object([
                                    "type": .string("output_text"),
                                    "text": .string(text),
                                    "annotations": .array([]),
                                ])
                            ]),
                        ])
                    )
                }
            }
        }
        if !instructionParts.isEmpty {
            body["instructions"] = .string(instructionParts.joined(separator: "\n"))
        }
        body["input"] = .array(input)

        if let tools {
            body["tools"] = .array(tools.map { $0.jsonValue })
            // Sent only with tools. A custom `toolChoice` or `extraBody` overrides it below.
            if let toolCallingMode = options.toolCallingMode {
                body["tool_choice"] = .string(toolCallingMode.kind.openAIToolChoice)
            }
        }

        if type != String.self {
            let schemaValue = try schema.strictModeJSONValue()
            body["text"] = .object([
                "format": .object([
                    "type": .string("json_schema"),
                    "name": .string("response_schema"),
                    "strict": .bool(true),
                    "schema": schemaValue,
                ])
            ])
        }

        if let temp = options.temperature { body["temperature"] = .double(temp) }
        if let max = options.maximumResponseTokens { body["max_output_tokens"] = .int(max) }

        if let custom = options[custom: OpenResponsesLanguageModel.self] {
            if let v = custom.toolChoice {
                body["tool_choice"] = openResponsesToolChoiceJSON(v)
            }
            if let v = custom.allowedTools { body["allowed_tools"] = .array(v.map { .string($0) }) }
            if let v = custom.topP { body["top_p"] = .double(v) }
            if let v = custom.presencePenalty { body["presence_penalty"] = .double(v) }
            if let v = custom.frequencyPenalty { body["frequency_penalty"] = .double(v) }
            if let v = custom.parallelToolCalls { body["parallel_tool_calls"] = .bool(v) }
            if let v = custom.maxToolCalls { body["max_tool_calls"] = .int(v) }
            do {
                let effort = custom.reasoning?.effort ?? custom.reasoningEffort
                let summary = custom.reasoning?.summary
                var obj: [String: JSONValue] = [:]
                if let e = effort { obj["effort"] = .string(e.rawValue) }
                if let s = summary { obj["summary"] = .string(s) }
                if !obj.isEmpty { body["reasoning"] = .object(obj) }
            }
            if let v = custom.verbosity { body["verbosity"] = .string(v.rawValue) }
            if let v = custom.maxOutputTokens { body["max_output_tokens"] = .int(v) }
            if let v = custom.store { body["store"] = .bool(v) }
            if let m = custom.metadata, !m.isEmpty {
                body["metadata"] = .object(
                    Dictionary(uniqueKeysWithValues: m.map { ($0.key, JSONValue.string($0.value)) })
                )
            }
            if let v = custom.safetyIdentifier { body["safety_identifier"] = .string(v) }
            if let v = custom.truncation { body["truncation"] = .string(v.rawValue) }
            if let extra = custom.extraBody {
                for (k, v) in extra { body[k] = v }
            }
        }
        return .object(body)
    }

    struct Response: Decodable, Sendable {
        let id: String
        let output: [JSONValue]?
        let usage: ResponsesUsage?
        let outputText: String?
        let error: ResponseStreamFailure?
        /// OpenRouter's own code for the error.
        let errorType: JSONValue?
        let status: String?
        let incompleteDetails: ResponsesIncompleteDetails?

        var cutOffReason: String? { responsesCutOffReason(status: status, details: incompleteDetails) }

        private enum CodingKeys: String, CodingKey {
            case id
            case output
            case usage
            case outputText = "output_text"
            case error
            case errorType = "error_type"
            case status
            case incompleteDetails = "incomplete_details"
        }
    }
}

// MARK: - Deprecated Tool Choices

/// Creates the deprecated cases of the Open Responses tool choice for its decoder.
///
/// Swift warns wherever code creates a deprecated enum case,
/// except in a deprecated declaration.
/// The decoder must still create these cases,
/// so it calls a deprecated witness through this protocol's requirement,
/// which Swift doesn't report.
private protocol OpenResponsesDeprecatedToolChoices {
    /// Returns the deprecated case for a string value, if there is one.
    static func deprecatedCase(_ value: String) -> Self?
}

extension OpenResponsesDeprecatedToolChoices {
    /// Returns the deprecated case for a string value, if there is one,
    /// without a deprecation warning.
    static func decodedDeprecatedCase(_ value: String) -> Self? {
        deprecatedCase(value)
    }
}

extension OpenResponsesLanguageModel.CustomGenerationOptions.ToolChoice: OpenResponsesDeprecatedToolChoices {
    @available(*, deprecated)
    fileprivate static func deprecatedCase(_ value: String) -> Self? {
        switch value {
        // `Self.none`, because `.none` here would mean `Optional.none`.
        case "none": Self.none
        case "auto": .auto
        case "required": .required
        default: nil
        }
    }
}

private func openResponsesToolChoiceJSON(_ choice: OpenResponsesLanguageModel.CustomGenerationOptions.ToolChoice)
    -> JSONValue
{
    switch choice {
    case .none: return .string("none")
    case .auto: return .string("auto")
    case .required: return .string("required")
    case .function(name: let name):
        return .object(["type": .string("function"), "name": .string(name)])
    case .allowedTools(tools: let tools, mode: let mode):
        return .object([
            "type": .string("allowed_tools"),
            "tools": .array(tools.map { .object(["type": .string("function"), "name": .string($0)]) }),
            "mode": .string(mode.rawValue),
        ])
    }
}

// MARK: - Transcript → Open Responses

private struct OpenResponsesMessage: Sendable {
    enum Role: Sendable {
        case system
        case user
        /// An assistant message, with the item ID to send for it.
        case assistant(id: String)
        case tool(id: String)
        case raw(rawContent: JSONValue)
    }
    enum Content: Sendable {
        case text(String)
        case blocks([OpenResponsesBlock])
    }
    let role: Role
    let content: Content

    /// The message's content as text, with an `<image>` placeholder for each image,
    /// for assistant messages and tool outputs, which take only text.
    var text: String {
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
}

private enum OpenResponsesBlock: Sendable {
    case text(String)
    case imageURL(String)
}

/// A prompt as an Open Responses server is sent it: in a transcript's history, and added to a
/// response in progress (`pendingPrompts`), in the same form.
private func openResponsesUserMessage(_ prompt: Transcript.Prompt) -> OpenResponsesMessage {
    OpenResponsesMessage(role: .user, content: .blocks(openResponsesConvertSegmentsToBlocks(prompt.segments)))
}

extension Transcript {
    fileprivate func toOpenResponsesMessages() -> [OpenResponsesMessage] {
        var list: [OpenResponsesMessage] = []
        for item in replayEntries {
            switch item {
            case .instructions(let inst):
                list.append(
                    OpenResponsesMessage(
                        role: .system,
                        content: .blocks(openResponsesConvertSegmentsToBlocks(inst.segments))
                    )
                )
            case .prompt(let prompt):
                list.append(openResponsesUserMessage(prompt))
            case .reasoning:
                // Keep display history in the transcript without sending unsupported replay state.
                continue
            case .response(let response):
                list.append(
                    OpenResponsesMessage(
                        role: .assistant(id: "msg_\(response.id)"),
                        content: .blocks(openResponsesConvertSegmentsToBlocks(response.segments))
                    )
                )
            case .toolCalls(let toolCalls):
                // The round's text goes before its calls, as a message of its own.
                if let text = toolCalls.providerMetadata?[assistantContentMetadataKey] {
                    list.append(OpenResponsesMessage(role: .assistant(id: "msg_\(toolCalls.id)"), content: .text(text)))
                }
                // Function calls are top-level input items, not assistant message content.
                // The transcript keeps only the call ID, so the optional item ID is omitted.
                for call in toolCalls {
                    list.append(
                        OpenResponsesMessage(
                            role: .raw(
                                rawContent: .object([
                                    "type": .string("function_call"),
                                    "call_id": .string(call.id),
                                    "name": .string(call.toolName),
                                    "arguments": .string(call.arguments.jsonString),
                                ])
                            ),
                            content: .text("")
                        )
                    )
                }
            case .toolOutput(let out):
                list.append(
                    OpenResponsesMessage(
                        role: .tool(id: out.id),
                        content: .text(openResponsesConvertSegmentsToToolContentString(out.segments))
                    )
                )
            }
        }
        return list
    }
}

private func openResponsesConvertSegmentsToBlocks(_ segments: [Transcript.Segment]) -> [OpenResponsesBlock] {
    segments.map { seg in
        switch seg {
        case .text(let t): return .text(t.content)
        case .structure(let s):
            switch s.content.kind {
            case .string(let t): return .text(t)
            default: return .text(s.content.jsonString)
            }
        case .image(let img):
            switch img.attachment.source {
            case .url(let u): return .imageURL(u.absoluteString)
            case .data(let data, let mime):
                return .imageURL("data:\(normalizedImageMIMEType(mime));base64,\(data.base64EncodedString())")
            }
        }
    }
}

/// Tool output content is a string,
/// so an image segment becomes an `<image>` placeholder at its position.
private func openResponsesConvertSegmentsToToolContentString(_ segments: [Transcript.Segment]) -> String {
    segments.map { seg in
        switch seg {
        case .text(let t): return t.content
        case .structure(let s):
            switch s.content.kind {
            case .string(let t): return t
            default: return s.content.jsonString
            }
        case .image: return "<image>"
        }
    }.joined(separator: "\n")
}

// MARK: - Tools

private struct OpenResponsesTool: Sendable {
    let type: String = "function"
    let name: String
    let description: String
    let parameters: JSONValue?

    var jsonValue: JSONValue {
        var obj: [String: JSONValue] = [
            "type": .string(type),
            "name": .string(name),
            "description": .string(description),
        ]
        if let p = parameters { obj["parameters"] = p }
        return .object(obj)
    }
}

private func convertToolToOpenResponsesFormat(_ tool: any Tool) -> OpenResponsesTool {
    let parameters: JSONValue?
    if let resolved = tool.parameters.withResolvedRoot() {
        parameters = try? resolved.jsonValue(constantsAsEnums: true)
    } else {
        parameters = try? tool.parameters.jsonValue(constantsAsEnums: true)
    }
    return OpenResponsesTool(
        name: tool.name,
        description: tool.description,
        parameters: parameters
    )
}

// MARK: - Tool call extraction and resolution

private struct OpenResponsesToolCall: Sendable {
    let id: String
    let name: String
    let arguments: String?
}

private func parseOpenResponsesToolCall(from obj: [String: JSONValue]) -> OpenResponsesToolCall? {
    let idOpt = [obj["call_id"], obj["id"]].compactMap { value -> String? in
        guard case .string(let s)? = value, !s.isEmpty else { return nil }
        return s
    }.first
    let nameOpt = obj["name"].flatMap {
        if case .string(let s) = $0 { return s } else { return nil }
    }
    guard let id = idOpt,
        let name = nameOpt, !name.isEmpty
    else { return nil }
    let payload: JSONValue? =
        if let arguments = obj["arguments"], !arguments.isNull {
            arguments
        } else {
            obj["input"]
        }
    let args: String?
    if let payload {
        switch payload {
        case .string(let s): args = s
        case .object(let o):
            args = (try? encodeRequestBody(JSONValue.object(o))).flatMap {
                String(data: $0, encoding: .utf8)
            }
        default: args = nil
        }
    } else {
        args = nil
    }
    return OpenResponsesToolCall(id: id, name: name, arguments: args)
}

private func isOpenResponsesToolCallType(_ type: String) -> Bool {
    type == "function_call" || type == "tool_call" || type == "tool_use"
}

private func extractToolCallsFromOutput(_ output: [JSONValue]?) -> [OpenResponsesToolCall] {
    guard let output else { return [] }
    var result: [OpenResponsesToolCall] = []
    for item in output {
        guard case .object(let obj) = item,
            case .string(let typeStr)? = obj["type"]
        else { continue }
        if isOpenResponsesToolCallType(typeStr) {
            if let call = parseOpenResponsesToolCall(from: obj) {
                result.append(call)
            }
        } else if typeStr == "message", let content = obj["content"] {
            let blocks: [JSONValue]
            switch content {
            case .array(let array): blocks = array
            case .object: blocks = [content]
            default: continue
            }
            for block in blocks {
                guard case .object(let blockObj) = block,
                    case .string(let blockType)? = blockObj["type"],
                    isOpenResponsesToolCallType(blockType),
                    let call = parseOpenResponsesToolCall(from: blockObj)
                else { continue }
                result.append(call)
            }
        }
    }
    return result
}

private func extractTextFromOutput(_ output: [JSONValue]?) -> String? {
    guard let output else { return nil }
    var parts: [String] = []
    for item in output {
        guard case .object(let obj) = item,
            obj["type"].flatMap({ if case .string(let t) = $0 { return t } else { return nil } }) == "message",
            case .array(let content)? = obj["content"]
        else { continue }
        for block in content {
            guard case .object(let b) = block,
                b["type"].flatMap({ if case .string(let t) = $0 { return t } else { return nil } }) == "output_text",
                case .string(let text)? = b["text"]
            else { continue }
            parts.append(text)
        }
    }
    return parts.isEmpty ? nil : parts.joined()
}

private func extractResponseText(outputText: String?, output: [JSONValue]?) -> String? {
    if let outputText, !outputText.isEmpty { return outputText }
    return extractTextFromOutput(output)
}

private struct OpenResponsesToolInvocationResult: Sendable {
    let call: Transcript.ToolCall
    let output: Transcript.ToolOutput
}

private func openResponsesMessages(
    from transcript: Transcript,
    replacing currentRoundEntries: [Transcript.Entry],
    with continuation: [OpenResponsesMessage],
    hasDynamicProfile: Bool
) -> [OpenResponsesMessage] {
    toolContinuationMessages(
        from: transcript,
        replacing: currentRoundEntries,
        with: continuation,
        hasDynamicProfile: hasDynamicProfile,
        convert: { $0.toOpenResponsesMessages() }
    )
}

private enum OpenResponsesToolResolutionOutcome: Sendable {
    case stop(calls: [Transcript.ToolCall])
    case invocations([OpenResponsesToolInvocationResult])
}

private func resolveToolCalls(
    _ toolCalls: [OpenResponsesToolCall],
    requestContext: LanguageModelSession.RequestContext,
    currentRoundEntries: [Transcript.Entry],
    providerMetadata: [String: String]? = nil,
    session: LanguageModelSession
) async throws -> (calls: Transcript.ToolCalls, outcome: OpenResponsesToolResolutionOutcome) {
    var transcriptCalls: [Transcript.ToolCall] = []
    for c in toolCalls {
        let args = try toolArguments(json: c.arguments, tool: c.name, provider: "Open Responses")
        transcriptCalls.append(Transcript.ToolCall(id: c.id, toolName: c.name, arguments: args))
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

// MARK: - Streaming events

private enum OpenResponsesStreamEvent: Decodable, Sendable {
    case outputTextDelta(ResponsesTextDelta)
    case refusalDelta(String)
    case refusalDone(String)
    case completed(OpenResponsesAPI.Response?, isIncomplete: Bool)
    case failed(FailedResponse?)
    case ignored

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let type = try c.decodeIfPresent(String.self, forKey: .type)
        switch type {
        case "response.output_text.delta":
            self = .outputTextDelta(try ResponsesTextDelta(from: decoder))
        case "response.refusal.delta":
            if let delta = try c.decodeIfPresent(String.self, forKey: .delta) {
                self = .refusalDelta(delta)
            } else {
                self = .ignored
            }
        case "response.refusal.done":
            self = .refusalDone(try c.decodeIfPresent(String.self, forKey: .refusal) ?? "")
        case "response.completed", "response.incomplete":
            self = .completed(
                try c.decodeIfPresent(OpenResponsesAPI.Response.self, forKey: .response),
                isIncomplete: type == "response.incomplete"
            )
        case "response.failed":
            self = .failed(try c.decodeIfPresent(FailedResponse.self, forKey: .response))
        default:
            self = .ignored
        }
    }
    private enum CodingKeys: String, CodingKey { case type, delta, refusal, response, usage }
}

// MARK: - Errors

/// Errors that can occur when using ``OpenResponsesLanguageModel``.
///
/// - Note: This API is exclusive to AnyLanguageModel
///   and using it means your code is no longer drop-in compatible
///   with the Foundation Models framework.
public enum OpenResponsesLanguageModelError: LocalizedError, Sendable {
    /// The response contained no output to use.
    ///
    /// The API returned no JSON for structured output.
    case noResponseGenerated

    /// The server sent a `response.failed` event while streaming,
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
        case .noResponseGenerated: return "No response was generated by the model"
        case .streamFailed(let code, let message): return streamFailureDescription(code: code, message: message)
        }
    }
}
