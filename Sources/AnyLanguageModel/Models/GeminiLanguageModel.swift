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

public struct GeminiLanguageModel: LanguageModel, ProfileRequestIdentifiedLanguageModel {
    public typealias UnavailableReason = Never

    public static let defaultBaseURL = URL(string: "https://generativelanguage.googleapis.com")!

    public static let defaultAPIVersion = "v1beta"

    /// Custom generation options specific to Gemini models.
    ///
    /// Reached through `GenerationOptions[custom: GeminiLanguageModel.self]`,
    /// an AnyLanguageModel extension.
    ///
    /// Use this type to configure Gemini-specific features like thinking mode
    /// and server-side tools through ``GenerationOptions``.
    ///
    /// ```swift
    /// var options = GenerationOptions(temperature: 0.7)
    /// options[custom: GeminiLanguageModel.self] = .init(
    ///     thinking: .dynamic,
    ///     serverTools: [.googleSearch]
    /// )
    /// ```
    public struct CustomGenerationOptions: AnyLanguageModel.CustomGenerationOptions {
        /// Configures thinking (extended reasoning) behavior for Gemini models.
        ///
        /// Use this type to enable or configure thinking mode, which allows the model
        /// to perform extended reasoning before generating a response.
        public enum Thinking: Sendable, Hashable, ExpressibleByBooleanLiteral, ExpressibleByIntegerLiteral {
            /// Thinking is disabled.
            case disabled
            /// Thinking is enabled with dynamic budget allocation.
            case dynamic
            /// Thinking is enabled with a specific token budget.
            case budget(Int)

            var budgetValue: Int? {
                switch self {
                case .disabled: return 0
                case .dynamic: return -1
                case .budget(let value): return value
                }
            }

            public init(booleanLiteral value: Bool) {
                self = value ? .dynamic : .disabled
            }

            public init(integerLiteral value: Int) {
                self = .budget(value)
            }
        }

        /// Server-side tools available for Gemini models.
        ///
        /// These tools are executed by Google's servers and provide access to
        /// external services like search, code execution, and maps.
        public enum ServerTool: Sendable, Hashable {
            /// Google Search for real-time information retrieval.
            case googleSearch
            /// URL context for fetching and analyzing web page content.
            case urlContext
            /// Code execution sandbox for running code snippets.
            case codeExecution
            /// Google Maps for location-based queries.
            /// - Parameters:
            ///   - latitude: Optional latitude for location context.
            ///   - longitude: Optional longitude for location context.
            case googleMaps(latitude: Double?, longitude: Double?)
        }

        /// The thinking mode configuration.
        ///
        /// When set, this enables extended reasoning before the model generates
        /// its response. Use `.dynamic` for automatic budget allocation, or
        /// `.budget(_:)` for a specific token budget.
        public var thinking: Thinking?

        /// Server-side tools to enable for this request.
        ///
        /// These tools are executed by Google's servers and can provide
        /// access to real-time information (Google Search), web content
        /// (URL context), code execution, and location services (Google Maps).
        public var serverTools: [ServerTool]?

        /// Configures JSON mode for structured output.
        ///
        /// Use this type to enable JSON mode,
        /// which constrains the model to output a valid JSON.
        /// Optionally provide a schema for typed JSON output.
        public enum JSONMode: Sendable, Hashable, ExpressibleByBooleanLiteral {
            /// JSON mode is disabled (default text output).
            case disabled

            /// JSON mode is enabled without a schema constraint.
            case enabled

            /// JSON mode is enabled with a schema constraint for typed output.
            case schema(JSONSchema)

            public init(booleanLiteral value: Bool) {
                self = value ? .enabled : .disabled
            }
        }

        /// The JSON mode configuration for structured output.
        ///
        /// When set to `.enabled`, the model will output valid JSON.
        /// When set to `.schema(_:)`, the model will output JSON
        /// conforming to the provided schema.
        ///
        /// - Note: When generating a non-`String` ``Generable`` type, the model
        ///   always uses the generated schema for structured output and ignores
        ///   this setting.
        public var jsonMode: JSONMode?

        /// Creates custom generation options for Gemini models.
        ///
        /// - Parameters:
        ///   - thinking: The thinking mode configuration. When `nil`, uses the model's default.
        ///   - serverTools: Server-side tools to enable. When `nil`, uses the model's default.
        ///   - jsonMode: The JSON mode configuration. When `nil`, uses the model's default.
        public init(
            thinking: Thinking? = nil,
            serverTools: [ServerTool]? = nil,
            jsonMode: JSONMode? = nil
        ) {
            self.thinking = thinking
            self.serverTools = serverTools
            self.jsonMode = jsonMode
        }
    }

    public let baseURL: URL

    private let tokenProvider: @Sendable () -> String

    public let apiVersion: String

    public let model: String

    /// How long to wait for a streamed response to start. With URLSession, it's how long to
    /// wait for each part of the response, so it applies while the response streams too.
    public let responseStartTimeout: Duration?

    private let transport: any HTTPTransport
    let profileRequestIdentity = UUID()

    /// Creates a new Gemini language model.
    ///
    /// - Parameters:
    ///   - baseURL: The base URL for the Gemini API.
    ///   - tokenProvider: A closure that provides the API key.
    ///   - apiVersion: The API version to use.
    ///   - model: The model identifier.
    ///   - responseStartTimeout: How long to wait for a streamed response to start, or `nil`, the
    ///     default, for the transport to decide: a URL session waits as its configuration says, and
    ///     AsyncHTTPClient up to 180 seconds. On Linux, a URL session waits whole seconds, so it
    ///     rounds up to the next one.
    ///   - transport: How it sends its requests: by default ``makeDefaultTransport()``.
    public init(
        baseURL: URL = defaultBaseURL,
        apiKey tokenProvider: @escaping @autoclosure @Sendable () -> String,
        apiVersion: String = defaultAPIVersion,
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
        self.model = model
        self.responseStartTimeout = responseStartTimeout
        self.transport = transport
    }

    /// Creates a model that sends its requests with `session`.
    @available(*, deprecated, renamed: "init(baseURL:apiKey:apiVersion:model:transport:)")
    public init(
        baseURL: URL = defaultBaseURL,
        apiKey tokenProvider: @escaping @autoclosure @Sendable () -> String,
        apiVersion: String = defaultAPIVersion,
        model: String,
        session: HTTPSession
    ) {
        self.init(baseURL: baseURL, apiKey: tokenProvider(), apiVersion: apiVersion, model: model, transport: session)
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
        // Gemini's response schemas can be objects, primitives, or arrays, but not unions.
        let responseSchema = ProviderResponseSchema(schema, generating: type, wrapping: .unionRoots)

        let url =
            baseURL
            .appendingPathComponent(apiVersion)
            .appendingPathComponent("models/\(model):generateContent")
        let headers = buildHeaders()

        // The entries this call adds, which is what the response reports.
        // They preserve tool rounds while each iteration rebuilds the request from a fresh context.
        var entries: [Transcript.Entry] = []
        var usage = RequestsUsage()
        // The text of earlier tool rounds, which string responses include.
        var earlierText = ""

        let toolRounds = session.toolRoundLimit(for: "Gemini", options: options)
        // Multi-turn conversation loop for tool calling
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
            let customOptions = requestContext.options[custom: GeminiLanguageModel.self]
            let effectiveThinking = customOptions?.thinking ?? .disabled
            let effectiveServerTools = customOptions?.serverTools ?? []
            let effectiveJsonMode = customOptions?.jsonMode
            let geminiTools = try buildTools(
                from: requestContext.tools,
                serverTools: effectiveServerTools
            )
            let params = try createGenerateContentParams(
                systemInstruction: requestContext.transcript.geminiSystemInstruction,
                contents: try geminiContents(
                    from: requestContext,
                    saying: schemaInstructions,
                    continuing: entries
                ),
                tools: geminiTools,
                generating: type,
                schema: responseSchema.schema,
                options: requestContext.options,
                thinking: effectiveThinking,
                jsonMode: effectiveJsonMode
            )

            let body = try encodeRequestBody(params)

            let response: GeminiGenerateContentResponse = try await transport.fetch(
                HTTPRequest(method: .post, url: url, headerFields: headers),
                body: body
            )

            usage.add(response.usageMetadata?.reportedUsage)

            guard response.blockReason == nil, let firstCandidate = response.candidates.first else {
                throw noCandidateError(
                    blockReason: response.blockReason,
                    partialText: earlierText,
                    completed: entries
                )
            }

            let parts = partsWithoutThoughts(firstCandidate.content?.parts)
            let functionCalls: [GeminiFunctionCall] = parts.compactMap { part in
                if case .functionCall(let call) = part { return call }
                return nil
            }
            let providerMetadata = try textPartMetadata(
                parts,
                includeUnsignedText: !functionCalls.isEmpty
            )

            if let error = incompleteResponse(
                generating: type,
                provider: "Gemini",
                reason: cutOffReason(
                    firstCandidate.finishReason,
                    parts: parts,
                    hasFunctionCalls: !functionCalls.isEmpty
                ),
                roundText: textPartsText(parts),
                earlierText: earlierText,
                completed: entries
            ) {
                throw error
            }
            if !functionCalls.isEmpty {
                // Resolve function calls
                try session.recordToolRound(toolRounds, completed: entries)
                let (callsEntry, resolution) = try await resolveFunctionCalls(
                    functionCalls,
                    requestContext: requestContext,
                    currentRoundEntries: entries,
                    providerMetadata: providerMetadata,
                    session: session
                )
                switch resolution {
                case .stop:
                    entries.append(.toolCalls(callsEntry))
                    return try stoppedResponse(
                        generating: type,
                        provider: "Gemini",
                        transcriptEntries: entries,
                        requests: usage,
                        providerMetadata: stoppedResponseContentMetadata
                    )
                case .invocations(let invocations):
                    entries.append(.toolCalls(callsEntry))
                    for invocation in invocations {
                        entries.append(.toolOutput(invocation.output))
                    }
                    // `entries` go through the same conversion as history.
                    for prompt in try await pendingPrompts(in: session) {
                        entries.append(.prompt(prompt))
                    }

                    if type == String.self { earlierText += textPartsText(parts) }

                    // Continue the loop to send the next request with tool results
                    continue
                }
            } else {
                // No function calls, extract final text and return
                try requireAnswer(in: parts, finishReason: firstCandidate.finishReason)
                let text = earlierText + textPartsText(parts)

                if type == String.self {
                    return LanguageModelSession.Response(
                        content: text as! Content,
                        rawContent: GeneratedContent(text),
                        transcriptEntries: ArraySlice(entries),
                        requests: usage,
                        providerMetadata: providerMetadata
                    )
                }

                let generatedContent = try responseSchema.content(json: text)
                let content = try type.init(generatedContent)
                return LanguageModelSession.Response(
                    content: content,
                    rawContent: generatedContent,
                    transcriptEntries: ArraySlice(entries),
                    requests: usage,
                    providerMetadata: providerMetadata
                )
            }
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
        // Gemini's response schemas can be objects, primitives, or arrays, but not unions.
        let responseSchema = ProviderResponseSchema(schema, generating: type, wrapping: .unionRoots)

        var streamURL =
            baseURL
            .appendingPathComponent(apiVersion)
            .appendingPathComponent("models/\(model):streamGenerateContent")
        streamURL.append(queryItems: [URLQueryItem(name: "alt", value: "sse")])
        let url = streamURL

        let stream: AsyncThrowingStream<LanguageModelSession.ResponseStream<Content>.Snapshot, any Error> = .init {
            continuation in
            let task = Task { @Sendable in
                do {
                    let headers = buildHeaders()
                    var state = StreamingResponseState<Content>(wrapperProperty: responseSchema.wrapperProperty)
                    let toolRounds = session.toolRoundLimit(for: "Gemini", options: options)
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
                        let customOptions = requestContext.options[custom: GeminiLanguageModel.self]
                        let effectiveThinking = customOptions?.thinking ?? .disabled
                        let effectiveServerTools = customOptions?.serverTools ?? []
                        let effectiveJsonMode = customOptions?.jsonMode
                        let geminiTools = try buildTools(
                            from: requestContext.tools,
                            serverTools: effectiveServerTools
                        )
                        let params = try createGenerateContentParams(
                            systemInstruction: requestContext.transcript.geminiSystemInstruction,
                            contents: try geminiContents(
                                from: requestContext,
                                saying: schemaInstructions,
                                continuing: state.entries
                            ),
                            tools: geminiTools,
                            generating: type,
                            schema: responseSchema.schema,
                            options: requestContext.options,
                            thinking: effectiveThinking,
                            jsonMode: effectiveJsonMode
                        )
                        let body = try encodeRequestBody(params)
                        let stream: AsyncThrowingStream<GeminiGenerateContentResponse, any Error> =
                            transport.fetchEventStream(
                                HTTPRequest(method: .post, url: url, headerFields: headers),
                                body: body,
                                timeout: responseStartTimeout
                            )
                        var parts: [GeminiPart] = []
                        var functionCalls: [GeminiFunctionCall] = []
                        var finishReason: String?
                        var hasCandidate = false
                        for try await chunk in stream {
                            hasCandidate = hasCandidate || !chunk.candidates.isEmpty
                            finishReason = chunk.candidates.first?.finishReason ?? finishReason
                            state.usage.merge(chunk.usageMetadata?.reportedUsage)
                            if let blockReason = chunk.blockReason {
                                RequestUsageChannel.countBeforeThrowing(state.requests)
                                throw noCandidateError(
                                    blockReason: blockReason,
                                    partialText: state.responseText,
                                    completed: state.entries
                                )
                            }
                            var yieldedText = false
                            for part in partsWithoutThoughts(chunk.candidates.first?.content?.parts) {
                                parts.append(part)
                                switch part {
                                case .text(let textPart):
                                    state.text += textPart.text
                                    if let snapshot = state.snapshot(providerMetadata: try textPartMetadata(parts)) {
                                        continuation.yield(snapshot)
                                        yieldedText = true
                                    }
                                case .functionCall(let call):
                                    functionCalls.append(call)
                                default:
                                    break
                                }
                            }
                            if chunk.usageMetadata?.reportedUsage != nil, !yieldedText,
                                let snapshot = state.snapshot(providerMetadata: try textPartMetadata(parts))
                            {
                                continuation.yield(snapshot)
                            }
                        }
                        guard hasCandidate else {
                            RequestUsageChannel.countBeforeThrowing(state.requests)
                            throw noCandidateError(
                                blockReason: nil,
                                partialText: state.responseText,
                                completed: state.entries
                            )
                        }
                        if let error = incompleteResponse(
                            generating: type,
                            provider: "Gemini",
                            reason: cutOffReason(finishReason, parts: parts, hasFunctionCalls: !functionCalls.isEmpty),
                            roundText: state.text,
                            earlierText: state.earlierText,
                            completed: state.entries
                        ) {
                            RequestUsageChannel.countBeforeThrowing(state.requests)
                            throw error
                        }
                        guard !functionCalls.isEmpty else {
                            try requireAnswer(in: parts, finishReason: finishReason)
                            break
                        }
                        try Task.checkCancellation()
                        let metadata = try textPartMetadata(parts, includeUnsignedText: true)
                        try session.recordToolRound(toolRounds, completed: state.entries)
                        let (callsEntry, resolution) = try await resolveFunctionCalls(
                            functionCalls,
                            requestContext: requestContext,
                            currentRoundEntries: state.entries,
                            providerMetadata: metadata,
                            session: session
                        )
                        switch resolution {
                        case .stop:
                            state.entries.append(.toolCalls(callsEntry))
                            continuation.yield(
                                try state.stoppedSnapshot(
                                    provider: "Gemini",
                                    providerMetadata: state.responseText.isEmpty
                                        ? stoppedResponseContentMetadata
                                        : nil
                                )
                            )
                            continuation.finish()
                            return
                        case .invocations(let invocations):
                            state.entries.append(.toolCalls(callsEntry))
                            for invocation in invocations {
                                state.entries.append(.toolOutput(invocation.output))
                            }
                            for prompt in try await pendingPrompts(in: session) {
                                state.entries.append(.prompt(prompt))
                            }
                        }
                        if let snapshot = state.snapshot() { continuation.yield(snapshot) }
                        state.beginNextRound()
                    }

                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }

        return LanguageModelSession.ResponseStream(stream: stream)
    }

    private func buildHeaders() -> HTTPFields {
        [.googleAPIKey: tokenProvider()]
    }

    private func buildTools(from tools: [any Tool], serverTools: [CustomGenerationOptions.ServerTool]) throws
        -> [GeminiTool]?
    {
        var geminiTools: [GeminiTool] = []

        if !tools.isEmpty {
            let functionDeclarations: [GeminiFunctionDeclaration] = try tools.map { tool in
                let schema = try convertSchemaToGeminiFormat(tool.parameters)
                return GeminiFunctionDeclaration(
                    name: tool.name,
                    description: tool.description,
                    parameters: schema
                )
            }
            geminiTools.append(.functionDeclarations(functionDeclarations))
        }

        for serverTool in serverTools {
            switch serverTool {
            case .googleSearch:
                geminiTools.append(.googleSearch)
            case .urlContext:
                geminiTools.append(.urlContext)
            case .codeExecution:
                geminiTools.append(.codeExecution)
            case .googleMaps(let latitude, let longitude):
                geminiTools.append(.googleMaps(latitude: latitude, longitude: longitude))
            }
        }

        return geminiTools.isEmpty ? nil : geminiTools
    }
}

private func convertSchemaToGeminiFormat(_ schema: GenerationSchema) throws -> JSONSchema {
    // Gemini's schemas have no `const`.
    try schema.inlinedJSONSchema(omitAdditionalProperties: true, constantsAsEnums: true)
}

private func createGenerateContentParams<Content: Generable>(
    systemInstruction: String?,
    contents: [GeminiContent],
    tools: [GeminiTool]?,
    generating type: Content.Type,
    schema: GenerationSchema,
    options: GenerationOptions,
    thinking: GeminiLanguageModel.CustomGenerationOptions.Thinking,
    jsonMode: GeminiLanguageModel.CustomGenerationOptions.JSONMode?
) throws -> [String: JSONValue] {
    var params: [String: JSONValue] = [
        "contents": try JSONValue(contents)
    ]

    if let systemInstruction {
        params["systemInstruction"] = .object([
            "parts": .array([.object(["text": .string(systemInstruction)])])
        ])
    }

    if let tools, !tools.isEmpty {
        params["tools"] = try .array(tools.map { try $0.jsonValue })

        // Add toolConfig if any tool provides one
        for tool in tools {
            if let toolConfig = tool.toolConfigValue {
                params["toolConfig"] = toolConfig
                break
            }
        }

        // The function-calling mode applies to function declarations, not to server tools,
        // so it's sent only with the session's tools.
        if let toolCallingMode = options.toolCallingMode, tools.contains(where: \.isFunctionDeclarations) {
            let mode =
                switch toolCallingMode.kind {
                case .allowed: "AUTO"
                case .required: "ANY"
                case .disallowed: "NONE"
                }
            var toolConfig = params["toolConfig"]?.objectValue ?? [:]
            toolConfig["functionCallingConfig"] = .object(["mode": .string(mode)])
            params["toolConfig"] = .object(toolConfig)
        }
    }

    var generationConfig: [String: JSONValue] = [:]

    if let maxTokens = options.maximumResponseTokens {
        generationConfig["maxOutputTokens"] = .int(maxTokens)
    }

    if let temperature = options.temperature {
        generationConfig["temperature"] = .double(temperature)
    }

    var thinkingConfig: [String: JSONValue] = [:]
    if case .disabled = thinking {
        thinkingConfig["includeThoughts"] = .bool(false)
    } else {
        thinkingConfig["includeThoughts"] = .bool(true)

        if let budget = thinking.budgetValue {
            thinkingConfig["thinkingBudget"] = .int(budget)
        }
    }
    generationConfig["thinkingConfig"] = .object(thinkingConfig)

    if type != String.self {
        let schema = try convertSchemaToGeminiFormat(schema)
        generationConfig["responseMimeType"] = .string("application/json")
        generationConfig["responseSchema"] = try JSONValue(schema)
    } else if let jsonMode {
        switch jsonMode {
        case .disabled:
            break
        case .enabled:
            generationConfig["responseMimeType"] = .string("application/json")
        case .schema(let schema):
            generationConfig["responseMimeType"] = .string("application/json")
            generationConfig["responseSchema"] = try JSONValue(schema)
        }
    }

    if !generationConfig.isEmpty {
        params["generationConfig"] = .object(generationConfig)
    }

    return params
}

/// The contents of one request: the context's transcript with the schema text after its prompt,
/// followed by the response's earlier tool rounds.
///
/// A profile's context already has those rounds, and its projection is authoritative:
/// the profile may have removed or reordered them.
private func geminiContents(
    from requestContext: LanguageModelSession.RequestContext,
    saying schemaInstructions: String?,
    continuing entries: [Transcript.Entry]
) throws -> [GeminiContent] {
    var transcript = requestContext.transcript.saying(schemaInstructions)
    if !requestContext.hasDynamicProfile {
        for entry in entries {
            transcript.append(entry)
        }
    }
    return try transcript.toGeminiContent()
}

private struct ToolInvocationResult {
    let call: Transcript.ToolCall
    let output: Transcript.ToolOutput
}

private enum ToolResolutionOutcome {
    case stop(calls: [Transcript.ToolCall])
    case invocations([ToolInvocationResult])
}

private func resolveFunctionCalls(
    _ functionCalls: [GeminiFunctionCall],
    requestContext: LanguageModelSession.RequestContext,
    currentRoundEntries: [Transcript.Entry],
    providerMetadata: [String: String]? = nil,
    session: LanguageModelSession
) async throws -> (calls: Transcript.ToolCalls, outcome: ToolResolutionOutcome) {
    var transcriptCalls: [Transcript.ToolCall] = []
    transcriptCalls.reserveCapacity(functionCalls.count)
    for call in functionCalls {
        let args = GeneratedContent(.object(call.args ?? [:]))
        let callID = UUID().uuidString
        transcriptCalls.append(
            Transcript.ToolCall(
                id: callID,
                toolName: call.name,
                arguments: args,
                providerMetadata: call.thoughtSignature.map { [thoughtSignatureMetadataKey: $0] }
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

/// Joins the text parts of a Gemini response.
private func textPartsText(_ parts: [GeminiPart]) -> String {
    parts.compactMap { part -> String? in
        switch part {
        case .text(let t): return t.text
        default: return nil
        }
    }.joined()
}

/// The parts of a Gemini response without the model's thoughts.
///
/// With thinking on, Gemini sends thought summaries as text parts marked `thought`.
/// They aren't part of the answer, so they stay out of the response text
/// and don't go back as model text.
/// A thought part's signature stays, on a part without text.
private func partsWithoutThoughts(_ parts: [GeminiPart]?) -> [GeminiPart] {
    (parts ?? []).compactMap { part in
        guard case .text(let text) = part, text.thought == true else { return part }
        guard let signature = text.thoughtSignature else { return nil }
        return .text(GeminiTextPart(text: "", thoughtSignature: signature))
    }
}

/// The finish reason of a reply without function calls, if it says that the reply was cut off.
///
/// A blocked reply without any text has an error of its own; see `requireAnswer(in:finishReason:)`.
/// Function calls arrive whole, so a finish reason doesn't cut them off.
private func cutOffReason(_ finishReason: String?, parts: [GeminiPart], hasFunctionCalls: Bool) -> String? {
    guard let finishReason, finishReason != "STOP", !hasFunctionCalls else { return nil }
    return finishReason == "MAX_TOKENS" || !textPartsText(parts).isEmpty ? finishReason : nil
}

/// Throws an error that names the finish reason
/// if Gemini blocked or cut off a round without function calls before it wrote any text.
///
/// An empty round that finished with `STOP`, or without a reason, is a valid empty reply.
/// Text that was cut off is still a reply.
private func requireAnswer(in parts: [GeminiPart], finishReason: String?) throws {
    guard let finishReason, finishReason != "STOP", textPartsText(parts).isEmpty else { return }
    switch finishReason {
    case "SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII":
        throw LanguageModelSession.GenerationError.guardrailViolation(
            .init(debugDescription: "Gemini blocked the response with finish reason \(finishReason)")
        )
    default:
        throw GeminiError.noAnswer(finishReason: finishReason)
    }
}

private func toGeminiFunctionResponse(
    _ toolOutput: Transcript.ToolOutput
) throws -> GeminiFunctionResponse {
    var resultValues: [String] = []
    var structuredValue: JSONValue?
    var parts: [GeminiPart] = []

    for segment in toolOutput.segments {
        switch segment {
        case .text(let text):
            resultValues.append(text.content)
        case .structure(let structured):
            // Send the content's plain JSON, not the `Codable` form of `GeneratedContent`.
            let jsonString = structured.content.jsonString
            resultValues.append(jsonString)
            structuredValue = try? JSONDecoder().decode(JSONValue.self, from: Data(jsonString.utf8))
        case .image(let image):
            switch image.source {
            case .data(let data, let mimeType):
                guard ["image/png", "image/jpeg", "image/webp"].contains(mimeType) else {
                    resultValues.append("<image>")
                    continue
                }
                parts.append(
                    .inlineData(
                        GeminiInlineData(
                            mimeType: mimeType,
                            data: data.base64EncodedString()
                        )
                    )
                )
            case .url(let url):
                if url.isFileURL {
                    if let data = try geminiFunctionResponseData(from: url) {
                        parts.append(.inlineData(data))
                    } else {
                        resultValues.append("<image>")
                    }
                } else {
                    resultValues.append(url.absoluteString)
                }
            }
        }
    }

    // Gemini requires `response` to be a JSON object,
    // so the result goes under a `result` key, as Google's Python SDK does.
    // An output with only structured content sends that content as a JSON value;
    // any other output sends its parts as one string.
    var response: [String: JSONValue] = [:]
    if resultValues.count == 1, let structuredValue {
        response["result"] = structuredValue
    } else if !resultValues.isEmpty {
        response["result"] = .string(resultValues.joined(separator: "\n"))
    }
    return GeminiFunctionResponse(
        name: toolOutput.toolName,
        response: response,
        parts: parts.isEmpty ? nil : parts
    )
}

private func geminiFunctionResponseData(from url: URL) throws -> GeminiInlineData? {
    let mimeType: String
    switch url.pathExtension.lowercased() {
    case "png": mimeType = "image/png"
    case "jpg", "jpeg": mimeType = "image/jpeg"
    case "webp": mimeType = "image/webp"
    default: return nil
    }
    return try GeminiInlineData(
        mimeType: mimeType,
        data: Data(contentsOf: url).base64EncodedString()
    )
}

// MARK: - Supporting Types

extension Transcript {
    /// The text of the transcript's instructions, for the request's `systemInstruction` field,
    /// or `nil` if it has none.
    ///
    /// Gemini takes instructions in that field, outside `contents`,
    /// so they don't go to the model as something the user said.
    /// The field takes only text, so image segments are left out.
    /// Each instructions entry is kept, in order.
    fileprivate var geminiSystemInstruction: String? {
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

    fileprivate func toGeminiContent() throws -> [GeminiContent] {
        var messages = [GeminiContent]()
        var pendingFunctionResponses = [GeminiPart]()

        func flushFunctionResponses() {
            guard !pendingFunctionResponses.isEmpty else { return }
            messages.append(.init(role: .user, parts: pendingFunctionResponses))
            pendingFunctionResponses.removeAll(keepingCapacity: true)
        }

        for item in geminiReplayEntries {
            switch item {
            case .instructions:
                // Sent in the request's `systemInstruction` field; see `geminiSystemInstruction`.
                continue
            case .prompt(let prompt):
                flushFunctionResponses()
                messages.append(
                    .init(
                        role: .user,
                        parts: convertSegmentsToGeminiParts(prompt.segments)
                    )
                )
            case .reasoning:
                // Keep display history in the transcript without sending unsupported replay state.
                continue
            case .response(let response):
                flushFunctionResponses()
                messages.append(
                    .init(
                        role: .model,
                        parts: restoreTextParts(from: response.providerMetadata)
                            ?? convertSegmentsToGeminiParts(response.segments)
                    )
                )
            case .toolCalls(let toolCalls):
                flushFunctionResponses()
                // Add model's response with function calls
                let functionCallParts: [GeminiPart] = toolCalls.map { call in
                    let args = call.arguments.jsonValue.objectValue ?? [:]
                    return .functionCall(
                        GeminiFunctionCall(
                            name: call.toolName,
                            args: args,
                            thoughtSignature: call.providerMetadata?[thoughtSignatureMetadataKey]
                        )
                    )
                }
                messages.append(
                    .init(
                        role: .model,
                        parts: restoreTextParts(from: toolCalls.providerMetadata, around: functionCallParts)
                            ?? functionCallParts
                    )
                )
            case .toolOutput(let toolOutput):
                // Coalesce consecutive function responses into one user message (Gemini requires
                // one turn carrying a functionResponse part for each parallel functionCall).
                let functionResponse = try toGeminiFunctionResponse(toolOutput)
                pendingFunctionResponses.append(.functionResponse(functionResponse))
            }
        }
        flushFunctionResponses()
        return messages
    }
}

private enum GeminiTool: Sendable {
    case functionDeclarations([GeminiFunctionDeclaration])
    case googleSearch
    case urlContext
    case codeExecution
    case googleMaps(latitude: Double?, longitude: Double?)

    var jsonValue: JSONValue {
        get throws {
            switch self {
            case .functionDeclarations(let declarations):
                return .object(["function_declarations": try JSONValue(declarations)])
            case .googleSearch:
                return .object(["google_search": .object([:])])
            case .urlContext:
                return .object(["url_context": .object([:])])
            case .codeExecution:
                return .object(["code_execution": .object([:])])
            case .googleMaps:
                return .object(["google_maps": .object([:])])
            }
        }
    }

    /// Whether this tool holds the session's function declarations, not a server tool.
    var isFunctionDeclarations: Bool {
        if case .functionDeclarations = self { return true }
        return false
    }

    var toolConfigValue: JSONValue? {
        switch self {
        case .googleMaps(let latitude, let longitude):
            guard let lat = latitude, let lng = longitude else { return nil }
            return .object([
                "retrievalConfig": .object([
                    "latLng": .object([
                        "latitude": .double(lat),
                        "longitude": .double(lng),
                    ])
                ])
            ])
        default:
            return nil
        }
    }
}

private struct GeminiFunctionDeclaration: Codable, Sendable {
    let name: String
    let description: String
    let parameters: JSONSchema
}

private struct GeminiContent: Codable, Sendable {
    enum Role: String, Codable, Sendable {
        case user
        case model
        case tool
    }

    let role: Role?
    let parts: [GeminiPart]?
}

private enum GeminiPart: Codable, Sendable {
    case text(GeminiTextPart)
    case functionCall(GeminiFunctionCall)
    case functionResponse(GeminiFunctionResponse)
    case inlineData(GeminiInlineData)
    case fileData(GeminiFileData)
    case other(JSONValue)

    enum CodingKeys: String, CodingKey {
        case text
        case functionCall
        case functionResponse
        case thoughtSignature
        case thought
        case inlineData
        case fileData
    }

    init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)

        if container.contains(.text) {
            let text = try container.decode(String.self, forKey: .text)
            self = .text(
                GeminiTextPart(
                    text: text,
                    thoughtSignature: try container.decodeIfPresent(String.self, forKey: .thoughtSignature),
                    thought: try container.decodeIfPresent(Bool.self, forKey: .thought)
                )
            )
        } else if container.contains(.functionCall) {
            // `thoughtSignature` is a sibling of `functionCall` within the part, not a member of it.
            // Thinking models require it to be echoed back verbatim, so it travels with the call.
            var call = try container.decode(GeminiFunctionCall.self, forKey: .functionCall)
            call.thoughtSignature = try container.decodeIfPresent(String.self, forKey: .thoughtSignature)
            self = .functionCall(call)
        } else if container.contains(.functionResponse) {
            self = .functionResponse(try container.decode(GeminiFunctionResponse.self, forKey: .functionResponse))
        } else if container.contains(.inlineData) {
            self = .inlineData(try container.decode(GeminiInlineData.self, forKey: .inlineData))
        } else if container.contains(.fileData) {
            self = .fileData(try container.decode(GeminiFileData.self, forKey: .fileData))
        } else if container.contains(.thoughtSignature) {
            // Streaming may deliver a signature in a final part without text.
            self = .text(
                GeminiTextPart(
                    text: "",
                    thoughtSignature: try container.decode(String.self, forKey: .thoughtSignature)
                )
            )
        } else {
            // Preserve server-tool and future part types (such as `executableCode` and
            // `codeExecutionResult`) so decoding doesn't fail or drop streamed chunks.
            self = .other(try JSONValue(from: decoder))
        }
    }

    func encode(to encoder: any Encoder) throws {
        switch self {
        case .other(let value):
            try value.encode(to: encoder)
            return
        default:
            break
        }
        var container = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case .text(let part):
            try container.encode(part.text, forKey: .text)
            try container.encodeIfPresent(part.thoughtSignature, forKey: .thoughtSignature)
            try container.encodeIfPresent(part.thought, forKey: .thought)
        case .functionCall(let call):
            try container.encode(call, forKey: .functionCall)
            try container.encodeIfPresent(call.thoughtSignature, forKey: .thoughtSignature)
        case .functionResponse(let response):
            try container.encode(response, forKey: .functionResponse)
        case .inlineData(let data):
            try container.encode(data, forKey: .inlineData)
        case .fileData(let data):
            try container.encode(data, forKey: .fileData)
        case .other:
            break
        }
    }
}

private struct GeminiTextPart: Codable, Sendable {
    let text: String
    var thoughtSignature: String? = nil
    var thought: Bool? = nil
}

private let textPartsMetadataKey = "gemini.textParts"

private struct GeminiTextHistoryPart: Codable {
    let index: Int
    let part: GeminiTextPart
}

// Keep signed text on its original part,
// including unsigned siblings and their order relative to function calls.
// Call arguments remain in the transcript's semantic representation.
// Tool-call rounds keep unsigned text too,
// so the follow-up request replays what the model wrote before its calls.
private func textPartMetadata(
    _ parts: [GeminiPart],
    includeUnsignedText: Bool = false
) throws -> [String: String]? {
    // Only text and function-call parts are replayed in history, so index against those
    // rather than non-replayable server-tool or media parts.
    let replayableParts = parts.filter { part in
        switch part {
        case .text, .functionCall: true
        default: false
        }
    }
    let textParts = replayableParts.enumerated().compactMap { index, part -> GeminiTextHistoryPart? in
        guard case .text(let text) = part else { return nil }
        return GeminiTextHistoryPart(index: index, part: text)
    }
    guard
        includeUnsignedText
            ? !textParts.isEmpty
            : textParts.contains(where: { $0.part.thoughtSignature != nil })
    else { return nil }
    let data = try JSONEncoder().encode(textParts)
    return [textPartsMetadataKey: String(decoding: data, as: UTF8.self)]
}

/// The text of the stored text parts in `metadata`, if there are any.
private func storedText(in metadata: [String: String]?) -> String? {
    guard let json = metadata?[textPartsMetadataKey],
        let textParts = try? JSONDecoder().decode([GeminiTextHistoryPart].self, from: Data(json.utf8))
    else { return nil }
    return textParts.map(\.part.text).joined()
}

extension Transcript {
    /// The entries to send on replay, with each turn's stored text parts resolved.
    ///
    /// A string response shows the caller the text of its turn's tool rounds,
    /// and a caller can edit, rebuild, or remove the response but can't see the metadata.
    /// So stored parts apply only when the response's segments still contain their text,
    /// and replay sends only text that is in the current segments.
    /// Otherwise, the segments are the turn's text, without the old signatures,
    /// and the rounds send only their calls, which keep their signatures.
    /// The same goes for a finished turn without a response.
    fileprivate var geminiReplayEntries: [Entry] {
        var entries = Array(self)
        var removed: Set<Int> = []
        for turn in assistantTurns(entries) {
            if case .prompt(let prompt) = entries[turn.range.lowerBound], prompt.responseFormat != nil {
                resolveStructuredTurn(in: &entries, turn: turn.range)
            } else {
                resolveStringTurn(in: &entries, turn: turn.range, isLast: turn.isLast, removed: &removed)
            }
        }
        return addingNotExecutedToolOutputs(to: entries.indices.filter { !removed.contains($0) }.map { entries[$0] })
    }

    private func resolveStringTurn(
        in entries: inout [Entry],
        turn: Range<Int>,
        isLast: Bool,
        removed: inout Set<Int>
    ) {
        let roundText = entries[turn].compactMap { entry -> String? in
            if case .toolCalls(let calls) = entry { storedText(in: calls.providerMetadata) } else { nil }
        }.joined()
        var hasResponse = false
        var isCurrent = true
        var carried = roundText
        for index in turn {
            guard case .response(var response) = entries[index] else { continue }
            hasResponse = true
            let text = response.segments.singleText
            if response.providerMetadata == stoppedResponseContentMetadata, text == "" {
                removed.insert(index)
            } else if let text, text.hasPrefix(carried) {
                let rest = String(text.dropFirst(carried.count))
                if rest.isEmpty, !carried.isEmpty {
                    removed.insert(index)
                } else if storedText(in: response.providerMetadata) != rest {
                    response.providerMetadata?[textPartsMetadataKey] = nil
                    response.segments = [.text(.init(content: rest))]
                    entries[index] = .response(response)
                }
            } else {
                isCurrent = false
                response.providerMetadata?[textPartsMetadataKey] = nil
                entries[index] = .response(response)
            }
            carried = ""
        }
        guard !(hasResponse ? isCurrent : isLast) else { return }
        for index in turn {
            guard case .toolCalls(var calls) = entries[index] else { continue }
            calls.providerMetadata?[textPartsMetadataKey] = nil
            entries[index] = .toolCalls(calls)
        }
    }

    /// A structured response doesn't include its rounds' text, so they keep it.
    /// Its stored parts apply only when they are still the response's content.
    private func resolveStructuredTurn(in entries: inout [Entry], turn: Range<Int>) {
        for index in turn {
            guard case .response(var response) = entries[index] else { continue }
            let current = response.segments.singleText.flatMap { try? GeneratedContent(json: $0) }
            let stored = storedText(in: response.providerMetadata).flatMap { try? GeneratedContent(json: $0) }
            if current == nil || current != stored {
                response.providerMetadata?[textPartsMetadataKey] = nil
                entries[index] = .response(response)
            }
        }
    }
}

extension [Transcript.Segment] {
    /// The segments' text, if they are all text.
    fileprivate var singleText: String? {
        var result = ""
        for segment in self {
            guard case .text(let text) = segment else { return nil }
            result += text.content
        }
        return result
    }
}

private func restoreTextParts(
    from metadata: [String: String]?,
    around functionCalls: [GeminiPart] = []
) -> [GeminiPart]? {
    guard let json = metadata?[textPartsMetadataKey],
        let textParts = try? JSONDecoder().decode([GeminiTextHistoryPart].self, from: Data(json.utf8))
    else { return nil }
    var parts = functionCalls
    for text in textParts {
        guard (0 ... parts.count).contains(text.index) else { return nil }
        parts.insert(.text(text.part), at: text.index)
    }
    return parts
}

private struct GeminiInlineData: Codable, Sendable {
    let mimeType: String
    let data: String

    init(mimeType: String, data: String) {
        self.mimeType = mimeType
        self.data = data
    }

    enum CodingKeys: String, CodingKey {
        case mimeType = "mime_type"
        case camelCaseMimeType = "mimeType"
        case data
    }

    init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.mimeType =
            try container.decodeIfPresent(String.self, forKey: .camelCaseMimeType)
            ?? container.decode(String.self, forKey: .mimeType)
        self.data = try container.decode(String.self, forKey: .data)
    }

    func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(mimeType, forKey: .mimeType)
        try container.encode(data, forKey: .data)
    }
}

private struct GeminiFileData: Codable, Sendable {
    let fileURI: String

    init(fileURI: String) {
        self.fileURI = fileURI
    }

    enum CodingKeys: String, CodingKey {
        case fileURI = "file_uri"
        case camelCaseFileURI = "fileUri"
    }

    init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.fileURI =
            try container.decodeIfPresent(String.self, forKey: .camelCaseFileURI)
            ?? container.decode(String.self, forKey: .fileURI)
    }

    func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(fileURI, forKey: .fileURI)
    }
}

private func convertSegmentsToGeminiParts(_ segments: [Transcript.Segment]) -> [GeminiPart] {
    var parts: [GeminiPart] = []
    parts.reserveCapacity(segments.count)
    for segment in segments {
        switch segment {
        case .text(let t):
            parts.append(.text(GeminiTextPart(text: t.content)))
        case .structure(let s):
            parts.append(.text(GeminiTextPart(text: s.content.jsonString)))
        case .image(let img):
            switch img.source {
            case .data(let data, let mime):
                parts.append(.inlineData(GeminiInlineData(mimeType: mime, data: data.base64EncodedString())))
            case .url(let url):
                parts.append(.fileData(GeminiFileData(fileURI: url.absoluteString)))
            }
        }
    }
    return parts
}

/// Key under which a thought signature is kept in ``Transcript/ToolCall/providerMetadata``.
private let thoughtSignatureMetadataKey = "thoughtSignature"

private struct GeminiFunctionCall: Codable, Sendable {
    let name: String
    let args: [String: JSONValue]?

    /// The opaque thought signature Gemini attached to this call, if any.
    ///
    /// Deliberately absent from ``CodingKeys``: on the wire the signature sits on the enclosing
    /// part, so ``GeminiPart`` is what reads and writes it.
    var thoughtSignature: String?

    init(name: String, args: [String: JSONValue]?, thoughtSignature: String? = nil) {
        self.name = name
        self.args = args
        self.thoughtSignature = thoughtSignature
    }

    enum CodingKeys: String, CodingKey {
        case name
        case args
    }
}

private struct GeminiFunctionResponse: Codable, Sendable {
    let name: String
    let response: [String: JSONValue]
    let parts: [GeminiPart]?
}

private struct GeminiGenerateContentResponse: Codable, Sendable {
    var candidates: [GeminiCandidate] { decodedCandidates ?? [] }
    private let decodedCandidates: [GeminiCandidate]?
    let promptFeedback: GeminiPromptFeedback?
    let usageMetadata: GeminiUsageMetadata?

    /// Why Gemini blocked the prompt, in which case there are no candidates.
    var blockReason: String? { promptFeedback?.blockReason }

    enum CodingKeys: String, CodingKey {
        case decodedCandidates = "candidates"
        case promptFeedback
        case usageMetadata = "usageMetadata"
    }
}

private struct GeminiPromptFeedback: Codable, Sendable {
    let blockReason: String?
}

private struct GeminiCandidate: Codable, Sendable {
    let content: GeminiContent?
    let finishReason: String?

    enum CodingKeys: String, CodingKey {
        case content
        case finishReason
    }
}

private struct GeminiUsageMetadata: Codable, Sendable {
    let promptTokenCount: Int?
    let toolUsePromptTokenCount: Int?
    let cachedContentTokenCount: Int?
    let candidatesTokenCount: Int?
    let totalTokenCount: Int?
    let thoughtsTokenCount: Int?

    var reportedUsage: ReportedUsage? {
        func sum(_ lhs: Int?, _ rhs: Int?) -> Int? {
            guard lhs != nil || rhs != nil else { return nil }
            return (lhs ?? 0) + (rhs ?? 0)
        }
        // Gemini reports tool-use prompts and reasoning separately from the main counts.
        return ReportedUsage(
            input: .init(
                totalTokenCount: sum(promptTokenCount, toolUsePromptTokenCount),
                cachedTokenCount: cachedContentTokenCount
            ),
            output: .init(
                totalTokenCount: sum(candidatesTokenCount, thoughtsTokenCount),
                reasoningTokenCount: thoughtsTokenCount
            )
        ).normalized
    }

    enum CodingKeys: String, CodingKey {
        case promptTokenCount
        case toolUsePromptTokenCount
        case cachedContentTokenCount
        case candidatesTokenCount
        case totalTokenCount
        case thoughtsTokenCount
    }
}

/// The error for a reply without a candidate, because Gemini blocked the prompt or for an unknown reason.
///
/// If tools ran before, the error has their rounds in `completed`,
/// so that a retry doesn't run the tools again.
private func noCandidateError(
    blockReason: String?,
    partialText: String,
    completed: [Transcript.Entry]
) -> any Error {
    let blocked = blockReason.map { "Gemini blocked the prompt with block reason \($0)" }
    guard completed.isEmpty else {
        return LanguageModelSession.IncompleteResponse(
            provider: "Gemini",
            reason: blocked ?? GeminiError.noCandidate.description,
            partialText: partialText,
            transcriptEntries: ArraySlice(completed),
            defaultTokenLimit: nil
        )
    }
    guard let blocked else { return GeminiError.noCandidate }
    return LanguageModelSession.GenerationError.guardrailViolation(.init(debugDescription: blocked))
}

enum GeminiError: Error, CustomStringConvertible {
    case noCandidate
    case noAnswer(finishReason: String)

    var description: String {
        switch self {
        case .noCandidate:
            return "No candidate in response"
        case .noAnswer(let finishReason):
            return "No answer in response, which ended with finish reason \(finishReason)"
        }
    }
}

extension HTTPField.Name {
    fileprivate static let googleAPIKey = Self("x-goog-api-key")!
}
