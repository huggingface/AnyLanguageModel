#if CoreML
    import Foundation
    import CoreML
    import Tokenizers
    import JSONSchema
    @preconcurrency import Generation
    @preconcurrency import Models

    /// A language model that runs locally using Core ML.
    ///
    /// Use this model to run language models on-device with Core ML.
    /// The model must be compiled to `.mlmodelc` format before use.
    ///
    /// ```swift
    /// let modelURL = Bundle.main.url(
    ///     forResource: "MyModel",
    ///     withExtension: "mlmodelc"
    /// )!
    /// let model = try await CoreMLLanguageModel(url: modelURL)
    /// ```
    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    public struct CoreMLLanguageModel: AnyLanguageModel.LanguageModel {
        /// The reason the model is unavailable.
        /// This model is always available.
        public typealias UnavailableReason = Never

        private let model: Models.LanguageModel
        private let tokenizer: any Tokenizer
        private let tokenCache: StructuredGenerationTokenCache
        /// Lets one request at a time use the model, which can keep its state between tokens.
        private let generationSerializer = ProfileActionSerializer()
        private let chatTemplateHandler: (@Sendable (Instructions?, Prompt) -> [Message])?
        private let toolsHandler: (@Sendable ([any Tool]) -> [ToolSpec])?

        /// Creates a Core ML language model.
        ///
        /// - Parameters:
        ///   - url: The URL to a compiled Core ML model (`.mlmodelc`).
        ///   - computeUnits: The compute units to use for inference.
        ///   - chatTemplateHandler: An optional handler to format chat messages.
        ///   - toolsHandler: An optional handler to convert tools to the model's expected format.
        ///
        /// - Throws: A `CoreMLLanguageModelError` if the model can't be loaded, the file doesn't exist, or the model is invalid.
        public init(
            url: URL,
            computeUnits: MLComputeUnits = .all,
            chatTemplateHandler: (@Sendable (Instructions?, Prompt) -> [Message])? = nil,
            toolsHandler: (@Sendable ([any Tool]) -> [ToolSpec])? = nil
        ) async throws {
            // Ensure the model is already compiled
            guard url.pathExtension == "mlmodelc" else {
                throw CoreMLLanguageModelError.compiledModelRequired
            }

            // Check if the file exists first
            guard FileManager.default.fileExists(atPath: url.path) else {
                throw CoreMLLanguageModelError.modelNotFound(url)
            }

            do {
                // Load the model with the specified compute units
                self.model = try Models.LanguageModel.loadCompiled(url: url, computeUnits: computeUnits)
            } catch {
                // Map CoreML errors to our specific error cases
                throw CoreMLLanguageModelError.modelInvalid(url, underlyingError: error)
            }

            // Load the tokenizer
            self.tokenizer = try await model.tokenizer
            self.tokenCache = StructuredGenerationTokenCache()

            self.chatTemplateHandler = chatTemplateHandler
            self.toolsHandler = toolsHandler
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
            let requestContext = session.resolvedRequestContext()
            try validateNoImageSegments(in: requestContext.transcript)

            if type != String.self {
                let (jsonString, usage) = try await generateStructuredJSON(
                    requestContext: requestContext,
                    prompt: prompt,
                    schema: schema,
                    options: options,
                    includeSchemaInPrompt: includeSchemaInPrompt
                )
                let generatedContent = try GeneratedContent(json: jsonString)
                let content = try type.init(generatedContent)
                return LanguageModelSession.Response(
                    content: content,
                    rawContent: generatedContent,
                    transcriptEntries: ArraySlice([]),
                    usage: usage
                )
            }

            let tokens: [Int]
            if let chatTemplateHandler = chatTemplateHandler {
                // Use chat template handler with optional tools
                let messages = chatTemplateHandler(requestContext.instructions, prompt)
                let toolSpecs: [ToolSpec]? = toolsHandler?(options.toolsOffered(from: requestContext.tools))
                tokens = try tokenizer.applyChatTemplate(messages: messages, tools: toolSpecs)
            } else {
                // Fall back to direct tokenizer encoding
                tokens = tokenizer.encode(text: prompt.description)
            }

            // Convert AnyLanguageModel GenerationOptions to swift-transformers GenerationConfig
            let generationConfig = try limited(Self.toGenerationConfig(options), promptTokenCount: tokens.count)

            let outputTokens = try await generateTokens(after: tokens, config: generationConfig)

            // Strip the prompt at the token level to avoid issues with
            // normalization or whitespace differences in decoded strings
            var counts = LocalGenerationUsage(promptTokenCount: tokens.count)
            let assistantTokenSlice = counts.generatedTokens(in: outputTokens)
            counts.generatedTokenCount = assistantTokenSlice.count
            let usage = counts.value
            let assistantText = tokenizer.decode(tokens: Array(assistantTokenSlice))

            return LanguageModelSession.Response(
                content: assistantText as! Content,
                rawContent: GeneratedContent(assistantText),
                transcriptEntries: ArraySlice([]),
                usage: usage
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
            guard type == String.self else {
                return streamStructuredResponse(within: session) {
                    try await self.respond(
                        within: session,
                        to: prompt,
                        generating: type,
                        schema: schema,
                        includeSchemaInPrompt: includeSchemaInPrompt,
                        options: options
                    )
                }
            }

            // Transform the generation into ResponseStream snapshots
            let stream: AsyncThrowingStream<LanguageModelSession.ResponseStream<Content>.Snapshot, any Error> = .init {
                @Sendable continuation in
                let task = Task {
                    do {
                        let requestContext = session.resolvedRequestContext()
                        try validateNoImageSegments(in: requestContext.transcript)
                        let tokens: [Int]
                        if let chatTemplateHandler = chatTemplateHandler {
                            // Use chat template handler with optional tools
                            let messages = chatTemplateHandler(requestContext.instructions, prompt)
                            let toolSpecs: [ToolSpec]? = toolsHandler?(
                                options.toolsOffered(from: requestContext.tools)
                            )
                            tokens = try tokenizer.applyChatTemplate(messages: messages, tools: toolSpecs)
                        } else {
                            // Fall back to direct tokenizer encoding
                            tokens = tokenizer.encode(text: prompt.description)
                        }

                        // Convert AnyLanguageModel GenerationOptions to swift-transformers GenerationConfig
                        let generationConfig = try limited(
                            Self.toGenerationConfig(options),
                            promptTokenCount: tokens.count
                        )

                        let tokenStream = Locked(LocalGenerationTokenStream(promptTokenCount: tokens.count))

                        @Sendable func yieldTokens(_ tokenIDs: [Int]) {
                            let update = tokenStream.withLock { stream in
                                stream.update(tokenIDs, decode: { tokenizer.decode(tokens: $0) })
                            }
                            guard let update else { return }
                            continuation.yield(
                                .init(
                                    content: (update.text as! Content).asPartiallyGenerated(),
                                    rawContent: GeneratedContent(update.text),
                                    usage: update.usage
                                )
                            )
                        }

                        let outputTokens = try await generateTokens(
                            after: tokens,
                            config: generationConfig,
                            onTokens: yieldTokens
                        )
                        // EOS or a zero-token generation may finish without a callback.
                        yieldTokens(outputTokens)

                        continuation.finish()
                    } catch {
                        continuation.finish(throwing: error)
                    }
                }

                continuation.onTermination = { _ in
                    task.cancel()
                }
            }

            return LanguageModelSession.ResponseStream(stream: stream)
        }

        // MARK: - Image Validation

        private func validateNoImageSegments(in transcript: Transcript) throws {
            // Note: Instructions is a plain text type without segments, so no image check needed there.
            // Check for image segments in the most recent prompt
            for entry in transcript.reversed() {
                if case .prompt(let p) = entry {
                    for segment in p.segments {
                        if case .image = segment {
                            throw CoreMLLanguageModelError.unsupportedFeature
                        }
                    }
                    break
                }
            }
        }
    }

    /// Errors that can occur when working with Core ML language models.
    ///
    /// - Note: This API is exclusive to AnyLanguageModel
    ///   and using it means your code is no longer drop-in compatible
    ///   with the Foundation Models framework.
    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    public enum CoreMLLanguageModelError: LocalizedError {
        /// The provided model isn't a compiled Core ML model.
        case compiledModelRequired

        /// The model file was not found at the specified URL.
        case modelNotFound(URL)

        /// The model file was found but is corrupted, incompatible, or otherwise invalid.
        case modelInvalid(URL, underlyingError: Error)
        /// Image segments are not supported in CoreMLLanguageModel
        case unsupportedFeature
        /// Structured response streaming is not supported in CoreMLLanguageModel
        case structuredStreamingUnsupported

        public var errorDescription: String? {
            switch self {
            case .compiledModelRequired:
                return
                    "A compiled Core ML model (.mlmodelc) is required. Please compile your model first using MLModel.compileModel(at:)."
            case .modelNotFound(let url):
                return "Core ML model not found at: \(url.path). Please verify the file exists and the path is correct."
            case .modelInvalid(let url, let underlyingError):
                return
                    "Core ML model at \(url.path) is invalid or corrupted: \(underlyingError.localizedDescription). Please verify the model file is valid and compatible with the current Core ML version."
            case .unsupportedFeature:
                return "This CoreMLLanguageModel does not support image segments"
            case .structuredStreamingUnsupported:
                return "This CoreMLLanguageModel does not support structured response streaming"
            }
        }
    }

    // MARK: -

    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    extension CoreMLLanguageModel {
        static func toGenerationConfig(_ options: GenerationOptions) -> GenerationConfig {
            var config = GenerationConfig(maxNewTokens: options.maximumResponseTokens ?? 2048)

            // Map temperature
            if let temperature = options.temperature {
                config.temperature = Float(temperature)
                config.doSample = temperature > 0
            }

            // Map sampling mode
            if let sampling = options.sampling {
                switch sampling.mode {
                case .greedy:
                    config.doSample = false
                case .topK(let k, _):
                    config.doSample = true
                    config.topK = k
                case .nucleus(let p, _):
                    config.doSample = true
                    config.topP = Float(p)
                }
            }

            return config
        }

        /// Returns `config` with the end token and the token limits for a prompt of `promptTokenCount` tokens.
        private func limited(_ config: GenerationConfig, promptTokenCount: Int) throws -> GenerationConfig {
            var config = config
            config.eosTokenId = tokenizer.eosTokenId
            config.bosTokenId = tokenizer.bosTokenId
            return try Self.limited(
                config,
                promptTokenCount: promptTokenCount,
                maxContextLength: model.maxContextLength
            )
        }

        /// Returns `config` with token limits that keep the prompt and the output within the model's context.
        ///
        /// swift-transformers stops at `maxLength`, which counts the prompt and is 20 unless it's set.
        /// It doesn't check the context length,
        /// and stops the process when it pads a sequence that fills the context.
        ///
        /// - Throws: ``LanguageModelSession/GenerationError/exceededContextWindowSize(_:)``
        ///   if the prompt leaves no room for a response.
        static func limited(
            _ config: GenerationConfig,
            promptTokenCount: Int,
            maxContextLength: Int
        ) throws -> GenerationConfig {
            guard promptTokenCount < maxContextLength else {
                throw LanguageModelSession.GenerationError.exceededContextWindowSize(
                    .init(
                        debugDescription:
                            "The prompt has \(promptTokenCount) tokens, and the model's context holds \(maxContextLength)"
                    )
                )
            }
            var config = config
            config.maxNewTokens = min(config.maxNewTokens, maxContextLength - promptTokenCount)
            config.maxLength = promptTokenCount + config.maxNewTokens
            return config
        }

        /// Generates text tokens after `prompt`, once no other request uses the model.
        private func generateTokens(
            after prompt: [Int],
            config: GenerationConfig,
            onTokens: @escaping @Sendable ([Int]) -> Void = { _ in }
        ) async throws -> [Int] {
            let endTokens = Self.endTokens(of: tokenizer)
            return try await generationSerializer.run {
                await model.resetState()
                return try await Self.generateTokens(
                    after: prompt,
                    config: config,
                    endTokens: endTokens,
                    using: model,
                    model: model.callAsFunction,
                    onTokens: onTokens
                )
            }
        }

        /// Generates one token at a time, up to the config's `maxNewTokens` or an end token.
        ///
        /// swift-transformers doesn't check for cancellation while it generates,
        /// and it stops at one end token only.
        ///
        /// - Returns: The prompt and the generated tokens, without the end token.
        /// - Throws: `CancellationError` if the task is cancelled between tokens.
        static func generateTokens(
            after prompt: [Int],
            config: GenerationConfig,
            endTokens: Set<Int>,
            using generation: some Generation,
            model: NextTokenModel,
            onTokens: ([Int]) -> Void = { _ in }
        ) async throws -> [Int] {
            var tokens = prompt
            var config = config
            let maxNewTokens = config.maxNewTokens
            config.maxNewTokens = 1
            config.eosTokenId = nil
            // `likelyTokens` applies these steps, and swift-transformers then draws the token.
            let nucleusConfig = config.topP < 1 ? config : nil
            if nucleusConfig != nil {
                config.temperature = 1
                config.topK = 0
                config.topP = 1
            }
            for _ in 0 ..< max(0, maxNewTokens) {
                try Task.checkCancellation()
                config.maxLength = tokens.count + 1
                let output = await generation.generate(config: config, tokens: tokens) { tokens, config in
                    // A Float16 sum of many small probabilities stops growing,
                    // so swift-transformers could never sample the tokens after that point.
                    let scores = await model(tokens, config).cast(to: Float.self)
                    guard let nucleusConfig else { return scores }
                    let values = await scores.shapedArray(of: Float.self).scalars
                    var likelyScores = [Float](repeating: -.infinity, count: values.count)
                    for (token, score) in likelyTokens(from: values, among: values.indices, config: nucleusConfig) {
                        likelyScores[token] = score
                    }
                    return MLTensor(shape: scores.shape, scalars: likelyScores)
                }
                guard let token = output.last, !endTokens.contains(token) else { break }
                tokens = output
                onTokens(tokens)
            }
            try Task.checkCancellation()
            return tokens
        }

        /// The tokens that end a response: the tokenizer's end token,
        /// and the tokens that end a turn in common chat templates.
        ///
        /// A chat model's end token can differ from the token that ends its turns,
        /// like `<|end|>` in Phi-3.
        ///
        /// - Parameter tokenID: Returns a token's ID, or `nil` if the vocabulary doesn't have it.
        static func endTokens(eosTokenId: Int?, tokenID: (String) -> Int?) -> Set<Int> {
            var turnEnds = ["<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<turn|>"]
            // In gpt-oss, `<|end|>` ends one message of a turn, and `<|return|>` ends the turn.
            if tokenID("<|return|>") == nil { turnEnds.append("<|end|>") }
            var tokens = Set(turnEnds.compactMap(tokenID))
            if let eosTokenId { tokens.insert(eosTokenId) }
            return tokens
        }

        private static func endTokens(of tokenizer: any Tokenizer) -> Set<Int> {
            endTokens(eosTokenId: tokenizer.eosTokenId) { token in
                // Some tokenizers return the unknown token's ID for a token that they don't have.
                tokenizer.convertTokenToId(token).flatMap { tokenizer.convertIdToToken($0) == token ? $0 : nil }
            }
        }

        static func toStructuredGenerationConfig(_ options: GenerationOptions) -> GenerationConfig {
            var config = GenerationConfig(maxNewTokens: options.maximumResponseTokens ?? 512)

            config.doSample = true
            if let temperature = options.temperature {
                config.temperature = Float(temperature)
                config.doSample = temperature > 0
            } else {
                config.temperature = 0.2
            }
            config.topP = 0.95
            config.repetitionPenalty = 1.1

            if let sampling = options.sampling {
                switch sampling.mode {
                case .greedy:
                    config.doSample = false
                case .topK(let k, _):
                    config.doSample = true
                    config.topK = k
                case .nucleus(let p, _):
                    config.doSample = true
                    config.topP = Float(p)
                }
            }

            return config
        }

        private func generateStructuredJSON(
            requestContext: LanguageModelSession.RequestContext,
            prompt: Prompt,
            schema: GenerationSchema,
            options: GenerationOptions,
            includeSchemaInPrompt: Bool
        ) async throws -> (String, LanguageModelSession.Usage) {
            let promptTokens = try structuredPromptTokens(
                requestContext: requestContext,
                tools: options.toolsOffered(from: requestContext.tools),
                prompt: prompt,
                schema: schema,
                includeSchemaInPrompt: includeSchemaInPrompt
            )

            let requestedConfig = Self.toStructuredGenerationConfig(options)
            let generationConfig = try limited(requestedConfig, promptTokenCount: promptTokens.count)

            return try await generationSerializer.run {
                await model.resetState()

                let tokenTensor = MLTensor(promptTokens.map(Int32.init)).expandingShape(at: 0)
                let initialLogits = await model.predictNextTokenScores(tokenTensor, config: generationConfig)
                let endTokens: Set<Int> = []

                let backend = try CoreMLTokenBackend(
                    model: model,
                    tokenizer: tokenizer,
                    config: generationConfig,
                    tokens: promptTokens,
                    initialLogits: initialLogits,
                    maximumTokens: generationConfig.maxNewTokens,
                    endTokens: endTokens
                )
                var generator = try ConstrainedJSONGenerator(backend: backend, schema: schema, tokenCache: tokenCache)
                let json = try await generator.generate(requestedTokens: requestedConfig.maxNewTokens)
                return (
                    json,
                    LocalGenerationUsage(
                        promptTokenCount: promptTokens.count,
                        generatedTokenCount: generator.generatedTokenCount
                    ).value
                )
            }
        }

        private func structuredPromptTokens(
            requestContext: LanguageModelSession.RequestContext,
            tools: [any Tool],
            prompt: Prompt,
            schema: GenerationSchema,
            includeSchemaInPrompt: Bool
        ) throws -> [Int] {
            if let chatTemplateHandler = chatTemplateHandler {
                var messages = chatTemplateHandler(requestContext.instructions, prompt)
                if includeSchemaInPrompt {
                    let schemaPrompt = schema.schemaPrompt()
                    if !schemaPrompt.isEmpty {
                        messages.insert(["role": "system", "content": schemaPrompt], at: 0)
                    }
                }
                let toolSpecs: [ToolSpec]? = toolsHandler?(tools)
                return try tokenizer.applyChatTemplate(messages: messages, tools: toolSpecs)
            }

            var text = prompt.description
            if includeSchemaInPrompt {
                let schemaPrompt = schema.schemaPrompt()
                if !schemaPrompt.isEmpty {
                    text = "\(schemaPrompt)\n\n\(text)"
                }
            }
            return tokenizer.encode(text: text)
        }
        private struct CoreMLTokenBackend: TokenBackend {
            let model: Models.LanguageModel
            let tokenizer: any Tokenizer
            let config: GenerationConfig
            let endTokens: Set<Int>
            let turnEndTokens: Set<Int>
            let eosToken: Int
            let vocabSize: Int

            var tokens: [Int]
            var currentLogits: MLTensor
            var remainingTokens: Int
            let totalTokenBudget: Int

            init(
                model: Models.LanguageModel,
                tokenizer: any Tokenizer,
                config: GenerationConfig,
                tokens: [Int],
                initialLogits: MLTensor,
                maximumTokens: Int,
                endTokens: Set<Int>
            ) throws {
                self.model = model
                self.tokenizer = tokenizer
                self.config = config
                self.tokens = tokens
                self.currentLogits = initialLogits
                self.remainingTokens = maximumTokens
                self.totalTokenBudget = maximumTokens
                self.endTokens = endTokens
                self.turnEndTokens = CoreMLLanguageModel.endTokens(of: tokenizer)
                self.eosToken = config.eosTokenId ?? tokenizer.eosTokenId ?? 0
                self.vocabSize = initialLogits.shape.last ?? 0
            }

            func tokenize(_ text: String) throws -> [Int] {
                tokenizer.encode(text: text, addSpecialTokens: false)
            }

            func tokenText(_ token: Int) -> String? {
                let decoded = tokenizer.decode(tokens: [token], skipSpecialTokens: false)
                return Self.tokenText(decoded: decoded, piece: tokenizer.convertIdToToken(token))
            }

            func text(of tokens: [Int], after previous: Int) -> String {
                text(of: tokens, after: previous) { tokenizer.decode(tokens: $0, skipSpecialTokens: false) }
            }

            func isSpecialToken(_ token: Int) -> Bool {
                let raw = tokenizer.decode(tokens: [token], skipSpecialTokens: false)
                guard !raw.isEmpty else { return false }
                let filtered = tokenizer.decode(tokens: [token], skipSpecialTokens: true)
                return filtered.isEmpty
            }

            func isByteToken(_ token: Int) -> Bool {
                tokenizer.convertIdToToken(token).map(Self.isBytePiece) ?? false
            }

            mutating func decode(_ token: Int) async throws {
                try Task.checkCancellation()
                tokens.append(token)
                remainingTokens -= 1
                // The last token can fill the context, which leaves no room to predict another.
                guard remainingTokens > 0 else { return }
                let tokenTensor = MLTensor(tokens.map(Int32.init)).expandingShape(at: 0)
                currentLogits = await model.predictNextTokenScores(tokenTensor, config: config)
            }

            mutating func sample(from allowedTokens: Set<Int>) async throws -> Int {
                guard !allowedTokens.isEmpty else {
                    throw ConstrainedGenerationError.tokenizationFailed
                }

                // A model can return Float16 scores.
                var scores = await currentLogits.cast(to: Float.self).shapedArray(of: Float.self).scalars
                CoreMLLanguageModel.penalize(tokens, in: &scores, by: config.repetitionPenalty)
                guard let token = CoreMLLanguageModel.chooseToken(from: scores, among: allowedTokens, config: config)
                else {
                    throw ConstrainedGenerationError.tokenizationFailed
                }
                return token
            }
        }

        /// Applies the repetition penalty once to each of `tokens`, however many times it occurs.
        ///
        /// A penalty above 1 makes a token less likely.
        static func penalize(_ tokens: [Int], in scores: inout [Float], by penalty: Float) {
            guard penalty > 0, penalty != 1 else { return }
            for token in Set(tokens) where scores.indices.contains(token) {
                scores[token] = scores[token] < 0 ? scores[token] * penalty : scores[token] / penalty
            }
        }

        /// Chooses one of `tokens`: the likeliest one, or a random one if `config` samples.
        ///
        /// - Returns: The token, or `nil` if no token of `tokens` has a probability.
        static func chooseToken(from scores: [Float], among tokens: Set<Int>, config: GenerationConfig) -> Int? {
            let tokens = Array(tokens.lazy.filter { scores.indices.contains($0) && scores[$0] > -.infinity })
            guard config.doSample else {
                // The lower of two equally likely tokens wins, as in a search from the first token.
                return tokens.max { scores[$0] == scores[$1] ? $0 > $1 : scores[$0] < scores[$1] }
            }

            let candidates = likelyTokens(from: scores, among: tokens, config: config)
            guard let best = candidates.first else { return nil }
            var total = 0.0
            let cumulative = candidates.map { candidate in
                total += exp(Double(candidate.score - best.score))
                return Float(total)
            }
            return candidates[sampleIndex(cumulative: cumulative, draw: Float.random(in: 0 ..< 1))].token
        }

        /// Returns the tokens that `config` lets a response sample, the likeliest first,
        /// with their scores divided by the temperature.
        ///
        /// This gives the result of swift-transformers' temperature, top-k, and top-p steps.
        /// It runs on the CPU, because the top-p step of swift-transformers compares a tensor with a number.
        /// On macOS 27, that comparison can stop the process
        /// for a vocabulary of 131,072 tokens or more.
        static func likelyTokens(
            from scores: [Float],
            among tokens: some Collection<Int>,
            config: GenerationConfig
        ) -> [(token: Int, score: Float)] {
            let temperature = config.temperature > 0 ? config.temperature : 1
            let minimum = config.topK > 0 ? lowestOfHighest(config.topK, from: scores, among: tokens) : -.infinity
            var candidates: [(token: Int, score: Float)] = []
            for token in tokens where scores[token] >= minimum && scores[token] > -.infinity {
                candidates.append((token, scores[token] / temperature))
            }
            candidates.sort { $0.score > $1.score }

            guard let best = candidates.first, (0 ..< 1).contains(config.topP) else { return candidates }
            let weights = candidates.map { exp(Double($0.score - best.score)) }
            let limit = Double(config.topP) * weights.reduce(0, +)
            // The token that takes the sum above the limit stays.
            var sum = 0.0
            let end = weights.firstIndex { weight in
                defer { sum += weight }
                return sum > limit
            }
            return Array(candidates.prefix(end ?? candidates.count))
        }

        /// Returns the lowest of the `count` highest scores of `tokens`,
        /// or negative infinity if there are no more than `count` scores.
        private static func lowestOfHighest(
            _ count: Int,
            from scores: [Float],
            among tokens: some Collection<Int>
        ) -> Float {
            guard count < tokens.count else { return -.infinity }
            var highest: [Float] = []
            var lowest = -Float.infinity
            func keepHighest() {
                guard highest.count >= count else { return }
                highest.sort(by: >)
                highest.removeSubrange(count...)
                lowest = highest[count - 1]
            }
            for token in tokens where scores[token] > lowest {
                highest.append(scores[token])
                // Sorting only a full buffer keeps this close to one pass.
                if highest.count >= 2 * count { keepHighest() }
            }
            keepHighest()
            return lowest
        }

        /// Returns the first index whose cumulative probability is above `draw`, a fraction of the total.
        ///
        /// An index that adds no probability is never the first one above,
        /// so this can't return a token that the scores exclude.
        static func sampleIndex(cumulative: [Float], draw: Float) -> Int {
            guard let total = cumulative.last, total > 0 else { return 0 }
            let target = min(draw * total, total.nextDown)
            var low = 0
            var high = cumulative.count - 1
            while low < high {
                let middle = (low + high) / 2
                if cumulative[middle] > target {
                    high = middle
                } else {
                    low = middle + 1
                }
            }
            return low
        }
    }
#endif  // CoreML
