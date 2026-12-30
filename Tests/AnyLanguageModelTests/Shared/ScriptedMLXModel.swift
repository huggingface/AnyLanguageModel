#if MLX
    import Foundation
    import MLX
    import MLXLMCommon
    import MLXNN
    import MLXVLM

    @testable import AnyLanguageModel

    /// What a scripted MLX model saw: the prompt and the cache for each generation pass.
    final class ScriptedMLXLog: @unchecked Sendable {
        struct Pass: Equatable {
            /// The number of tokens in the cache when the pass began.
            var cachedTokenCount: Int
            /// The number of prompt tokens the pass evaluated.
            var inputTokenCount: Int
        }

        private let lock = NSLock()
        private var _prompts: [[Int]] = []
        private var _templateVariables: [[String: any Sendable]] = []
        private var _imageCounts: [Int] = []
        private var _passes: [Pass] = []
        private var _evaluationCount = 0

        /// The full prompt of each pass, one token for each UTF-8 byte.
        var prompts: [[Int]] { lock.withLock { _prompts } }
        /// The additional variables that the chat template got for each pass.
        var templateVariables: [[String: any Sendable]] { lock.withLock { _templateVariables } }
        /// The number of images in the prompt of each pass.
        var imageCounts: [Int] { lock.withLock { _imageCounts } }
        var passes: [Pass] { lock.withLock { _passes } }

        /// The number of times the model ran, for a prompt or for one token.
        var evaluationCount: Int { lock.withLock { _evaluationCount } }

        /// The full prompt of each pass, as text.
        var promptTexts: [String] { prompts.map(scriptedText) }

        func record(prompt: [Int], templateVariables: [String: any Sendable], imageCount: Int) {
            lock.withLock {
                _prompts.append(prompt)
                _templateVariables.append(templateVariables)
                _imageCounts.append(imageCount)
            }
        }

        func record(_ pass: Pass) {
            lock.withLock { _passes.append(pass) }
        }

        func recordEvaluation() {
            lock.withLock { _evaluationCount += 1 }
        }
    }

    /// Stops a scripted MLX model in the middle of its first generation pass.
    ///
    /// Pass it to `makeScriptedMLXModel`.
    /// The tokens that came before the pause reach the response.
    final class ScriptedMLXPause: Sendable {
        private let semaphore = DispatchSemaphore(value: 0)
        /// Whether the model paused, or the request ended first.
        private let (reached, reachedContinuation) = AsyncStream<Bool>.makeStream()

        struct RequestEndedError: Error {
            let result: String
        }

        /// Waits until the model pauses.
        ///
        /// Pass the request if the test has it, so that the test can't wait forever.
        func waitUntilReached() async {
            for await _ in reached { break }
        }

        /// Waits until the model pauses, and throws if the request ends before that.
        func waitUntilReached(by request: Task<Void, any Error>) async throws {
            let watcher = Task { [reachedContinuation] in
                _ = await request.result
                reachedContinuation.yield(false)
            }
            defer { watcher.cancel() }
            for await isPaused in reached {
                guard isPaused else { throw RequestEndedError(result: "\(await request.result)") }
                return
            }
        }

        /// Lets the model go on.
        func resume() { semaphore.signal() }

        fileprivate func pause() {
            reachedContinuation.yield(true)
            semaphore.wait()
        }
    }

    /// Returns an `MLXLanguageModel` that runs a scripted model, needing no download.
    ///
    /// Each generation pass writes the next output, then ends its turn.
    /// The template renders each message as its role, a newline, and its content,
    /// and ends the prompt with `generationPrompt`.
    /// It renders a tool call as its name in `<tool_call>` tags, and doesn't render tools.
    ///
    /// - Parameters:
    ///   - rewindLimit: When set, the cache has a convolution layer like LFM2's,
    ///     which can rewind no more than this many tokens.
    ///   - replacing: When set, the scripted model takes the place of the one that this model runs.
    ///     A request that already runs keeps its own.
    ///   - pause: When set, stops the model in its first pass.
    ///   - prefillPause: When set, stops the model before its first pass evaluates the prompt.
    ///   - seesImages: Whether the scripted model is a vision model, whose template loads each image.
    ///   - turnEnd: When set, a token that ends the model's turns instead of its end token,
    ///     and that its configuration doesn't name.
    ///   - onDeinit: Runs when nothing uses the scripted model any longer.
    func makeScriptedMLXModel(
        outputs: [String],
        generationPrompt: String = "assistant:\n",
        reasoning: ReasoningConfig = QwenReasoningProtocol.qwen3,
        rewindLimit: Int? = nil,
        replacing replaced: MLXLanguageModel? = nil,
        pause: ScriptedMLXPause? = nil,
        prefillPause: ScriptedMLXPause? = nil,
        seesImages: Bool = false,
        turnEnd: ScriptedTurnEnd? = nil,
        onDeinit: @escaping @Sendable () -> Void = {}
    ) -> (model: MLXLanguageModel, log: ScriptedMLXLog) {
        let log = ScriptedMLXLog()
        let end = turnEnd == nil ? ScriptedTokenizer.endOfTurn : ScriptedTokenizer.turnEnd
        let context = ModelContext(
            configuration: ModelConfiguration(
                id: "scripted",
                eosTokenIds: [ScriptedTokenizer.endOfTurn],
                toolCallFormat: .json,
                reasoningConfig: reasoning
            ),
            model: (seesImages ? ScriptedVisionModel.self : ScriptedModel.self).init(
                outputs: outputs.map { scriptedTokens($0) + [end] },
                rewindLimit: rewindLimit,
                log: log,
                pause: pause,
                prefillPause: prefillPause,
                onDeinit: onDeinit
            ),
            processor: ScriptedTemplate(generationPrompt: generationPrompt, seesImages: seesImages, log: log),
            tokenizer: ScriptedTokenizer(turnEnd: turnEnd)
        )
        let model = replaced ?? MLXLanguageModel(modelId: "scripted-\(UUID().uuidString)", memoryManager: .shared)
        model.insertIntoCache(context)
        return (model, log)
    }

    /// A token that ends the turns of a scripted MLX model, but isn't in its configuration.
    struct ScriptedTurnEnd {
        var text: String
        /// Whether the token is a control token, which decoded text can leave out.
        var isControl = true
    }

    private func scriptedTokens(_ text: String) -> [Int] { text.utf8.map(Int.init) }

    private func scriptedText(_ tokens: [Int]) -> String {
        String(decoding: tokens.compactMap { UInt8(exactly: $0) }, as: UTF8.self)
    }

    private struct ScriptedTemplate: UserInputProcessor {
        let generationPrompt: String
        let seesImages: Bool
        let log: ScriptedMLXLog

        func prepare(input: UserInput) throws -> LMInput {
            if seesImages { for image in input.images { _ = try image.asCIImage() } }
            var tokens: [Int] = []
            for message in DefaultMessageGenerator().generate(from: input) {
                let role = message["role"] as? String ?? ""
                var rendered = "\(role):\n"
                rendered += message["content"] as? String ?? ""
                for call in message["tool_calls"] as? [[String: any Sendable]] ?? [] {
                    let function = call["function"] as? [String: any Sendable] ?? [:]
                    rendered += "<tool_call>\(function["name"] as? String ?? "")</tool_call>"
                }
                tokens += scriptedTokens(rendered)
                if role == "assistant" { tokens.append(ScriptedTokenizer.endOfTurn) }
                tokens += scriptedTokens("\n")
            }
            tokens += scriptedTokens(generationPrompt)
            log.record(
                prompt: tokens,
                templateVariables: input.additionalContext ?? [:],
                imageCount: input.images.count
            )
            return LMInput(tokens: MLXArray(tokens.map(Int32.init)))
        }
    }

    /// One token for each UTF-8 byte.
    private struct ScriptedTokenizer: MLXLMCommon.Tokenizer {
        static let endOfTurn = 256
        static let endOfTurnText = "<end>"
        static let turnEnd = 257
        static let vocabularySize = 258

        var turnEnd: ScriptedTurnEnd?

        var bosToken: String? { nil }
        var eosToken: String? { Self.endOfTurnText }
        var unknownToken: String? { nil }
        var eosTokenId: Int? { Self.endOfTurn }

        func encode(text: String, addSpecialTokens: Bool) -> [Int] { scriptedTokens(text) }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
            guard let turnEnd, !(skipSpecialTokens && turnEnd.isControl) else { return scriptedText(tokenIds) }
            return tokenIds.split(separator: Self.turnEnd, omittingEmptySubsequences: false)
                .map { scriptedText(Array($0)) }
                .joined(separator: turnEnd.text)
        }

        func convertTokenToId(_ token: String) -> Int? {
            if token == Self.endOfTurnText { return Self.endOfTurn }
            if token == turnEnd?.text { return Self.turnEnd }
            return token.utf8.count == 1 ? token.utf8.first.map(Int.init) : nil
        }

        func convertIdToToken(_ id: Int) -> String? {
            if id == Self.turnEnd { return turnEnd?.text }
            return UInt8(exactly: id).map { String(decoding: [$0], as: UTF8.self) }
        }

        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            throw TokenizerError.missingChatTemplate
        }
    }

    /// Writes one scripted output for each generation pass.
    private class ScriptedModel: Module, MLXLMCommon.LanguageModel {
        let outputs: [[Int]]
        let rewindLimit: Int?
        let log: ScriptedMLXLog
        let pause: ScriptedMLXPause?
        let prefillPause: ScriptedMLXPause?
        let onDeinit: @Sendable () -> Void
        private var pass = -1
        private var index = 0

        required init(
            outputs: [[Int]],
            rewindLimit: Int?,
            log: ScriptedMLXLog,
            pause: ScriptedMLXPause?,
            prefillPause: ScriptedMLXPause?,
            onDeinit: @escaping @Sendable () -> Void
        ) {
            self.outputs = outputs
            self.rewindLimit = rewindLimit
            self.log = log
            self.pause = pause
            self.prefillPause = prefillPause
            self.onDeinit = onDeinit
            super.init()
        }

        deinit { onDeinit() }

        func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
            guard let rewindLimit else { return [KVCacheSimple()] }
            return [KVCacheSimple(), RewindableConvolutionCache(stateLength: 1, rollbackCapacity: rewindLimit)]
        }

        func prepare(
            _ input: LMInput,
            cache: [any KVCache],
            state: LMOutput.State?,
            prefill: PrefillParameters
        ) throws -> PrepareResult {
            log.record(
                .init(cachedTokenCount: cache.first?.offset ?? 0, inputTokenCount: input.text.tokens.size)
            )
            pass += 1
            index = 0
            if pass == 0 { prefillPause?.pause() }
            return .tokens(input.text)
        }

        func callAsFunction(_ inputs: MLXArray, cache: [any KVCache]?) -> MLXArray {
            // The first tokens are evaluated before the response's stream starts.
            if pass == 0, index == 4 { pause?.pause() }
            log.recordEvaluation()
            let length = inputs.size
            for layer in cache ?? [] {
                if let convolution = layer as? RewindableConvolutionCache {
                    let state = MLXArray.zeros([1, 1, 1])
                    convolution.record(input: MLXArray.zeros([1, length, 1]), initialState: state, currentState: state)
                } else {
                    let entries = MLXArray.zeros([1, 1, length, 1])
                    _ = layer.update(keys: entries, values: entries)
                }
            }
            let output = outputs[min(pass, outputs.count - 1)]
            let token = output[min(index, output.count - 1)]
            index += 1
            let vocabularySize = ScriptedTokenizer.vocabularySize
            var logits = [Float](repeating: -100, count: length * vocabularySize)
            for position in 0 ..< length { logits[position * vocabularySize + token] = 100 }
            return MLXArray(logits, [1, length, vocabularySize])
        }
    }

    private final class ScriptedVisionModel: ScriptedModel, VLMModel {
        var loraLayers: [Module] { [] }
    }
#endif  // MLX
