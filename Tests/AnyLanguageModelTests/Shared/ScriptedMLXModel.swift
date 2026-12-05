#if MLX
    import Foundation
    import MLX
    import MLXLMCommon
    import MLXNN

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
        private var _passes: [Pass] = []

        /// The full prompt of each pass, one token for each UTF-8 byte.
        var prompts: [[Int]] { lock.withLock { _prompts } }
        var passes: [Pass] { lock.withLock { _passes } }

        /// The full prompt of each pass, as text.
        var promptTexts: [String] { prompts.map(scriptedText) }

        func record(prompt: [Int]) {
            lock.withLock { _prompts.append(prompt) }
        }

        func record(_ pass: Pass) {
            lock.withLock { _passes.append(pass) }
        }
    }

    /// Returns an `MLXLanguageModel` that runs a scripted model, needing no download.
    ///
    /// Each generation pass writes the next output, then ends its turn.
    /// The template renders each message as its role, a newline, and its content,
    /// and ends the prompt with `generationPrompt`.
    /// It renders an assistant message's `reasoning_content` in `<think>` tags, as Qwen3's does,
    /// and doesn't render tools.
    ///
    /// - Parameters:
    ///   - rewindLimit: When set, the cache has a convolution layer like LFM2's,
    ///     which can rewind no more than this many tokens.
    func makeScriptedMLXModel(
        outputs: [String],
        generationPrompt: String = "assistant:\n",
        reasoning: ReasoningConfig = QwenReasoningProtocol.qwen3,
        rewindLimit: Int? = nil
    ) -> (model: MLXLanguageModel, log: ScriptedMLXLog) {
        let log = ScriptedMLXLog()
        let context = ModelContext(
            configuration: ModelConfiguration(
                id: "scripted",
                eosTokenIds: [ScriptedTokenizer.endOfTurn],
                toolCallFormat: .json,
                reasoningConfig: reasoning
            ),
            model: ScriptedModel(
                outputs: outputs.map { scriptedTokens($0) + [ScriptedTokenizer.endOfTurn] },
                rewindLimit: rewindLimit,
                log: log
            ),
            processor: ScriptedTemplate(generationPrompt: generationPrompt, log: log),
            tokenizer: ScriptedTokenizer()
        )
        let model = MLXLanguageModel(modelId: "scripted-\(UUID().uuidString)")
        model.insertIntoCache(context)
        return (model, log)
    }

    private func scriptedTokens(_ text: String) -> [Int] { text.utf8.map(Int.init) }

    private func scriptedText(_ tokens: [Int]) -> String {
        String(decoding: tokens.compactMap { UInt8(exactly: $0) }, as: UTF8.self)
    }

    private struct ScriptedTemplate: UserInputProcessor {
        let generationPrompt: String
        let log: ScriptedMLXLog

        func prepare(input: UserInput) throws -> LMInput {
            var tokens: [Int] = []
            for message in DefaultMessageGenerator().generate(from: input) {
                let role = message["role"] as? String ?? ""
                var rendered = "\(role):\n"
                if role == "assistant", let reasoning = message["reasoning_content"] as? String {
                    rendered += "<think>\(reasoning)</think>"
                }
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
            log.record(prompt: tokens)
            return LMInput(tokens: MLXArray(tokens.map(Int32.init)))
        }
    }

    /// One token for each UTF-8 byte.
    private struct ScriptedTokenizer: MLXLMCommon.Tokenizer {
        static let endOfTurn = 256
        static let vocabularySize = 258

        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }
        var eosTokenId: Int? { Self.endOfTurn }

        func encode(text: String, addSpecialTokens: Bool) -> [Int] { scriptedTokens(text) }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { scriptedText(tokenIds) }

        func convertTokenToId(_ token: String) -> Int? {
            token.utf8.count == 1 ? token.utf8.first.map(Int.init) : nil
        }

        func convertIdToToken(_ id: Int) -> String? {
            UInt8(exactly: id).map { String(decoding: [$0], as: UTF8.self) }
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
    private final class ScriptedModel: Module, MLXLMCommon.LanguageModel {
        let outputs: [[Int]]
        let rewindLimit: Int?
        let log: ScriptedMLXLog
        private var pass = -1
        private var index = 0

        init(outputs: [[Int]], rewindLimit: Int?, log: ScriptedMLXLog) {
            self.outputs = outputs
            self.rewindLimit = rewindLimit
            self.log = log
            super.init()
        }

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
            return .tokens(input.text)
        }

        func callAsFunction(_ inputs: MLXArray, cache: [any KVCache]?) -> MLXArray {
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
#endif  // MLX
