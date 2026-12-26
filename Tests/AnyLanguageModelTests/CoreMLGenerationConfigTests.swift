import Foundation
import Testing

@testable import AnyLanguageModel

#if CoreML
    import CoreML
    import Generation

    /// Tests of the limits that `CoreMLLanguageModel` gives swift-transformers, without a model.
    @Suite("Core ML generation config")
    struct CoreMLGenerationConfigTests {
        @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
        private struct ScriptedGeneration: Generation {}

        /// Runs swift-transformers' generation loop with a model that writes `output`, then token 0.
        @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
        private func generate(_ output: [Int], after prompt: [Int], config: GenerationConfig) async -> [Int] {
            let tokens = await ScriptedGeneration().generate(config: config, tokens: prompt) { tokens, _ in
                let position = tokens.shape[1] - prompt.count
                var scores = [Float](repeating: 0, count: 8)
                scores[position < output.count ? output[position] : 0] = 1
                return MLTensor(shape: [1, 1, 8], scalars: scores)
            }
            return Array(tokens.dropFirst(prompt.count))
        }

        @Test("A prompt of more than 20 tokens gets a response that stops at the end token")
        @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
        func longPromptGetsResponse() async throws {
            let prompt = [Int](repeating: 7, count: 30)
            var config = GenerationConfig(maxNewTokens: 100)
            config.eosTokenId = 0
            config = try CoreMLLanguageModel.limited(
                config,
                promptTokenCount: prompt.count,
                maxContextLength: 128
            )
            #expect(await generate([1, 2, 3], after: prompt, config: config) == [1, 2, 3])
        }

        @Test("The response stops at the token limit")
        @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
        func responseStopsAtTokenLimit() async throws {
            let prompt = [Int](repeating: 7, count: 30)
            let config = try CoreMLLanguageModel.limited(
                GenerationConfig(maxNewTokens: 2),
                promptTokenCount: prompt.count,
                maxContextLength: 128
            )
            #expect(await generate([1, 2, 3], after: prompt, config: config) == [1, 2])
        }

        @Test("The prompt and the response stay within the context", arguments: [100, Int.max])
        @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
        func limitsStayWithinContext(maxNewTokens: Int) throws {
            let config = try CoreMLLanguageModel.limited(
                GenerationConfig(maxNewTokens: maxNewTokens),
                promptTokenCount: 120,
                maxContextLength: 128
            )
            #expect(config.maxNewTokens == 8)
            #expect(config.maxLength == 128)
        }

        @Test("A prompt that fills the context throws", arguments: [128, 130])
        @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
        func promptThatFillsContextThrows(promptTokenCount: Int) throws {
            let error = try #require(throws: LanguageModelSession.GenerationError.self) {
                try CoreMLLanguageModel.limited(
                    GenerationConfig(maxNewTokens: 8),
                    promptTokenCount: promptTokenCount,
                    maxContextLength: 128
                )
            }
            guard case .exceededContextWindowSize = error else {
                Issue.record("Unexpected error: \(error)")
                return
            }
        }
    }
#endif  // CoreML
