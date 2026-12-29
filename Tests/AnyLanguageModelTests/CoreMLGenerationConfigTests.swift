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

        /// Runs swift-transformers' generation with a model that writes `output`, then token 0.
        @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
        private func generate(
            _ output: [Int],
            after prompt: [Int],
            maxNewTokens: Int = 100,
            endTokens: Set<Int> = [0],
            onTokens: ([Int]) -> Void = { _ in }
        ) async throws -> [Int] {
            let config = try CoreMLLanguageModel.limited(
                GenerationConfig(maxNewTokens: maxNewTokens),
                promptTokenCount: prompt.count,
                maxContextLength: 128
            )
            let tokens = try await CoreMLLanguageModel.generateTokens(
                after: prompt,
                config: config,
                endTokens: endTokens,
                using: ScriptedGeneration(),
                model: { tokens, _ in
                    let position = tokens.shape[1] - prompt.count
                    var scores = [Float](repeating: 0, count: 8)
                    scores[position < output.count ? output[position] : 0] = 1
                    return MLTensor(shape: [1, 1, 8], scalars: scores)
                },
                onTokens: onTokens
            )
            return Array(tokens.dropFirst(prompt.count))
        }

        private let longPrompt = [Int](repeating: 7, count: 30)

        @Test("A prompt of more than 20 tokens gets a response that stops at an end token", arguments: [0, 4])
        @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
        func longPromptGetsResponse(endToken: Int) async throws {
            let response = try await generate([1, 2, 3, endToken, 5], after: longPrompt, endTokens: [0, 4])
            #expect(response == [1, 2, 3])
        }

        @Test("The response stops at the token limit")
        @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
        func responseStopsAtTokenLimit() async throws {
            #expect(try await generate([1, 2, 3], after: longPrompt, maxNewTokens: 2) == [1, 2])
        }

        @Test("A cancelled response stops before the next token", arguments: [100, 1])
        @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
        func cancellationStopsGeneration(maxNewTokens: Int) async throws {
            let generatedCount = Locked(0)
            let task = Task {
                try await generate([1, 2, 3], after: longPrompt, maxNewTokens: maxNewTokens) { _ in
                    generatedCount.withLock { $0 += 1 }
                    withUnsafeCurrentTask { $0?.cancel() }
                }
            }
            await #expect(throws: CancellationError.self) { try await task.value }
            #expect(generatedCount.withLock { $0 } == 1)
        }

        @Test("A temperature turns on sampling, unless the sampling mode is greedy")
        @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
        func temperatureTurnsOnSampling() {
            func samples(_ options: GenerationOptions) -> Bool {
                CoreMLLanguageModel.toGenerationConfig(options).doSample
            }
            #expect(samples(GenerationOptions(temperature: 0.7)))
            #expect(!samples(GenerationOptions(temperature: 0)))
            #expect(!samples(GenerationOptions()))
            #expect(!samples(GenerationOptions(sampling: .greedy, temperature: 0.7)))
        }

        @Test("A structured response samples, unless the temperature is 0 or the sampling mode is greedy")
        @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
        func structuredResponseSamplesWithoutATemperature() {
            func samples(_ options: GenerationOptions) -> Bool {
                CoreMLLanguageModel.toStructuredGenerationConfig(options).doSample
            }
            #expect(samples(GenerationOptions()))
            #expect(samples(GenerationOptions(temperature: 0.7)))
            #expect(!samples(GenerationOptions(temperature: 0)))
            #expect(!samples(GenerationOptions(sampling: .greedy, temperature: 0.7)))
            // As in a text response, a random sampling mode still samples.
            #expect(samples(GenerationOptions(sampling: .random(top: 5), temperature: 0)))
        }

        #if !((os(macOS) || targetEnvironment(macCatalyst)) && arch(x86_64))
            /// Many likely tokens make a Float16 sum of probabilities stop far below 1,
            /// and swift-transformers samples token 0 when its random number is above the sum.
            @Test("Float16 scores don't sample a token that has no probability")
            @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
            func float16ScoresSampleLikelyTokens() async throws {
                var scores = [Float16](repeating: 1, count: 30_000)
                scores[0] = -100
                let logits = MLTensor(MLShapedArray(scalars: scores, shape: [1, 1, 30_000]))
                var config = GenerationConfig(maxNewTokens: 30, doSample: true)
                config.topK = 0
                let tokens = try await CoreMLLanguageModel.generateTokens(
                    after: [1],
                    config: config,
                    endTokens: [],
                    using: ScriptedGeneration(),
                    model: { _, _ in logits }
                )
                #expect(tokens.count == 31)
                #expect(!tokens.contains(0))
                // A Float16 sum stops growing early, and then no later token can be sampled.
                #expect(tokens.contains { $0 > 15_000 })
            }
        #endif

        @Test("Structured sampling returns an allowed token from a large vocabulary")
        @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
        func structuredSamplingReturnsAllowedToken() async {
            var scores = [Float](repeating: -.infinity, count: 100_000)
            scores[70_000] = 1
            scores[90_000] = 1
            var sampled = Set<Int>()
            for _ in 0 ..< 64 {
                sampled.insert(
                    await CoreMLLanguageModel.sampleToken(from: MLTensor(shape: [1, 1, 100_000], scalars: scores))
                )
            }
            #expect(sampled == [70_000, 90_000])
        }

        @Test(
            "A draw never selects a token without probability",
            arguments: [(Float(0), 2), (0.49, 2), (0.5, 4), (Float(1).nextDown, 4)]
        )
        @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
        func drawSelectsLikelyToken(draw: Float, expected: Int) {
            #expect(CoreMLLanguageModel.sampleIndex(cumulative: [0, 0, 0.5, 0.5, 1, 1], draw: draw) == expected)
        }

        @Test("A chat model's turn token ends a response")
        @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
        func turnTokensEndResponse() {
            let phi3 = ["<|endoftext|>": 1, "<|end|>": 2]
            #expect(CoreMLLanguageModel.endTokens(eosTokenId: 1) { phi3[$0] } == [1, 2])
            let gptOSS = ["<|return|>": 1, "<|end|>": 2]
            #expect(CoreMLLanguageModel.endTokens(eosTokenId: 1) { gptOSS[$0] } == [1])
            #expect(CoreMLLanguageModel.endTokens(eosTokenId: nil) { _ in nil } == [])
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
