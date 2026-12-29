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

        /// A config that samples with the steps under test only.
        private func samplingConfig(topK: Int = 0, topP: Float = 1, temperature: Float = 1) -> GenerationConfig {
            GenerationConfig(maxNewTokens: 1, doSample: true, temperature: temperature, topK: topK, topP: topP)
        }

        @Test("Structured sampling returns an allowed token from a large vocabulary")
        @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
        func structuredSamplingReturnsAllowedToken() {
            var scores = [Float](repeating: -20, count: 262_144)
            scores[100] = 9
            scores[70_000] = 1
            scores[200_000] = 1
            // The prompt's tokens can be ones that the schema doesn't allow.
            CoreMLLanguageModel.penalize([5, 100, 100], in: &scores, by: 1.1)
            let allowed: Set<Int> = [7, 70_000, 200_000, 300_000]
            let config = CoreMLLanguageModel.toStructuredGenerationConfig(GenerationOptions())
            var sampled = Set<Int?>()
            for _ in 0 ..< 64 {
                sampled.insert(CoreMLLanguageModel.chooseToken(from: scores, among: allowed, config: config))
            }
            #expect(sampled == [70_000, 200_000])
        }

        @Test(
            "Top-p keeps the fewest likely tokens whose total probability is above the limit",
            arguments: [(Float(0), 1), (0.4, 1), (0.6, 2), (0.79, 2), (0.9, 3), (0.99, 4), (1, 5)]
        )
        @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
        func topPKeepsFewestLikelyTokens(topP: Float, count: Int) {
            let likely: [(token: Int, probability: Float)] = [
                (200_000, 0.5), (3, 0.3), (140_000, 0.15), (262_143, 0.045), (0, 0.005),
            ]
            var scores = [Float](repeating: -.infinity, count: 262_144)
            for (token, probability) in likely { scores[token] = log(probability) }
            let kept = CoreMLLanguageModel.likelyTokens(
                from: scores,
                among: scores.indices,
                config: samplingConfig(topP: topP)
            )
            #expect(kept.map(\.token) == likely.prefix(count).map(\.token))
        }

        @Test("Sampling draws tokens in proportion to their probability")
        @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
        func samplingFollowsProbability() {
            let scores = [0.1, 0.6, 0.3].map { Float(log($0)) }
            var counts = [0, 0, 0]
            for _ in 0 ..< 6_000 {
                let token = CoreMLLanguageModel.chooseToken(
                    from: scores,
                    among: [0, 1, 2],
                    config: samplingConfig(topP: 0.8)
                )
                counts[token ?? 0] += 1
            }
            // Top-p removes token 0, and the others have a ratio of 2 to 1.
            #expect(counts[0] == 0)
            #expect((3_800 ... 4_200).contains(counts[1]))
        }

        /// A comparison in swift-transformers can stop the process for larger vocabularies.
        @Test(
            "The likely tokens are the ones that swift-transformers keeps",
            arguments: [0, 1, 50, 5_000, 40_000],
            [Float(0), 0.5, 0.95, 1]
        )
        @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
        func likelyTokensMatchSwiftTransformers(topK: Int, topP: Float) async throws {
            let count = 32_000
            // Each score occurs once, so that equal scores can't change which tokens stay.
            let scores = (0 ..< count).map { Float($0) * 12 / Float(count) }.shuffled()
            var steps: [any LogitsProcessor] = [try TemperatureLogitsWarper(temperature: 0.7)]
            if topK > 0 { steps.append(try TopKLogitsWarper(topK: topK)) }
            if topP < 1 { steps.append(try TopPLogitsWarper(topP: topP)) }
            let expected = await LogitsProcessorList(processors: steps)(
                MLTensor(shape: [1, 1], scalars: [Int32(0)]),
                MLTensor(shape: [1, 1, count], scalars: scores)
            ).shapedArray(of: Float.self).scalars
            let expectedTokens = expected.indices.filter { expected[$0].isFinite }

            let kept = CoreMLLanguageModel.likelyTokens(
                from: scores,
                among: scores.indices,
                config: samplingConfig(topK: topK, topP: topP, temperature: 0.7)
            )
            // Float32 sums can move the end of the set by a few tokens in thousands.
            let difference = Set(kept.map(\.token)).symmetricDifference(expectedTokens)
            #expect(difference.count <= expectedTokens.count / 1_000)
            #expect(kept.allSatisfy { abs($0.score - scores[$0.token] / 0.7) < 1e-4 })
        }

        @Test("Top-k keeps the tokens that are as likely as the last one")
        @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
        func topKKeepsEquallyLikelyTokens() {
            let scores: [Float] = [1, 3, 2, 2, 0, .nan, 2, -.infinity]
            let kept = CoreMLLanguageModel.likelyTokens(
                from: scores,
                among: scores.indices,
                config: samplingConfig(topK: 2)
            )
            #expect(Set(kept.map(\.token)) == [1, 2, 3, 6])
        }

        @Test("A greedy structured response takes the likeliest allowed token")
        @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
        func greedyTakesLikeliestAllowedToken() {
            let config = CoreMLLanguageModel.toStructuredGenerationConfig(GenerationOptions(sampling: .greedy))
            var scores: [Float] = [9, 2, 4.2, 4, 4, -1]
            #expect(CoreMLLanguageModel.chooseToken(from: scores, among: [1, 2, 3, 4], config: config) == 2)
            CoreMLLanguageModel.penalize([2, 2, 5], in: &scores, by: 2)
            #expect(scores == [9, 2, 2.1, 4, 4, -2])
            // The first of two equal scores wins.
            #expect(CoreMLLanguageModel.chooseToken(from: scores, among: [1, 2, 3, 4], config: config) == 3)
            #expect(CoreMLLanguageModel.chooseToken(from: scores, among: [6, -1], config: config) == nil)
        }

        @Test("A text response with nucleus sampling draws only likely tokens")
        @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
        func textNucleusSamplingDrawsLikelyTokens() async throws {
            var scores = [Float](repeating: -.infinity, count: 1_000)
            // At a temperature of 0.5, these have probabilities of 0.64, 0.33, and 0.03.
            for (token, probability) in [(900, 0.5), (20, 0.36), (500, 0.11)] {
                scores[token] = Float(log(probability))
            }
            let logits = MLTensor(shape: [1, 1, 1_000], scalars: scores)
            let options = GenerationOptions(
                sampling: .random(probabilityThreshold: 0.9),
                temperature: 0.5,
                maximumResponseTokens: 200
            )
            let tokens = try await CoreMLLanguageModel.generateTokens(
                after: [1],
                config: CoreMLLanguageModel.toGenerationConfig(options),
                endTokens: [],
                using: ScriptedGeneration(),
                model: { _, config in
                    // swift-transformers must not repeat these steps,
                    // because its top-p step can stop the process for a large vocabulary.
                    #expect(config.topP == 1)
                    #expect(config.temperature == 1)
                    return logits
                }
            ).dropFirst()
            #expect(tokens.count == 200)
            #expect(Set(tokens) == [900, 20])
            #expect((100 ... 160).contains(tokens.count { $0 == 900 }))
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
