import Foundation
import Testing

@testable import AnyLanguageModel

#if Llama
    import LlamaSwift

    /// Tests of the sampler chain that `LlamaLanguageModel` builds,
    /// applied to hand-built candidates without a model.
    @Suite("Llama sampler chain")
    struct LlamaSamplerChainTests {
        /// Mirostat v1 keeps the most probable tokens, and the number that it keeps
        /// depends on the vocabulary size that the sampler gets.
        @Test("Mirostat v1 gets the vocabulary size")
        func mirostatV1UsesVocabularySize() throws {
            let vocabularySize: Int32 = 32_000
            let contextSize: UInt32 = 2048
            let options = LlamaLanguageModel.ResolvedGenerationOptions(
                contextSize: contextSize,
                seed: 1,
                temperature: 1,
                repeatPenalty: 1,
                mirostat: .v1(tau: 5, eta: 0.1)
            )

            let chain = try #require(
                LlamaLanguageModel.makeSamplerChain(vocabularySize: vocabularySize, options: options)
            )
            defer { llama_sampler_free(chain) }
            let expected = try #require(llama_sampler_init_mirostat(vocabularySize, 1, 5, 0.1, 100))
            defer { llama_sampler_free(expected) }
            let withContextSize = try #require(llama_sampler_init_mirostat(Int32(contextSize), 1, 5, 0.1, 100))
            defer { llama_sampler_free(withContextSize) }

            let keptCount = candidateCount(after: chain, vocabularySize: vocabularySize)
            #expect(keptCount == candidateCount(after: expected, vocabularySize: vocabularySize))
            #expect(keptCount != candidateCount(after: withContextSize, vocabularySize: vocabularySize))
        }

        /// llama.cpp takes a 32-bit seed, so the chain keeps the low 32 bits
        /// of a sampling mode's 64-bit seed.
        @Test(
            "A sampling seed above UInt32.max keeps its low 32 bits",
            arguments: [
                (
                    GenerationOptions.SamplingMode.random(top: 1000, seed: (1 << 32) + 7),
                    GenerationOptions.SamplingMode.random(top: 1000, seed: 7)
                ),
                (
                    GenerationOptions.SamplingMode.random(probabilityThreshold: 1, seed: (1 << 32) + 7),
                    GenerationOptions.SamplingMode.random(probabilityThreshold: 1, seed: 7)
                ),
            ]
        )
        func largeSamplingSeedKeepsLow32Bits(
            sampling: GenerationOptions.SamplingMode,
            truncated: GenerationOptions.SamplingMode
        ) throws {
            let vocabularySize: Int32 = 1000
            func draws(_ sampling: GenerationOptions.SamplingMode) throws -> [llama_token] {
                let options = LlamaLanguageModel.ResolvedGenerationOptions(
                    seed: 1,
                    temperature: 1,
                    repeatPenalty: 1,
                    sampling: sampling
                )
                let chain = try #require(
                    LlamaLanguageModel.makeSamplerChain(vocabularySize: vocabularySize, options: options)
                )
                defer { llama_sampler_free(chain) }
                return (0 ..< 8).map { _ in selectedToken(after: chain, vocabularySize: vocabularySize) }
            }

            #expect(try draws(sampling) == draws(truncated))
        }

        /// Applies a sampler to candidates with equal logits
        /// and returns the token that it selects.
        private func selectedToken(
            after sampler: UnsafeMutablePointer<llama_sampler>,
            vocabularySize: Int32
        ) -> llama_token {
            var candidates = (0 ..< vocabularySize).map { id in
                llama_token_data(id: id, logit: 0, p: 0)
            }
            return candidates.withUnsafeMutableBufferPointer { buffer in
                var array = llama_token_data_array(
                    data: buffer.baseAddress,
                    size: buffer.count,
                    selected: -1,
                    sorted: false
                )
                llama_sampler_apply(sampler, &array)
                return array.data[Int(array.selected)].id
            }
        }

        /// Applies a sampler to Zipf-distributed candidates
        /// and returns the number of candidates that it keeps.
        private func candidateCount(after sampler: UnsafeMutablePointer<llama_sampler>, vocabularySize: Int32) -> Int {
            var candidates = (0 ..< vocabularySize).map { id in
                llama_token_data(id: id, logit: -1.1 * logf(Float(id + 1)), p: 0)
            }
            return candidates.withUnsafeMutableBufferPointer { buffer in
                var array = llama_token_data_array(
                    data: buffer.baseAddress,
                    size: buffer.count,
                    selected: -1,
                    sorted: false
                )
                llama_sampler_apply(sampler, &array)
                return array.size
            }
        }
    }
#endif
