import Foundation
import Testing

@testable import AnyLanguageModel

#if Llama
    import LlamaSwift

    /// Tests which control tokens a request shows,
    /// and which end a response, with a small vocabulary that marks tool-call markup as control tokens.
    @Suite("LlamaLanguageModel control pieces")
    struct LlamaControlPieceTests {
        private static let controlPieces = [
            "<tool_call>", "</tool_call>", "<function", "</function>", "<param", "</param>", "<|im_end|>", "<turn|>",
        ]

        @Test func requestWithoutToolsDropsControlTokens() throws {
            #expect(try renderedPieces { $0.tokenToBytes(vocab: $1, token: $2) } == ["hello"])
        }

        @Test(arguments: [
            (LlamaToolCallFormat.hermesJSON, ["<tool_call>", "</tool_call>", "hello"]),
            (.qwenXML, ["<tool_call>", "</tool_call>", "hello"]),
            (.gemma, ["hello"]),
            (.functionXML, ["<function", "</function>", "<param", "</param>", "hello"]),
        ])
        func requestWithToolsKeepsOnlyItsFormatsMarkup(format: LlamaToolCallFormat, expected: [String]) throws {
            let pieces = try renderedPieces {
                $0.tokenToBytes(vocab: $1, token: $2, controlPieces: format.controlPieces)
            }
            #expect(pieces == expected)
        }

        /// Gemma 4 ends its turns with `<turn|>`, which isn't the end token of the vocabulary.
        @Test func everyTokenThatEndsATurnEndsAResponse() throws {
            try withVocabulary { _, vocab in
                let tokens = LlamaLanguageModel.endOfGenerationTokens(in: vocab)
                let texts = tokens.map { String(cString: llama_vocab_get_text(vocab, llama_token($0))) }
                #expect(Set(texts) == ["</s>", "<|im_end|>", "<turn|>"])
            }
        }

        /// Renders every control token and one normal token.
        private func renderedPieces(
            _ render: (LlamaLanguageModel, OpaquePointer, llama_token) -> [UInt8]?
        ) throws -> [String] {
            try withVocabulary { model, vocab in
                (3 ..< llama_vocab_n_tokens(vocab)).compactMap { token in
                    render(model, vocab, token).map { String(decoding: $0, as: UTF8.self) }
                }
            }
        }

        private func withVocabulary<Result>(
            _ body: (LlamaLanguageModel, OpaquePointer) throws -> Result
        ) throws -> Result {
            let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).gguf")
            defer { try? FileManager.default.removeItem(at: url) }
            try writeVocabulary(to: url)

            var params = llama_model_default_params()
            params.vocab_only = true
            params.n_gpu_layers = 0
            let vocabularyModel = try #require(llama_model_load_from_file(url.path, params))
            defer { llama_model_free(vocabularyModel) }
            let vocab = try #require(llama_model_get_vocab(vocabularyModel))

            return try body(LlamaLanguageModel(modelPath: url.path), vocab)
        }

        private func writeVocabulary(to url: URL) throws {
            // A SentencePiece vocabulary starts with the unknown, start, and end tokens.
            let tokens = ["<unk>", "<s>", "</s>"] + Self.controlPieces + ["hello"]
            let control = Int32(LLAMA_TOKEN_TYPE_CONTROL.rawValue)
            let types =
                [Int32(LLAMA_TOKEN_TYPE_UNKNOWN.rawValue), control, control]
                + Self.controlPieces.map { _ in control }
                + [Int32(LLAMA_TOKEN_TYPE_NORMAL.rawValue)]
            let scores = [Float](repeating: 0, count: tokens.count)

            let file = try #require(gguf_init_empty())
            defer { gguf_free(file) }
            gguf_set_val_str(file, "general.architecture", "llama")
            gguf_set_val_str(file, "tokenizer.ggml.model", "llama")
            let strings = tokens.map { UnsafePointer(strdup($0)) }
            defer { strings.forEach { free(UnsafeMutablePointer(mutating: $0)) } }
            var pointers = strings
            gguf_set_arr_str(file, "tokenizer.ggml.tokens", &pointers, tokens.count)
            gguf_set_arr_data(file, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types, types.count)
            gguf_set_arr_data(file, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores, scores.count)
            try #require(gguf_write_to_file(file, url.path, true))
        }
    }
#endif
