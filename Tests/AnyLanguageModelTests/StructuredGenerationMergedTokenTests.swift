import Foundation
import Testing

@testable import AnyLanguageModel

/// Real vocabularies join the end of a value to the structure after it.
struct StructuredGenerationMergedTokenTests {
    private static let bare = ["\"", ",", "}", "]", ":", "{", "[", "a", "b", ".", "1", "2"]

    private struct Run {
        var output: String
        /// The text of the tokens that the model decoded.
        var decoded: String
    }

    /// Generates JSON with a vocabulary of `bare` and `merged` tokens, sampling the tokens
    /// whose text is in `samples`, in order.
    private func generate(
        _ root: GenerationSchema.Node,
        merged: [String],
        samples: [String],
        budget: Int = 200
    ) async throws -> Run {
        let texts = Self.bare + merged
        let backend = MockTokenBackend(
            tokenToText: Dictionary(uniqueKeysWithValues: texts.enumerated().map { ($0.offset, $0.element) }),
            textToTokens: [
                ",\"b\":": [1, 0, 8, 0, 4],
                "\"a\":": [0, 7, 0, 4],
                "\"b\":": [0, 8, 0, 4],
            ],
            eosToken: 1000,
            endTokens: [],
            maximumTokens: budget,
            samplingQueue: try samples.map { try #require(texts.firstIndex(of: $0)) }
        )
        var generator = try ConstrainedJSONGenerator(
            backend: backend,
            schema: GenerationSchema(root: root, defs: [:])
        )
        let output = try await generator.generate()
        return Run(output: output, decoded: backend.capture.decodedText)
    }

    private var string: GenerationSchema.Node { .string(.init(description: nil, pattern: nil, enumChoices: nil)) }
    private var integer: GenerationSchema.Node {
        .number(.integer(description: nil, bounds: Bounds(minimum: nil, maximum: nil)!))
    }

    private func array(
        of items: GenerationSchema.Node,
        minItems: Int? = nil,
        maxItems: Int? = nil
    ) -> GenerationSchema.Node {
        .array(.init(description: nil, items: items, minItems: minItems, maxItems: maxItems))
    }

    private func object(_ properties: [String: GenerationSchema.Node]) -> GenerationSchema.Node {
        .object(.init(description: nil, properties: properties, required: Set(properties.keys)))
    }

    // MARK: - Classification

    @Test(
        arguments: [
            ("\",", nil, "\","),
            ("\"}\n", nil, "\"}"),
            ("\" ]", nil, "\"]"),
            (".\"", ".", "\""),
            (".\",\"", ".", "\",\""),
            ("\\\"\"", "\\\"", "\""),
            ("\\\\\",", "\\\\", "\","),
        ] as [(String, String?, String)]
    )
    func stringEndsKeepTheContentBeforeTheQuotationMark(text: String, content: String?, structure: String) throws {
        let texts = Self.bare + ["\\\"", "\\\\", text]
        let backend = backend(texts)
        let end = try #require(StructuredGenerationTokenSets(backend: backend).stringEnds[texts.count - 1])
        #expect(end.content.map { texts[$0] } == content)
        #expect(end.structure == structure)
    }

    /// `é"` has no token for its content, so the model couldn't see the text that the JSON has.
    @Test(arguments: ["\"a", "\\\"", "\\\",", ",", "é\""])
    func otherTokensDoNotEndAString(text: String) {
        let texts = Self.bare + ["\\", text]
        let sets = StructuredGenerationTokenSets(backend: backend(texts))
        #expect(sets.stringEnds.keys.sorted() == [0])
    }

    @Test func numbersEndOnStructureOrWhitespace() {
        let texts = Self.bare + [",\"", "},", "]\n", " a", "\n", "a,", "-1"]
        let sets = StructuredGenerationTokenSets(backend: backend(texts))
        #expect(sets.numberEnds == [1, 2, 3, 12, 13, 14, 15, 16])
    }

    /// Some decoders drop the leading space of a token that they decode alone,
    /// so `▁.` and `.` have the same text until they follow another token.
    @Test func contentTokenIsTheOneThatTheModelWouldSeeInTheString() throws {
        let pieces = Self.bare.map { $0 == "." ? "▁." : $0 } + [".", ".\"", "▁.\""]
        var backend = backend(pieces.map { $0.replacingOccurrences(of: "▁", with: "") })
        backend.decodeTogether = { tokens in
            let text = tokens.map { pieces[$0] }.joined().replacingOccurrences(of: "▁", with: " ")
            return text.hasPrefix(" ") ? String(text.dropFirst()) : text
        }
        let ends = StructuredGenerationTokenSets(backend: backend).stringEnds
        #expect(ends[13]?.content == 12)
        #expect(ends[14]?.content == 9)
    }

    /// Gemma and Llama 2 have a token for each byte before the normal tokens of the same characters.
    @Test func contentTokenIsNotAByteToken() async throws {
        let texts = [".", "\"", ",", "}", "]", ":", "a", ".", ".\""]
        var vocabulary = backend(texts)
        vocabulary.byteTokens = [0]
        vocabulary.textToTokens = [".": [7]]
        vocabulary.samplingQueue = [6, 8]
        #expect(StructuredGenerationTokenSets(backend: vocabulary).stringEnds[8]?.content == 7)

        var generator = try ConstrainedJSONGenerator(
            backend: vocabulary,
            schema: GenerationSchema(root: string, defs: [:])
        )
        #expect(try await generator.generate() == "\"a.\"")
        #expect(vocabulary.capture.tokens == [1, 6, 7, 1])
    }

    /// The model spells `é` with two byte tokens in a choice, and it can still sample a byte token in a free string.
    @Test func byteTokensStillWriteText() async throws {
        let texts = ["\"", ",", "}", "]", ":", "\u{FFFD}", "\u{FFFD}", "~"]
        var vocabulary = backend(texts)
        vocabulary.byteTokens = [5, 6, 7]
        vocabulary.textToTokens = ["é": [5, 6]]
        let choice = GenerationSchema.Node.string(.init(description: nil, pattern: nil, enumChoices: ["é"]))
        var generator = try ConstrainedJSONGenerator(
            backend: vocabulary,
            schema: GenerationSchema(root: choice, defs: [:])
        )
        #expect(try await generator.generate() == "\"é\"")

        vocabulary.samplingQueue = [7, 0]
        generator = try ConstrainedJSONGenerator(backend: vocabulary, schema: GenerationSchema(root: string, defs: [:]))
        #expect(try await generator.generate() == "\"~\"")
    }

    @Test(arguments: [
        ("<0x2E>", true), ("<0xff>", true), ("<0x+1>", false), ("<0xZZ>", false), ("<0x2E", false), (".", false),
    ])
    func bytePiecesHaveTwoHexadecimalDigits(piece: String, isByte: Bool) {
        #expect(MockTokenBackend.isBytePiece(piece) == isByte)
    }

    /// Llama 2 writes each quotation mark as `▁"`, so the space of `▁",` isn't content, but the one of `▁("` is.
    @Test func spaceThatEveryQuotationMarkHasIsNotContent() throws {
        let texts = [" \"", " \",", " (\"", " ", " ("]
        var spaced = backend(texts)
        spaced.textToTokens = ["\"": [0]]
        let ends = StructuredGenerationTokenSets(backend: spaced).stringEnds
        #expect(try #require(ends[1]).content == nil)
        #expect(ends[2]?.content == 4)

        // Without that space on the mark, it's the end of the content.
        let bare = StructuredGenerationTokenSets(backend: backend(texts + ["\""])).stringEnds
        #expect(bare[1]?.content == 3)
    }

    @Test(arguments: ["—", "…", "’", "“", "°", "€", "。", "。”", "\u{94D}"])
    func stringHasPunctuationAndSymbols(text: String) async throws {
        let samples = text.contains("”") ? ["a", "“", "b", text, "\""] : ["a", text, "b", "\""]
        let run = try await generate(string, merged: Array(Set(["“", text])), samples: samples)
        #expect(run.output == "\"" + samples.dropLast().joined() + "\"")
        #expect(run.decoded == run.output)
    }

    /// Small models write `”` to end a string that starts with `"`, and the text then runs on.
    @Test(arguments: [
        ["a", "”"], ["a", ".”"], ["a", "”\""], ["“", "a", "”", "”"], ["”", "a", "”", "”"], ["1", "a", "”"],
    ])
    func quotationEndsOnlyAfterItStarts(samples: [String]) async throws {
        await #expect(throws: ConstrainedGenerationError.self) {
            try await generate(string, merged: ["“", "”", ".”", "”\""], samples: samples + ["\""])
        }
    }

    @Test(arguments: [["“", "a", "”"], ["a", "„", "b", "“"], ["“a", ".”"], ["“", "“", "a", "”", "”"], ["“a”"]])
    func quotationsAreStringContent(samples: [String]) async throws {
        let run = try await generate(string, merged: ["“", "”", "„", "“a", ".”", "“a”"], samples: samples + ["\""])
        #expect(run.output == "\"" + samples.joined() + "\"")
    }

    /// Swedish and Finnish quotations start with `”` too.
    @Test(arguments: [
        ["”", "a", "”"], ["a", " ", "”", "b", "”"], ["a", " ”", "b", ".”"], ["a", "\\n", "”", "b", "”"],
        ["”", "a", "”", " ", "”", "b", "”"],
    ])
    func quotationStartsWithItsClosingMark(samples: [String]) async throws {
        let run = try await generate(string, merged: ["”", " ", " ”", ".”", "\\n"], samples: samples + ["\""])
        #expect(run.output == "\"" + samples.joined() + "\"")
    }

    /// Llama 2 has a token for `▁”`, whose space its decoder drops.
    @Test func quotationMarkKeepsItsSpace() {
        let pieces = Self.bare + ["▁”"]
        var backend = backend(pieces.map { $0.replacingOccurrences(of: "▁", with: "") })
        backend.decodeTogether = { tokens in
            let text = tokens.map { pieces[$0] }.joined().replacingOccurrences(of: "▁", with: " ")
            return text.hasPrefix(" ") ? String(text.dropFirst()) : text
        }
        let tokens = StructuredGenerationTokenSets(backend: backend)
        #expect(tokens.quotationTexts == [12: " ”"])
        #expect(tokens.misplacedQuotationMarks(in: .other).isEmpty)
    }

    /// Without that mark, a model would write `’`, which stands for feet.
    @Test(arguments: [["1", "2", "”"], ["1", "½", "”"], ["2”"], ["a", "2”", " ", "b"], ["1", "”.", "b"]])
    func inchesFollowADigit(samples: [String]) async throws {
        let run = try await generate(string, merged: ["”", "½", "2”", "”.", " "], samples: samples + ["\""])
        #expect(run.output == "\"" + samples.joined() + "\"")
    }

    /// DeepSeek-R1 models mark the start of a turn with these tokens, which their tokenizers don't list as special.
    @Test(arguments: ["<｜User｜>", "<｜Assistant｜>"])
    func roleMarkerIsNotStringContent(marker: String) async throws {
        await #expect(throws: ConstrainedGenerationError.self) {
            try await generate(string, merged: [marker], samples: ["a", marker, "\""])
        }
        let run = try await generate(string, merged: [marker, "｜"], samples: ["a", "｜", "b", "\""])
        #expect(run.output == "\"a｜b\"")
    }

    /// Llama 2, Mistral, and Phi-3 have a token for a space alone, which their decoders drop at the start of a text.
    ///
    /// They write a digit after it, because no token joins the two.
    @Test(arguments: [
        (["Room", "▁", "5"], "Room 5"),
        (["▁Room", "▁", "5", "▁", "5"], " Room 5 5"),
        (["▁", "5"], " 5"),
        (["Room", "▁"], "Room "),
        (["Room", "▁", "▁", "5"], "Room  5"),
        (["Room", "▁▁", "5"], "Room  5"),
    ])
    func stringHasASpaceBeforeADigit(samples: [String], text: String) async throws {
        let pieces = ["\"", ",", "}", "]", ":", "Room", "▁Room", "▁", "▁▁", "5"]
        func decode(_ tokens: [Int]) -> String {
            let text = tokens.map { pieces[$0] }.joined().replacingOccurrences(of: "▁", with: " ")
            return text.hasPrefix(" ") ? String(text.dropFirst()) : text
        }
        var backend = MockTokenBackend(
            tokenToText: Dictionary(
                uniqueKeysWithValues: pieces.enumerated().compactMap { token, piece in
                    MockTokenBackend.tokenText(decoded: decode([token]), piece: piece).map { (token, $0) }
                }
            ),
            eosToken: 1000,
            endTokens: [],
            maximumTokens: 100,
            samplingQueue: try (samples + ["\""]).map { try #require(pieces.firstIndex(of: $0)) }
        )
        backend.decodeTogether = decode
        var generator = try ConstrainedJSONGenerator(
            backend: backend,
            schema: GenerationSchema(root: string, defs: [:])
        )
        #expect(try await generator.generate() == "\"\(text)\"")
        // The model saw the same text.
        #expect(decode(backend.capture.tokens) == "\"\(text)\"")
    }

    /// Other tokens without text, such as unused ones, still have none.
    @Test func onlyATokenForASpaceGetsText() {
        #expect(MockTokenBackend.tokenText(decoded: "", piece: "▁") == " ")
        #expect(MockTokenBackend.tokenText(decoded: "", piece: "<unused>") == nil)
        #expect(MockTokenBackend.tokenText(decoded: "", piece: nil) == nil)
        #expect(MockTokenBackend.tokenText(decoded: "a", piece: "▁a") == "a")
    }

    private func backend(_ texts: [String]) -> MockTokenBackend {
        MockTokenBackend(
            tokenToText: Dictionary(uniqueKeysWithValues: texts.enumerated().map { ($0.offset, $0.element) }),
            eosToken: 1000,
            endTokens: [],
            maximumTokens: 10
        )
    }

    // MARK: - Strings and numbers

    @Test(arguments: ["\"", "\"}", ".\"", ".\"}"])
    func stringEndsOnAMergedToken(end: String) async throws {
        let run = try await generate(string, merged: ["\"}", ".\"", ".\"}"], samples: ["a", end])
        #expect(run.output == (end.hasPrefix(".") ? "\"a.\"" : "\"a\""))
        #expect(run.decoded == run.output)
    }

    /// The content of the last token is the last one that the limit of 16 tokens allows.
    @Test func mergedEndKeepsAStringWithinItsLimit() async throws {
        let samples = Array(repeating: "a", count: 15) + [".\""]
        let run = try await generate(string, merged: [".\""], samples: samples, budget: 32)
        #expect(run.output == "\"" + String(repeating: "a", count: 15) + ".\"")
        #expect(run.decoded == run.output)
    }

    @Test func stringChoiceThatStartsAnotherEndsOnAMergedToken() async throws {
        let choices = GenerationSchema.Node.string(.init(description: nil, pattern: nil, enumChoices: ["b", "b."]))
        let texts = Self.bare + ["\","]
        var backend = backend(texts)
        backend.textToTokens = ["b.": [8, 9]]
        backend.samplingQueue = [8, 12]
        var generator = try ConstrainedJSONGenerator(
            backend: backend,
            schema: GenerationSchema(root: choices, defs: [:])
        )
        #expect(try await generator.generate() == "\"b\"")
    }

    @Test(arguments: [",\"", "}", "\n", " a"])
    func numberEndsOnAMergedToken(end: String) async throws {
        let run = try await generate(
            object(["a": integer, "b": integer]),
            merged: [",\"", "\n", " a"],
            samples: ["\"", "a", "\"", ":", "1", "2", end, ",", "\"", "b", "\"", ":", "2", end]
        )
        #expect(run.output == "{\"a\":12,\"b\":2}")
        #expect(run.decoded == run.output)
    }

    // MARK: - Escape sequences

    @Test(
        arguments: [
            (["a", "\\n", "\\n", "b", "\""], "a\n\nb"),
            (["\\", "n", "\\", "t", "\\", "r", "\\", "/", "\""], "\n\t\r/"),
            (["\\\"", "a", "\\", "\"", "\""], "\"a\""),
            ([" \\", "\\", "\\\\", "\"}"], " \\\\"),
            (["a", "\\\",", "b", "\\\"\""], "a\",b\""),
        ]
    )
    func stringHasEscapeSequences(samples: [String], value: String) async throws {
        let merged = ["\\", " \\", "\\n", "\\\"", "\\\\", "\\\",", "\\\"\"", "\"}", "n", "t", "r", "/"]
        let run = try await generate(string, merged: merged, samples: samples)
        #expect(try JSONDecoder().decode(String.self, from: Data(run.output.utf8)) == value)
        #expect(run.decoded == run.output)
    }

    /// After a backslash, only a character that JSON can escape follows.
    @Test(arguments: ["a", "na", " n", "\"}", ","])
    func otherTokensDoNotFollowABackslash(text: String) async throws {
        await #expect(throws: ConstrainedGenerationError.self) {
            try await generate(string, merged: ["\\", "n", "na", " n", "\"}"], samples: ["\\", text])
        }
    }

    /// The string can use 4 of 6 tokens, so an escape sequence can't start with the last one.
    @Test func escapeSequenceIsCompleteWhenTheStringReachesItsLimit() async throws {
        let whole = try await generate(string, merged: ["\\", "n"], samples: ["a", "a", "\\", "n"], budget: 6)
        #expect(whole.output == #""aa\n""#)
        await #expect(throws: ConstrainedGenerationError.self) {
            try await generate(string, merged: ["\\", "n"], samples: ["a", "a", "a", "\\"], budget: 6)
        }
    }

    /// Some decoders drop the leading space of a token that they decode alone,
    /// so `▁n` looks like the end of an escape sequence.
    @Test func escapeSequenceHasNoSpace() throws {
        let pieces = Self.bare + ["\\", "n", "▁n"]
        var backend = backend(pieces.map { $0.replacingOccurrences(of: "▁", with: "") })
        backend.decodeTogether = { tokens in
            let text = tokens.map { pieces[$0] }.joined().replacingOccurrences(of: "▁", with: " ")
            return text.hasPrefix(" ") ? String(text.dropFirst()) : text
        }
        let ends = StructuredGenerationTokenSets(backend: backend).stringEscapeEnds
        #expect(ends == [0, 12, 13])
    }

    @Test func randomStringsAreValidJSON() async throws {
        let merged = ["\\", "n", " n", "\\n", "\\\"", ".\\", "\\\\\"", "\\\",", "\",", "\"]", ".\"", " "]
        for seed in 1 ... 300 {
            let backend = RandomBackend(texts: Self.bare + merged, budget: 100, seed: UInt64(seed))
            var generator = try ConstrainedJSONGenerator(
                backend: backend,
                schema: GenerationSchema(root: array(of: string), defs: [:])
            )
            let output = try await generator.generate()
            #expect(output == backend.decoded.withLock { $0 })
            #expect(throws: Never.self) { try JSONDecoder().decode([String].self, from: Data(output.utf8)) }
        }
    }

    @Test func patternDescribesTheValueAndNotItsJSON() async throws {
        let pattern = GenerationSchema.Node.string(.init(description: nil, pattern: "^a\n\"b\"$", enumChoices: nil))
        let run = try await generate(
            pattern,
            merged: ["\\n", "\\\""],
            samples: ["a", "\\n", "\\\"", "b", "\\\"", "\""]
        )
        #expect(run.output == #""a\n\"b\"""#)
    }

    // MARK: - Arrays

    @Test func endOfAnItemShowsWhetherTheArrayContinues() async throws {
        // Nothing is sampled between an item's end and the next item.
        let strings = try await generate(
            array(of: string),
            merged: ["\",", ".\"]"],
            samples: ["\"", "a", "\",", "b", ".\"]"]
        )
        #expect(strings.output == "[\"a\",\"b.\"]")
        #expect(strings.decoded == strings.output)

        let numbers = try await generate(array(of: integer), merged: ["],"], samples: ["1", "1", ",", "2", "],"])
        #expect(numbers.output == "[1,2]")
        #expect(numbers.decoded == numbers.output)
    }

    /// A model that writes a space after the comma joins it to the sign, and others join the comma to it.
    @Test(arguments: [[",", " -"], [",-"], [", -"], [",", "-"]])
    func itemKeepsItsSign(samples: [String]) async throws {
        let run = try await generate(
            array(of: integer),
            merged: ["-", " -", ",-", ", -"],
            samples: ["1", "1"] + samples + ["2", "]"]
        )
        #expect(run.output == "[1,-2]")
        #expect(run.decoded == run.output)
    }

    /// The end of a number can have the sign of the next one, also when the array needs another item.
    @Test(arguments: [nil, 2])
    func endOfANumberShowsTheSignOfTheNextOne(minItems: Int?) async throws {
        let run = try await generate(
            array(of: integer, minItems: minItems),
            merged: ["-", ",-"],
            samples: (minItems == nil ? ["1"] : []) + ["1", ",-", "2", ",", "1", "]"]
        )
        #expect(run.output == "[1,-2,1]")
        #expect(run.decoded == run.output)
    }

    @Test func firstItemKeepsItsSign() async throws {
        let name = ["\"", "a", "\""]
        let merged = ["-", " -", "[-", "\":", "\":[", ":["]

        let joined = try await generate(
            object(["a": array(of: integer)]),
            merged: merged,
            samples: name + [":", "[-", "1", "]", "}"]
        )
        #expect(joined.output == "{\"a\":[-1]}")
        #expect(joined.decoded == joined.output)

        // The end of the name shows a bracket without a sign, so nothing asks for one.
        let bare = try await generate(
            object(["a": array(of: integer)]),
            merged: merged,
            samples: name + [":[", "1", "1", "]", "}"]
        )
        #expect(bare.output == "{\"a\":[1]}")
        #expect(bare.decoded == bare.output)

        // The bracket alone leaves the choice between an item and the end of the array.
        let empty = try await generate(
            object(["a": array(of: integer)]),
            merged: merged,
            samples: name + [":", "[", "]", "}"]
        )
        #expect(empty.output == "{\"a\":[]}")

        let nested = try await generate(
            array(of: array(of: integer)),
            merged: merged,
            samples: ["[", "2", "2", "]", ",", "[-", "1", "]", "]"]
        )
        #expect(nested.output == "[[2],[-1]]")

        // After the outer bracket, nothing asks for a sign, but the number can have one.
        let first = try await generate(
            array(of: array(of: integer)),
            merged: merged,
            samples: ["[", "-", "-", "1", "]", "]"]
        )
        #expect(first.output == "[[-1]]")

        let root = try await generate(array(of: integer), merged: merged, samples: [" -", " -", "1", "]"])
        #expect(root.output == "[-1]")
        #expect(root.decoded == root.output)
    }

    @Test func numberInAnObjectKeepsItsSign() async throws {
        let run = try await generate(
            object(["a": integer]),
            merged: ["-", " -"],
            samples: ["\"", "a", "\"", ":", " -", "1", "}"]
        )
        #expect(run.output == "{\"a\":-1}")
        #expect(run.decoded == run.output)

        let joined = try await generate(
            object(["a": integer]),
            merged: ["-", ":-"],
            samples: ["\"", "a", "\"", ":-", "1", "}"]
        )
        #expect(joined.output == run.output)
        #expect(joined.decoded == joined.output)
    }

    /// A model that writes a space after a comma or a colon writes it alone before a digit.
    @Test func numberAfterASpaceHasNoSign() async throws {
        let merged = ["-", " -", " "]
        let items = try await generate(
            array(of: integer),
            merged: merged,
            samples: ["1", "1", ",", " ", "2", ",", " -", "1", "]"]
        )
        #expect(items.output == "[1,2,-1]")
        #expect(items.decoded == items.output)

        let property = try await generate(
            object(["a": integer]),
            merged: merged,
            samples: ["\"", "a", "\"", ":", " ", "1", "}"]
        )
        #expect(property.output == "{\"a\":1}")

        // Other vocabularies join the space to the digit.
        let joined = try await generate(array(of: integer), merged: ["-", " -", " 1"], samples: ["1", " 1", "1", "]"])
        #expect(joined.output == "[1]")
        #expect(joined.decoded == joined.output)

        // The space also shows that a union has a number, because ` null` is one token.
        let union = try await generate(
            array(of: .anyOf([.null, integer])),
            merged: merged + ["null", " null"],
            samples: ["null", " null", ",", " ", "2", " ", "2", "]"]
        )
        #expect(union.output == "[null,2]")

        // A line break or an indent shows nothing about the sign, so the model can't choose one.
        let sets = StructuredGenerationTokenSets(backend: backend([" ", " 1", "\n", "  ", "\n1", "1"]))
        #expect(sets.unsignedStarts == [0, 1])

        // The space shows nothing after it, so the sign alone stays possible.
        let split = try await generate(array(of: integer), merged: merged, samples: ["1", " ", "-", "1", "]"])
        #expect(split.output == "[-1]")
    }

    /// The structure before a value can have the sign of a number that a union allows.
    @Test func numberInAUnionKeepsItsSign() async throws {
        let union = GenerationSchema.Node.anyOf([.null, integer])
        let items = try await generate(
            array(of: union),
            merged: ["-", ",-", "null"],
            samples: ["1", "1", "1", ",-", "2", ",", "null", "]"]
        )
        #expect(items.output == "[1,-2,null]")
        #expect(items.decoded == items.output)

        let property = try await generate(
            object(["a": union]),
            merged: ["-", ":-", "null"],
            samples: ["\"", "a", "\"", ":-", "1", "}"]
        )
        #expect(property.output == "{\"a\":-1}")

        let first = try await generate(
            object(["a": array(of: union)]),
            merged: ["-", "[-", "null"],
            samples: ["\"", "a", "\"", ":", "[-", "1", "]", "}"]
        )
        #expect(first.output == "{\"a\":[-1]}")
    }

    /// A question about the sign of a value that the model leaves out doesn't need its definition.
    @Test(arguments: [
        (
            ##"{"type":"array","items":{"$ref":"#/definitions/B"}}"##, ##""a","b""##,
            ["1", ",", ",", "\"", "b", "\"", ":"],
            "{\"a\":1,\"b\":[]}"
        ),
        (##"{"type":"array","items":{"$ref":"#/definitions/B"}}"##, ##""a""##, ["1", "}"], "{\"a\":1}"),
        (##"{"anyOf":[{"type":"null"},{"$ref":"#/definitions/B"}]}"##, ##""a""##, ["1", "}"], "{\"a\":1}"),
    ])
    func referenceWithoutADefinitionHasNoSign(
        value: String,
        required: String,
        samples: [String],
        output: String
    ) async throws {
        let properties = ##"{"a":{"type":"integer","minimum":1,"maximum":2},"b":\##(value)}"##
        let json = ##"{"type":"object","properties":\##(properties),"required":[\##(required)]}"##
        let schema = try JSONDecoder().decode(GenerationSchema.self, from: Data(json.utf8))
        let run = try await generate(
            schema.root,
            merged: ["-", ",-", "[-", ":["],
            samples: ["\"", "a", "\"", ":"] + samples
        )
        #expect(run.output == output)
    }

    /// The model can't choose a sign, so a sample of one isn't allowed.
    @Test func numberThatCannotBeNegativeHasNoSign() async throws {
        let positive = GenerationSchema.Node.number(.integer(description: nil, bounds: .from(0)))
        let merged = ["-", " -", ",-", "[-", "],[-"]
        // The mock throws this error for a sample that isn't allowed.
        func expectNotAllowed(_ root: GenerationSchema.Node, _ samples: [String]) async {
            do {
                let run = try await generate(root, merged: merged, samples: samples)
                Issue.record("Generated \(run.output)")
            } catch ConstrainedGenerationError.tokenizationFailed {
            } catch {
                Issue.record(error)
            }
        }
        await expectNotAllowed(positive, [" -"])
        await expectNotAllowed(array(of: positive), [" -"])
        await expectNotAllowed(array(of: positive), ["1", "1", ",", " -"])

        let run = try await generate(array(of: positive), merged: merged, samples: ["1", "1", ",-", "2", "]"])
        #expect(run.output == "[1,2]")
    }

    /// A sign says nothing about an array whose items can't have one, so the array can still be empty.
    @Test func arrayWithoutNegativeNumbersCanBeEmptyAfterASign() async throws {
        let positive = GenerationSchema.Node.number(.integer(description: nil, bounds: .from(0)))
        let numbers = try await generate(
            array(of: array(of: positive)),
            merged: ["-", "],[-"],
            samples: ["[", "1", "1", "],[-", "]", "]"]
        )
        #expect(numbers.output == "[[1],[]]")

        let strings = try await generate(
            array(of: array(of: string)),
            merged: ["],[-"],
            samples: ["[", "\"", "a", "\"", "],[-", "]", "]"]
        )
        #expect(strings.output == "[[\"a\"],[]]")
    }

    @Test func endOfAnItemShowsTheChoiceAfterTheObjectAroundIt() async throws {
        let key = ["\"", "a", "\"", ":"]
        let run = try await generate(
            array(of: object(["a": string])),
            merged: ["\"},", "\"}]"],
            samples: ["{"] + key + ["a", "\"},"] + key + ["b", "\"}]"]
        )
        #expect(run.output == "[{\"a\":\"a\"},{\"a\":\"b\"}]")
        #expect(run.decoded == run.output)
    }

    /// The structure after the item is the end of an object, which doesn't show the choice.
    @Test func otherStructureLeavesTheChoiceToAnotherSample() async throws {
        let run = try await generate(
            array(of: string),
            merged: ["\"}", ",\"", "],"],
            samples: ["\"", "a", "\"}", ",\"", "b", "\"}", "],"]
        )
        #expect(run.output == "[\"a\",\"b\"]")
        #expect(run.decoded == run.output)
    }

    @Test func boundsOfAnArrayOverrideTheEndOfAnItem() async throws {
        let run = try await generate(
            array(of: string, minItems: 2, maxItems: 2),
            merged: ["\",", "\"]"],
            samples: ["a", "\"]", "b", "\","]
        )
        #expect(run.output == "[\"a\",\"b\"]")
        #expect(run.decoded == run.output)
    }

    // MARK: - Empty arrays

    private static let brackets = [
        "[]", " []", "[],", "[]}", "[]\n", "[\"", "[{", "[[", "[1", "[-", "[ ", "-", ":[", ":[\"", ":[],",
        "null",
    ]

    /// Generates an object whose property `a` has the value `node`.
    private func generateProperty(_ node: GenerationSchema.Node, samples: [String], budget: Int = 200) async throws
        -> String
    {
        let run = try await generate(
            object(["a": node]),
            merged: Self.brackets,
            samples: ["\"", "a"] + samples,
            budget: budget
        )
        #expect(run.decoded == run.output)
        return run.output
    }

    /// One sample shows that the array is empty, also when it has the structure after the array.
    @Test(arguments: ["[]", " []", "[],", "[]}", "[]\n"])
    func arrayIsEmptyAfterOneToken(empty: String) async throws {
        for items in [string, integer, .boolean, array(of: string), object(["b": string])] {
            #expect(try await generateProperty(array(of: items), samples: ["\"", ":", empty, "}"]) == "{\"a\":[]}")
            let root = try await generate(array(of: items), merged: Self.brackets, samples: [empty])
            #expect(root.output == "[]")
            #expect(root.decoded == root.output)
        }
    }

    /// The end of the name can have both brackets. It can also have the start of an item,
    /// which many vocabularies join to the name.
    @Test func endOfANameShowsWhetherTheArrayIsEmpty() async throws {
        for items in [string, integer] {
            #expect(try await generateProperty(array(of: items), samples: ["\"", ":[],", "}"]) == "{\"a\":[]}")
        }
        let filled = try await generateProperty(array(of: string), samples: ["\"", ":[\"", "a", "\"", "]", "}"])
        #expect(filled == "{\"a\":[\"a\"]}")
    }

    /// Few vocabularies have a token for `":[]`, so after `":[`, the model can still choose `[]`.
    @Test func bracketAfterANameLeavesTheArrayOpen() async throws {
        let name = ["\"", ":["]
        for items in [string, integer, array(of: integer), object(["b": string])] {
            for node in [array(of: items), .anyOf([array(of: items), .null])] {
                #expect(try await generateProperty(node, samples: name + ["[]", "}"]) == "{\"a\":[]}")
            }
        }
        for (items, samples, output) in [
            (string, ["[\"", "a", "\"", "]"], "[\"a\"]"),
            (integer, ["[-", "1", "]"], "[-1]"),
            (integer, ["[", "1", "1", "]"], "[1]"),
            (integer, ["[", "]"], "[]"),
            // The first row still has no question before its bracket.
            (array(of: integer), ["[[", "1", "1", "]", "]"], "[[1]]"),
            (array(of: integer), ["[", "[", "]", "]"], "[[]]"),
        ] {
            let property = try await generateProperty(array(of: items), samples: name + samples + ["}"])
            #expect(property == "{\"a\":\(output)}")
        }
        // This array can't be empty, so the bracket shows that the number has no sign, and nothing asks for one.
        let one = try await generateProperty(array(of: integer, minItems: 1), samples: name + ["1", "]", "}"])
        #expect(one == "{\"a\":[1]}")
    }

    /// After a token that has the start of an item, nothing asks again whether the array is empty.
    @Test func startOfAnItemShowsThatTheArrayIsNotEmpty() async throws {
        let name = ["\"", ":"]
        for (items, samples, output) in [
            (string, ["[\"", "a", "\"", "]"], "[\"a\"]"),
            (integer, ["[1", "2", "]"], "[2]"),
            (integer, ["[-", "2", "]"], "[-2]"),
            (object(["b": integer]), ["[{", "\"", "b", "\"", ":", "1", "}", "]"], "[{\"b\":1}]"),
            (array(of: string), ["[[", "\"", "a", "\"", "]", "]"], "[[\"a\"]]"),
            // These show nothing about such an item, so there is another sample.
            (integer, ["[\"", "1", "2", "]"], "[2]"),
            (integer, ["[\"", "]"], "[]"),
            (string, ["[ ", "\"", "a", "\"", "]"], "[\"a\"]"),
            (string, ["[", "]"], "[]"),
        ] {
            let property = try await generateProperty(array(of: items), samples: name + samples + ["}"])
            #expect(property == "{\"a\":\(output)}")
        }
    }

    /// The first row has no question of its own, because the bracket before it shows nothing about it.
    @Test func rowsCanBeEmpty() async throws {
        let run = try await generate(
            array(of: array(of: integer)),
            merged: Self.brackets,
            samples: ["[", "[", "1", "2", "]", ",", "[]", ",", "[1", "1", "]", "]"]
        )
        #expect(run.output == "[[2],[],[1]]")
        #expect(run.decoded == run.output)
    }

    @Test func boundsOverrideAnEmptyToken() async throws {
        #expect(try await generateProperty(array(of: string, maxItems: 0), samples: ["\"", ":", "}"]) == "{\"a\":[]}")
        let one = array(of: string, minItems: 1)
        #expect(try await generateProperty(one, samples: ["\"", ":", "a", "\"", "]", "}"]) == "{\"a\":[\"a\"]}")
        // The question about the sign also offers the empty array, which these bounds don't allow.
        let number = array(of: integer, minItems: 1)
        #expect(try await generateProperty(number, samples: ["\"", ":", "[]", "1", "]", "}"]) == "{\"a\":[1]}")
    }

    /// The tokens have no room for an item, whatever the model samples.
    @Test(arguments: ["[]", "[\""])
    func arrayWithoutRoomForAnItemIsEmpty(sample: String) async throws {
        #expect(
            try await generateProperty(array(of: string), samples: ["\"", ":", sample], budget: 12) == "{\"a\":[]}"
        )
    }

    @Test func optionalArrayCanBeEmptyOrNull() async throws {
        let optional = GenerationSchema.Node.anyOf([array(of: string), .null])
        for (samples, output) in [
            (["\"", ":", "null", "}"], "null"),
            (["\"", ":", "[]", "[]", "}"], "[]"),
            (["\"", ":[],", "}"], "[]"),
            (["\"", ":[\"", "a", "\"", "]", "}"], "[\"a\"]"),
        ] {
            #expect(try await generateProperty(optional, samples: samples) == "{\"a\":\(output)}")
        }
    }

    /// The end of the name offers a bracket but not `":"`, so the model chooses between an array and a string after it.
    @Test func bracketAfterANameDoesNotChooseAnArrayOverAString() async throws {
        let union = GenerationSchema.Node.anyOf([object(["a": array(of: string)]), object(["a": string])])
        for (samples, output) in [
            (["\"", "a", "\""], "\"a\""),
            (["[", "[\"", "a", "\"", "]"], "[\"a\"]"),
            (["[", "[]"], "[]"),
        ] {
            let run = try await generate(
                union,
                merged: Self.brackets,
                samples: ["\"", "a", "\"", ":["] + samples + ["}"]
            )
            #expect(run.output == "{\"a\":\(output)}")
        }
    }

    /// Without a token for both brackets, the only question is the one after the bracket.
    @Test func vocabularyWithoutAnEmptyTokenAsksAfterTheBracket() async throws {
        for (samples, output) in [(["]"], "[]"), (["\"", "a", "\"", "]"], "[\"a\"]")] {
            let run = try await generate(
                object(["a": array(of: string)]),
                merged: ["[\"", ":[", ":[\""],
                samples: ["\"", "a", "\"", ":"] + samples + ["}"]
            )
            #expect(run.output == "{\"a\":\(output)}")
        }
    }

    // MARK: - Roots

    private func generateRoot(_ root: GenerationSchema.Node, samples: [String]) async throws -> String {
        let texts = Self.bare + ["-", "null", "<end>"]
        var backend = backend(texts)
        backend.turnEndTokens = [texts.count - 1]
        backend.specialTokens = backend.turnEndTokens
        backend.samplingQueue = try samples.map { try #require(texts.firstIndex(of: $0)) }
        var generator = try ConstrainedJSONGenerator(
            backend: backend,
            schema: GenerationSchema(root: root, defs: [:])
        )
        return try await generator.generate()
    }

    /// After the integer, a model wants to end its turn, and without that token it can choose another digit.
    @Test func integerEndsWithTheTurn() async throws {
        #expect(try await generateRoot(integer, samples: ["2", "1", "<end>"]) == "21")
        #expect(try await generateRoot(.anyOf([integer, .null]), samples: ["2", "2", "<end>"]) == "2")
    }

    /// The end of the turn would cut a number, and a value in an array has more after it.
    @Test func otherValuesDoNotEndWithTheTurn() async throws {
        let decimal = GenerationSchema.Node.number(.floatingPoint(description: nil, bounds: .unbounded))
        for (root, samples) in [
            (integer, ["<end>"]), (integer, ["-", "<end>"]), (decimal, ["2", "<end>"]),
            (array(of: integer, minItems: 1), ["2", "<end>"]), (string, ["a", "<end>"]),
        ] {
            await #expect(throws: ConstrainedGenerationError.self) {
                try await generateRoot(root, samples: samples)
            }
        }
    }

    // MARK: - Objects

    private func objectWithOptional(_ value: GenerationSchema.Node) -> GenerationSchema.Node {
        .object(.init(description: nil, properties: ["a": value, "b": value], required: ["a"]))
    }

    /// Nothing is sampled between the end of the value and the end of the object or the next key.
    @Test func endOfAValueShowsWhetherTheObjectContinues() async throws {
        let key = ["\"", "a", "\"", ":"]
        let closed = try await generate(objectWithOptional(string), merged: ["\"}"], samples: key + ["a", "\"}"])
        #expect(closed.output == "{\"a\":\"a\"}")
        #expect(closed.decoded == closed.output)

        let number = try await generate(objectWithOptional(integer), merged: ["}\n"], samples: key + ["1", "}\n"])
        #expect(number.output == "{\"a\":1}")

        // After `",` the brace isn't offered.
        await #expect(throws: ConstrainedGenerationError.self) {
            try await generate(objectWithOptional(string), merged: ["\","], samples: key + ["a", "\",", "}"])
        }
    }

    @Test(arguments: ["}", "}\n", "}}", "},", "\n}"])
    func objectEndsOnAMergedToken(end: String) async throws {
        let run = try await generate(
            objectWithOptional(string),
            merged: ["}\n", "}}", "},", "\n}"],
            samples: ["\"", "a", "\"", ":", "a", "\"", end]
        )
        #expect(run.output == "{\"a\":\"a\"}")
        #expect(run.decoded == run.output)

        let empty = try await generate(
            .object(.init(description: nil, properties: ["a": string], required: [])),
            merged: ["}\n", "}}", "},", "\n}"],
            samples: [end]
        )
        #expect(empty.output == "{}")
    }

    /// A comma is as easy to choose as a brace, also when it's joined to whitespace,
    /// after a value whose last token shows nothing.
    @Test(arguments: [",\n", ","])
    func objectContinuesOnAMergedToken(comma: String) async throws {
        let key = ["\"", "a", "\"", ":"]
        let next = comma == ",\n" ? [comma, ",", "\"", "b", "\"", ":"] : [",", "\"", "b", "\"", ":"]
        let run = try await generate(
            objectWithOptional(.boolean),
            merged: [",\n", "true", "false"],
            samples: key + ["true"] + next + ["false"]
        )
        #expect(run.output == "{\"a\":true,\"b\":false}")
        #expect(run.decoded == run.output)
    }

    /// The token that ends the object also shows whether the array around it continues.
    @Test func endOfAnObjectShowsTheChoiceAfterIt() async throws {
        let item = ["{", "\"", "a", "\"", ":", "a", "\""]
        let run = try await generate(
            array(of: objectWithOptional(string)),
            merged: ["},", "}]"],
            samples: item + ["},"] + item.dropFirst() + ["}]"]
        )
        #expect(run.output == "[{\"a\":\"a\"},{\"a\":\"a\"}]")
        #expect(run.decoded == run.output)
    }

    // MARK: - Ends of objects

    /// A vocabulary that joins the end of an object to the structure after it.
    private static let braces = ["},", "},{", "}]", "}]},", "}}", "}},", "}}]", "[]", "true", "false", "null"]

    private static let key = ["\"", "a", "\"", ":"]

    /// Generates a list of objects whose property `a` has the value `node`.
    ///
    /// - Parameter items: The samples for each item, from its value on.
    private func generateItems(
        _ node: GenerationSchema.Node,
        minItems: Int? = nil,
        maxItems: Int? = nil,
        items: [[String]]
    ) async throws -> String {
        // Items are optional here, so there is a question about the first one.
        let start = (minItems ?? 0) == 0 ? ["[", "{"] : []
        let run = try await generate(
            array(of: object(["a": node]), minItems: minItems, maxItems: maxItems),
            merged: Self.braces,
            samples: start + items.flatMap { Self.key + $0 }
        )
        #expect(run.decoded == run.output)
        return run.output
    }

    /// After the brace alone, a model that knows `},` would rarely choose the comma.
    @Test func endOfAnObjectWithoutOptionalPropertiesShowsTheChoiceAfterIt() async throws {
        let choice = GenerationSchema.Node.string(.init(description: nil, pattern: nil, enumChoices: ["a"]))
        for (node, samples, value) in [
            (array(of: string), ["[]"], "[]"),
            (array(of: string), ["[", "\"", "a", "\"", "]"], "[\"a\"]"),
            (array(of: array(of: string)), ["[", "[", "]", "]"], "[[]]"),
            (.anyOf([array(of: string), .null]), ["null"], "null"),
            (array(of: string, minItems: 1, maxItems: 1), ["a", "\""], "[\"a\"]"),
            (string, ["a", "\""], "\"a\""),
            (choice, ["a"], "\"a\""),
            (.boolean, ["true"], "true"),
        ] as [(GenerationSchema.Node, [String], String)] {
            for next in ["},", "},{"] {
                let output = try await generateItems(node, items: [samples + [next], samples + ["}]"]])
                #expect(output == "[{\"a\":\(value)},{\"a\":\(value)}]")
            }
            // The brace alone leaves the choice to another sample.
            let output = try await generateItems(node, items: [samples + ["}", ","], samples + ["}", "]"]])
            #expect(output == "[{\"a\":\(value)},{\"a\":\(value)}]")
        }
    }

    /// A number ends on such a token, so nothing asks again.
    @Test func endOfANumberShowsTheChoiceAfterTheObject() async throws {
        let output = try await generateItems(integer, items: [["1", "},"], ["2", "}]"]])
        #expect(output == "[{\"a\":1},{\"a\":2}]")
    }

    @Test func endOfAnObjectInAnObjectShowsTheChoiceAfterBoth() async throws {
        let inner = Self.key + ["true"]
        let output = try await generateItems(object(["a": .boolean]), items: [inner + ["}},"], inner + ["}}", "]"]])
        #expect(output == "[{\"a\":{\"a\":true}},{\"a\":{\"a\":true}}]")

        // The object around it has no other property, so `},` doesn't fit.
        await #expect(throws: ConstrainedGenerationError.self) {
            try await generateItems(object(["a": .boolean]), items: [inner + ["},"]])
        }
    }

    /// `}]},` ends the list in an item, and shows that another item follows.
    @Test func endOfAnObjectShowsTheChoiceAfterTheListAroundIt() async throws {
        let inner = ["[", "{"] + Self.key + ["true"]
        let output = try await generateItems(
            array(of: object(["a": .boolean])),
            items: [inner + ["}]},"], ["[]", "}]"]]
        )
        #expect(output == "[{\"a\":[{\"a\":true}]},{\"a\":[]}]")
    }

    /// Small models often forget the bracket of the array when they want to end everything.
    @Test(arguments: ["}}", "}},"])
    func braceInPlaceOfABracketEndsTheArray(end: String) async throws {
        #expect(try await generateItems(.boolean, items: [["true", end]]) == "[{\"a\":true}]")
    }

    @Test func boundsLimitTheEndOfAnObject() async throws {
        // Nothing asks where only one thing can follow, so nothing takes the last sample, which wouldn't be allowed.
        let two = try await generateItems(.boolean, minItems: 2, maxItems: 2, items: [["true"], ["true", "a"]])
        #expect(two == "[{\"a\":true},{\"a\":true}]")

        // After the last item that the bounds of the inner list allow, the comma isn't offered,
        // but the model can show what comes after the list.
        let inner = array(of: object(["a": .boolean]), minItems: 1, maxItems: 1)
        let item = Self.key + ["true"]
        let output = try await generateItems(inner, items: [item + ["}]},"], item + ["}]", "}]"]])
        #expect(output == "[{\"a\":[{\"a\":true}]},{\"a\":[{\"a\":true}]}]")
        await #expect(throws: ConstrainedGenerationError.self) {
            try await generateItems(inner, items: [item + ["},"]])
        }
    }

    /// The object around it still needs `b`, or can have it.
    @Test func propertiesLimitTheEndOfAnObject() async throws {
        let value = object(["a": .boolean])
        let start = Self.key + Self.key + ["true"]
        let end = [",", "\"", "b", "\"", ":"] + Self.key + ["true"]
        let required = try await generate(
            object(["a": value, "b": value]),
            merged: Self.braces,
            samples: start + end + ["}}"]
        )
        #expect(required.output == "{\"a\":{\"a\":true},\"b\":{\"a\":true}}")
        for (samples, output) in [
            (["},"] + end + ["}}"], "{\"a\":{\"a\":true},\"b\":{\"a\":true}}"),
            (["}}"], "{\"a\":{\"a\":true}}"),
            // A bracket in place of the brace ends it too.
            (["}]"], "{\"a\":{\"a\":true}}"),
        ] {
            let optional = try await generate(
                objectWithOptional(value),
                merged: Self.braces,
                samples: start + samples
            )
            #expect(optional.output == output)
        }
    }

    /// The keys of the nested object choose the variant, after which the object around it ends or needs `b`.
    @Test func variantOverridesTheEndOfANestedObject() async throws {
        let union = GenerationSchema.Node.anyOf([
            object(["a": object(["a": .boolean])]),
            object(["a": object(["b": .boolean]), "b": .boolean]),
        ])
        let first = try await generate(
            array(of: union, minItems: 1),
            merged: Self.braces,
            samples: Self.key + Self.key + ["true", "}}]"]
        )
        #expect(first.output == "[{\"a\":{\"a\":true}}]")

        let b = ["\"", "b", "\"", ":", "true"]
        let second = try await generate(
            array(of: union, minItems: 1),
            merged: Self.braces,
            samples: Self.key + b + ["}}", ","] + b + ["}]"]
        )
        #expect(second.output == "[{\"a\":{\"b\":true},\"b\":true}]")
    }

    /// Nothing comes after the object, so nothing takes the last sample, which wouldn't be allowed.
    @Test func objectThatIsTheResponseEndsWithoutASample() async throws {
        let run = try await generate(object(["a": .boolean]), merged: Self.braces, samples: Self.key + ["true", "a"])
        #expect(run.output == "{\"a\":true}")
    }

    /// Without a token that joins the brace to something, the only question is the one after it.
    @Test func vocabularyWithoutMergedBracesAsksAfterTheBrace() async throws {
        let item = Self.key + ["true"]
        let run = try await generate(
            array(of: object(["a": .boolean])),
            merged: ["}\n", "true", "false"],
            samples: ["{"] + item + [","] + item + ["]"]
        )
        #expect(run.output == "[{\"a\":true},{\"a\":true}]")
        #expect(run.decoded == run.output)
    }

    /// The samples can ask for more than the bounds and the tokens allow.
    @Test func treesAreValidWithinTheirBoundsAndBudget() async throws {
        struct Node: Decodable {
            var a: [Node]
            var b: [Bool]?
        }
        func check(_ node: Node) {
            #expect(node.a.count <= 3)
            #expect(node.b.map { $0.count == 2 } ?? true)
            node.a.forEach(check)
        }
        let tree = GenerationSchema.Node.object(
            .init(
                description: nil,
                properties: [
                    "a": array(of: .ref("Tree"), maxItems: 3),
                    "b": array(of: .boolean, minItems: 2, maxItems: 2),
                ],
                required: ["a"]
            )
        )
        var completed = 0
        for seed in 1 ... 600 {
            let budget = 12 + seed % 90
            let backend = RandomBackend(
                texts: Self.bare + Self.braces + ["]}", "]},"],
                budget: budget,
                seed: UInt64(seed)
            )
            var generator = try ConstrainedJSONGenerator(
                backend: backend,
                schema: GenerationSchema(root: .ref("Tree"), defs: ["Tree": tree])
            )
            do {
                let output = try await generator.generate()
                #expect(output == backend.decoded.withLock { $0 })
                #expect(generator.generatedTokenCount <= budget)
                check(try JSONDecoder().decode(Node.self, from: Data(output.utf8)))
                completed += 1
            } catch ConstrainedGenerationError.tokenBudgetExceeded {
                // The budget can be too small for the values that the schema requires.
            }
        }
        #expect(completed > 500)
    }

    // MARK: - Random samples

    @Test func modelSeesTheTextThatIsReturned() async throws {
        let merged = [
            "\",", "\"}", "\"]", "\"},", "\"}]", "\",\"", ".\"", ".\",", ".\"}", "a\"]", " ", " a", " .\"",
            ",\"", "],", "]}", "},", "\n", "[\"", "{\"", "[]", "-", "0", "-1", "tru", "e", "fals", "null",
            "\\", "n", "\\n", "\\\"", ".\\", "\\\\\"",
        ]
        let schema = array(
            of: .object(
                .init(
                    description: nil,
                    properties: [
                        "a": string,
                        "b": array(of: string),
                        "ab": integer,
                        "ba": array(of: .anyOf([integer, string, .null])),
                        ".": .string(.init(description: nil, pattern: nil, enumChoices: ["a", "a b", "a."])),
                    ],
                    required: ["a", "b"]
                )
            )
        )
        for seed in 1 ... 300 {
            let backend = RandomBackend(texts: Self.bare + merged, budget: 400, seed: UInt64(seed))
            var generator = try ConstrainedJSONGenerator(
                backend: backend,
                schema: GenerationSchema(root: schema, defs: [:])
            )
            do {
                let output = try await generator.generate()
                #expect(output == backend.decoded.withLock { $0 })
                #expect(generator.generatedTokenCount <= 400)
            } catch ConstrainedGenerationError.tokenBudgetExceeded {
                // Random samples can start more than the limit has room for.
            }
        }
    }

    /// Vocabularies have tokens of several digits, and of a sign and digits.
    @Test func numbersAreValidAndInRange() async throws {
        let merged = [
            "0", "3", "4", "5", "6", "7", "8", "9", "-", "-1", "00", "007", "12", "999", ".5", "1.", "0.0", "-.", " ",
            ",\"",
        ]
        let integers: [Bounds<Int>] = [
            .unbounded, .from(5), .through(-3), .closed(0 ... 10), .closed(-12 ... 7), .closed(50 ... 1200),
            .closed(.max - 1 ... .max), .closed(.min ... .min + 1),
        ]
        let decimals: [Bounds<Double>] = [
            .unbounded, .from(0.1), .through(-0.5), .closed(0 ... 1), .closed(-0.25 ... 0.5), .closed(99.5 ... 1000),
            .closed(0.3 ... 0.3),
        ]
        func random(_ node: GenerationSchema.NumberNode, seed: UInt64) async throws -> String {
            var generator = try ConstrainedJSONGenerator(
                backend: RandomBackend(texts: Self.bare + merged, budget: 100, seed: seed),
                schema: GenerationSchema(root: array(of: .number(node), minItems: 1, maxItems: 1), defs: [:])
            )
            return try await generator.generate()
        }
        for seed in 1 ... 200 {
            for bounds in integers {
                let json = try await random(.integer(description: nil, bounds: bounds), seed: UInt64(seed))
                let value = try #require(JSONDecoder().decode([Int].self, from: Data(json.utf8)).first)
                #expect(bounds.contains(value), "\(json) is not in \(bounds)")
            }
            for bounds in decimals {
                let json = try await random(.floatingPoint(description: nil, bounds: bounds), seed: UInt64(seed))
                let value = try #require(JSONDecoder().decode([Double].self, from: Data(json.utf8)).first)
                #expect(bounds.contains(value), "\(json) is not in \(bounds)")
            }
        }
    }

    /// The model can end the number after any of its digits.
    @Test(arguments: ["-0.0", "-0"], [Bounds<Double>.unbounded, .closed(-1 ... 1)])
    func negativeZeroCanEnd(text: String, bounds: Bounds<Double>) async throws {
        let run = try await generate(
            array(of: .number(.floatingPoint(description: nil, bounds: bounds)), minItems: 1, maxItems: 1),
            merged: ["-", "0", "5"],
            samples: text.map(String.init) + ["]"]
        )
        #expect(run.output == "[\(text)]")

        let integers = try await generate(
            array(of: integer, minItems: 1, maxItems: 1),
            merged: ["-", "0"],
            samples: ["-", "0", "]"]
        )
        #expect(integers.output == "[-0]")
        #expect(try [Int](GeneratedContent(json: integers.output)) == [0])
    }

    /// Samples any allowed token, and encodes text with the longest token at each position.
    private struct RandomBackend: TokenBackend {
        let texts: [String]
        let decoded = Locked("")
        var remainingTokens: Int
        let totalTokenBudget: Int
        var state: UInt64
        var eosToken: Int { texts.count }
        var endTokens: Set<Int> { [] }
        var vocabSize: Int { texts.count }

        init(texts: [String], budget: Int, seed: UInt64) {
            self.texts = texts
            remainingTokens = budget
            totalTokenBudget = budget
            state = seed
        }

        func tokenize(_ text: String) throws -> [Int] {
            var tokens: [Int] = []
            var rest = text[...]
            while !rest.isEmpty {
                let matches = texts.indices.filter { rest.hasPrefix(texts[$0]) }
                let token = try #require(matches.max { texts[$0].count < texts[$1].count })
                tokens.append(token)
                rest.removeFirst(texts[token].count)
            }
            return tokens
        }

        func tokenText(_ token: Int) -> String? { texts.indices.contains(token) ? texts[token] : nil }
        func isSpecialToken(_ token: Int) -> Bool { false }

        mutating func decode(_ token: Int) async throws {
            decoded.withLock { $0 += texts[token] }
            remainingTokens -= 1
        }

        mutating func sample(from allowedTokens: Set<Int>) async throws -> Int {
            let allowed = allowedTokens.sorted()
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return try #require(allowed.isEmpty ? nil : allowed[Int((state >> 33) % UInt64(allowed.count))])
        }
    }
}
