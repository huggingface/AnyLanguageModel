import Foundation
import Testing

@testable import AnyLanguageModel

struct StructuredGenerationTests {
    private func baseTokenMaps() -> (tokenToText: [Int: String], textToTokens: [String: [Int]]) {
        let quoteToken = 0
        let commaToken = 1
        let rightBraceToken = 2
        let rightBracketToken = 3
        let colonToken = 4
        let zeroToken = 5
        let oneToken = 6
        let twoToken = 7
        let aToken = 8
        let bToken = 9
        let xToken = 10
        let yToken = 11
        let zToken = 12
        let minusToken = 13
        let minusOneToken = 14
        let eosToken = 50

        let tokenToText: [Int: String] = [
            quoteToken: "\"",
            commaToken: ",",
            rightBraceToken: "}",
            rightBracketToken: "]",
            colonToken: ":",
            zeroToken: "0",
            oneToken: "1",
            twoToken: "2",
            aToken: "a",
            bToken: "b",
            xToken: "x",
            yToken: "y",
            zToken: "z",
            minusToken: "-",
            minusOneToken: "-1",
            eosToken: "<eos>",
        ]

        let textToTokens: [String: [Int]] = [
            "\"": [quoteToken],
            ",": [commaToken],
            "}": [rightBraceToken],
            "]": [rightBracketToken],
            ":": [colonToken],
            "0": [zeroToken],
            "1": [oneToken],
            "2": [twoToken],
            "a": [aToken],
            "b": [bToken],
            "x": [xToken],
            "y": [yToken],
            "z": [zToken],
            "-": [minusToken],
            "-1": [minusOneToken],
            "ab": [aToken, bToken],
        ]

        return (tokenToText, textToTokens)
    }

    /// The model can end `1` but not write `11`.
    @Test func integerStaysWithinItsRange() async throws {
        let maps = baseTokenMaps()
        let numberNode = GenerationSchema.NumberNode.integer(
            description: nil,
            bounds: Bounds<Int>(minimum: 0, maximum: 10)!
        )
        let schema = GenerationSchema.primitive(Int.self, node: .number(numberNode))
        let eosToken = 50
        let rightBraceToken = 2
        let oneToken = 6
        var backend = MockTokenBackend(
            tokenToText: maps.tokenToText,
            textToTokens: maps.textToTokens,
            eosToken: eosToken,
            endTokens: [eosToken],
            maximumTokens: 8,
            samplingQueue: [oneToken, rightBraceToken]
        )

        var generator = try ConstrainedJSONGenerator(backend: backend, schema: schema)
        #expect(try await generator.generate() == "1")

        backend.samplingQueue = [oneToken, oneToken]
        generator = try ConstrainedJSONGenerator(backend: backend, schema: schema)
        await #expect(throws: ConstrainedGenerationError.self) { try await generator.generate() }
    }

    @Test func patternMismatchThrows() async throws {
        let maps = baseTokenMaps()
        let stringNode = GenerationSchema.StringNode(
            description: nil,
            pattern: "^abc$",
            enumChoices: nil
        )
        let schema = GenerationSchema.primitive(String.self, node: .string(stringNode))
        let eosToken = 50
        let quoteToken = 0
        let xToken = 10
        let yToken = 11
        let zToken = 12
        let backend = MockTokenBackend(
            tokenToText: maps.tokenToText,
            textToTokens: maps.textToTokens,
            eosToken: eosToken,
            endTokens: [eosToken],
            maximumTokens: 8,
            samplingQueue: [xToken, yToken, zToken, quoteToken]
        )

        var generator = try ConstrainedJSONGenerator(backend: backend, schema: schema)
        do {
            _ = try await generator.generate()
            Issue.record("Expected pattern mismatch error.")
        } catch let error as ConstrainedGenerationError {
            guard case .patternMismatch = error else {
                Issue.record("Unexpected error: \(error).")
                return
            }
        }
    }

    @Test func emptyStringEnumProducesEmptyValue() async throws {
        let maps = baseTokenMaps()
        let stringNode = GenerationSchema.StringNode(
            description: nil,
            pattern: nil,
            enumChoices: ["", "a"]
        )
        let schema = GenerationSchema.primitive(String.self, node: .string(stringNode))
        let eosToken = 50
        let backend = MockTokenBackend(
            tokenToText: maps.tokenToText,
            textToTokens: maps.textToTokens,
            eosToken: eosToken,
            endTokens: [eosToken],
            maximumTokens: 5
        )

        var generator = try ConstrainedJSONGenerator(backend: backend, schema: schema)
        let result = try await generator.generate()
        #expect(result == "\"\"")
        #expect(generator.generatedTokenCount == 2)
    }

    @Test func usageCountsConsumedBudgetWhenForcedSyntaxExhaustsIt() async throws {
        let maps = baseTokenMaps()
        let schema = GenerationSchema.primitive(
            String.self,
            node: .string(.init(description: nil, pattern: nil, enumChoices: ["ab"]))
        )
        let backend = MockTokenBackend(
            tokenToText: maps.tokenToText,
            textToTokens: maps.textToTokens,
            eosToken: 50,
            endTokens: [50],
            maximumTokens: 3
        )
        var generator = try ConstrainedJSONGenerator(backend: backend, schema: schema)
        #expect(generator.generatedTokenCount == 0)
        do {
            _ = try await generator.generate()
            Issue.record("Expected token budget exhaustion")
        } catch ConstrainedGenerationError.tokenBudgetExceeded {
            // The failed closing quote consumes no additional token.
        }
        #expect(generator.generatedTokenCount == 3)
        #expect(backend.capture.decodedText == #""ab"#)
    }

    /// The tokens of "a" start the tokens of "ab". After "a", the closing quote (0) selects "a".
    @Test(arguments: [
        ([8, 0], #""a""#, 3),
        ([8, 9], #""ab""#, 4),
        ([10], #""x""#, 3),
    ])
    func modelChoosesAmongChoicesThatStartAlike(sampling: [Int], expected: String, tokenCount: Int) async throws {
        let maps = baseTokenMaps()
        let backend = MockTokenBackend(
            tokenToText: maps.tokenToText,
            textToTokens: maps.textToTokens,
            eosToken: 50,
            endTokens: [50],
            maximumTokens: 8,
            samplingQueue: sampling
        )
        let schema = GenerationSchema.primitive(
            String.self,
            node: .string(.init(description: nil, pattern: nil, enumChoices: ["a", "ab", "x"]))
        )
        var generator = try ConstrainedJSONGenerator(backend: backend, schema: schema)
        #expect(try await generator.generate() == expected)
        #expect(generator.generatedTokenCount == tokenCount)
    }

    @Test(arguments: [([0], #""""#), ([8], #""a""#)])
    func modelChoosesBetweenEmptyAndOtherChoices(sampling: [Int], expected: String) async throws {
        let maps = baseTokenMaps()
        let backend = MockTokenBackend(
            tokenToText: maps.tokenToText,
            textToTokens: maps.textToTokens,
            eosToken: 50,
            endTokens: [50],
            maximumTokens: 8,
            samplingQueue: sampling
        )
        let schema = GenerationSchema.primitive(
            String.self,
            node: .string(.init(description: nil, pattern: nil, enumChoices: ["", "a"]))
        )
        var generator = try ConstrainedJSONGenerator(backend: backend, schema: schema)
        #expect(try await generator.generate() == expected)
    }

    /// - Parameters:
    ///   - choice: A choice that JSON must escape.
    ///   - json: The JSON text of the choice, which is one token here.
    @Test(arguments: [
        ("5\" pipe", #"5\" pipe"#),
        (#"C:\new"#, #"C:\\new"#),
        ("one\ntwo", #"one\ntwo"#),
        ("a/b", "a/b"),
    ])
    func stringChoicesAreEscaped(choice: String, json: String) async throws {
        var maps = baseTokenMaps()
        maps.tokenToText[20] = json
        maps.textToTokens[json] = [20]
        maps.textToTokens[choice] = [20]
        for pattern in [nil, "^\(NSRegularExpression.escapedPattern(for: choice))$"] {
            let backend = MockTokenBackend(
                tokenToText: maps.tokenToText,
                textToTokens: maps.textToTokens,
                eosToken: 50,
                endTokens: [50],
                maximumTokens: 8,
                samplingQueue: [20]
            )
            let schema = GenerationSchema.primitive(
                String.self,
                node: .string(.init(description: nil, pattern: pattern, enumChoices: [choice, "x"]))
            )
            var generator = try ConstrainedJSONGenerator(backend: backend, schema: schema)
            let result = try await generator.generate()
            #expect(result == "\"\(json)\"")
            #expect(try String(GeneratedContent(json: result)) == choice)
        }
    }

    @Test(arguments: ["5\" pipe", #"C:\new"#, "one\ntwo", "a/b"])
    func propertyNamesAreEscaped(name: String) async throws {
        let choice = GenerationSchema.Node.string(.init(enumChoices: ["x"]))
        let root = GenerationSchema.Node.object(
            .init(description: nil, properties: [name: choice, "z": choice], required: [name, "z"])
        )
        let escapedName = try GenerationSchema.escapedForJSON(name)
        // Each character is a token, and the budget has room for the required structure only.
        let json = #"{"\#(escapedName)":"x","z":"x"}"#
        let texts = Array(Set(json + "]")).map(String.init).sorted()
        var backend = MockTokenBackend(
            tokenToText: Dictionary(uniqueKeysWithValues: texts.enumerated().map { ($0.offset, $0.element) }),
            eosToken: 50,
            endTokens: [],
            maximumTokens: json.count
        )
        func tokens(_ text: String) -> [Int] { text.compactMap { texts.firstIndex(of: String($0)) } }
        for text in [escapedName, "z"].flatMap({ [#""\#($0)":"#, #","\#($0)":"#] }) {
            backend.textToTokens[text] = tokens(text)
        }
        // The model writes the names. The generator writes the braces and the values' quotation marks.
        backend.samplingQueue = tokens(#""\#(escapedName)":x,"z":x"#)
        var generator = try ConstrainedJSONGenerator(backend: backend, schema: GenerationSchema(root: root, defs: [:]))
        let result = try await generator.generate()
        #expect(result == json)
        #expect(backend.capture.decodedText == json)
        #expect(try JSONDecoder().decode([String: String].self, from: Data(result.utf8)) == [name: "x", "z": "x"])
    }

    @Test func eosStopsGenerationAndReturnsPartialOutput() async throws {
        let maps = baseTokenMaps()
        let stringNode = GenerationSchema.StringNode(
            description: nil,
            pattern: nil,
            enumChoices: nil
        )
        let schema = GenerationSchema.primitive(String.self, node: .string(stringNode))
        let eosToken = 50
        let aToken = 8
        let backend = MockTokenBackend(
            tokenToText: maps.tokenToText,
            textToTokens: maps.textToTokens,
            eosToken: eosToken,
            endTokens: [eosToken],
            maximumTokens: 4,
            samplingQueue: [aToken, eosToken]
        )

        var generator = try ConstrainedJSONGenerator(backend: backend, schema: schema)
        let result = try await generator.generate()
        #expect(result == "\"a")
        #expect(generator.generatedTokenCount == 2)
    }

    @Test func multiTokenStructuralEncodingThrows() throws {
        var maps = baseTokenMaps()
        let eosToken = 50
        maps.textToTokens[","] = [1, 1]
        let stringNode = GenerationSchema.StringNode(
            description: nil,
            pattern: nil,
            enumChoices: nil
        )
        let schema = GenerationSchema.primitive(String.self, node: .string(stringNode))

        do {
            _ = try ConstrainedJSONGenerator(
                backend: MockTokenBackend(
                    tokenToText: maps.tokenToText,
                    textToTokens: maps.textToTokens,
                    eosToken: eosToken,
                    endTokens: [eosToken],
                    maximumTokens: 4
                ),
                schema: schema
            )
            Issue.record("Expected unsupported tokenizer error.")
        } catch let error as ConstrainedGenerationError {
            guard case .unsupportedTokenizer = error else {
                Issue.record("Unexpected error: \(error).")
                return
            }
        }
    }

    @Test func outputMatchesDecodedTokens() async throws {
        let maps = baseTokenMaps()
        let stringNode = GenerationSchema.StringNode(
            description: nil,
            pattern: nil,
            enumChoices: nil
        )
        let schema = GenerationSchema.primitive(String.self, node: .string(stringNode))
        let eosToken = 50
        let quoteToken = 0
        let aToken = 8
        let backend = MockTokenBackend(
            tokenToText: maps.tokenToText,
            textToTokens: maps.textToTokens,
            eosToken: eosToken,
            endTokens: [eosToken],
            maximumTokens: 4,
            samplingQueue: [aToken, quoteToken]
        )
        let capture = backend.capture

        var generator = try ConstrainedJSONGenerator(backend: backend, schema: schema)
        let result = try await generator.generate()
        #expect(result == capture.decodedText)
    }

    @Test func negativeIntegerWithinRange() async throws {
        let maps = baseTokenMaps()
        let numberNode = GenerationSchema.NumberNode.integer(
            description: nil,
            bounds: Bounds<Int>(minimum: -10, maximum: 0)!
        )
        let schema = GenerationSchema.primitive(Int.self, node: .number(numberNode))
        let eosToken = 50
        let minusOneToken = 14
        let rightBraceToken = 2
        let backend = MockTokenBackend(
            tokenToText: maps.tokenToText,
            textToTokens: maps.textToTokens,
            eosToken: eosToken,
            endTokens: [eosToken],
            maximumTokens: 6,
            samplingQueue: [minusOneToken, rightBraceToken]
        )

        var generator = try ConstrainedJSONGenerator(backend: backend, schema: schema)
        let result = try await generator.generate()
        #expect(result == "-1")
    }

    /// The model can end `1` but not write `2`.
    @Test func decimalStaysWithinItsRange() async throws {
        let maps = baseTokenMaps()
        let numberNode = GenerationSchema.NumberNode.floatingPoint(
            description: nil,
            bounds: Bounds<Double>(minimum: nil, maximum: 1)!
        )
        let schema = GenerationSchema.primitive(Double.self, node: .number(numberNode))
        let eosToken = 50
        let oneToken = 6
        let twoToken = 7
        let rightBraceToken = 2
        var backend = MockTokenBackend(
            tokenToText: maps.tokenToText,
            textToTokens: maps.textToTokens,
            eosToken: eosToken,
            endTokens: [eosToken],
            maximumTokens: 6,
            samplingQueue: [oneToken, rightBraceToken]
        )

        var generator = try ConstrainedJSONGenerator(backend: backend, schema: schema)
        #expect(try await generator.generate() == "1")

        backend.samplingQueue = [twoToken]
        generator = try ConstrainedJSONGenerator(backend: backend, schema: schema)
        await #expect(throws: ConstrainedGenerationError.self) { try await generator.generate() }
    }

    @Test func tokenBudgetExceededThrows() async throws {
        let maps = baseTokenMaps()
        let stringNode = GenerationSchema.StringNode(
            description: nil,
            pattern: nil,
            enumChoices: ["a"]
        )
        let schema = GenerationSchema.primitive(String.self, node: .string(stringNode))
        let eosToken = 50
        let backend = MockTokenBackend(
            tokenToText: maps.tokenToText,
            textToTokens: maps.textToTokens,
            eosToken: eosToken,
            endTokens: [eosToken],
            maximumTokens: 0
        )

        var generator = try ConstrainedJSONGenerator(backend: backend, schema: schema)
        do {
            _ = try await generator.generate()
            Issue.record("Expected token budget exceeded error.")
        } catch let error as ConstrainedGenerationError {
            guard case .tokenBudgetExceeded = error else {
                Issue.record("Unexpected error: \(error).")
                return
            }
        }
    }

    @Test func anyOfSingleVariantUsesOnlyChoice() async throws {
        let maps = baseTokenMaps()
        let stringNode = GenerationSchema.StringNode(
            description: nil,
            pattern: nil,
            enumChoices: ["a"]
        )
        let schema = GenerationSchema.primitive(
            String.self,
            node: .anyOf([.string(stringNode)])
        )
        let eosToken = 50
        let backend = MockTokenBackend(
            tokenToText: maps.tokenToText,
            textToTokens: maps.textToTokens,
            eosToken: eosToken,
            endTokens: [eosToken],
            maximumTokens: 4
        )

        var generator = try ConstrainedJSONGenerator(backend: backend, schema: schema)
        let result = try await generator.generate()
        #expect(result == "\"a\"")
    }

    @Test func multiTokenQuoteEncodingThrows() throws {
        var maps = baseTokenMaps()
        let eosToken = 50
        maps.textToTokens["\""] = [0, 0]
        let stringNode = GenerationSchema.StringNode(
            description: nil,
            pattern: nil,
            enumChoices: nil
        )
        let schema = GenerationSchema.primitive(String.self, node: .string(stringNode))

        do {
            _ = try ConstrainedJSONGenerator(
                backend: MockTokenBackend(
                    tokenToText: maps.tokenToText,
                    textToTokens: maps.textToTokens,
                    eosToken: eosToken,
                    endTokens: [eosToken],
                    maximumTokens: 4
                ),
                schema: schema
            )
            Issue.record("Expected unsupported tokenizer error.")
        } catch let error as ConstrainedGenerationError {
            guard case .unsupportedTokenizer = error else {
                Issue.record("Unexpected error: \(error).")
                return
            }
        }
    }

    @Test func invalidArrayBoundsThrows() async throws {
        let maps = baseTokenMaps()
        let arrayNode = GenerationSchema.ArrayNode(
            description: nil,
            items: .string(.init()),
            minItems: 3,
            maxItems: 1
        )
        let schema = GenerationSchema.primitive([String].self, node: .array(arrayNode))
        let eosToken = 50
        let backend = MockTokenBackend(
            tokenToText: maps.tokenToText,
            textToTokens: maps.textToTokens,
            eosToken: eosToken,
            endTokens: [eosToken],
            maximumTokens: 6
        )

        var generator = try ConstrainedJSONGenerator(backend: backend, schema: schema)
        do {
            _ = try await generator.generate()
            Issue.record("Expected invalid array bounds error.")
        } catch let error as ConstrainedGenerationError {
            guard case .invalidArrayBounds = error else {
                Issue.record("Unexpected error: \(error).")
                return
            }
        }
    }

    // MARK: - Model-driven array length

    @Test func arrayLengthIsChosenBySamplingNotBudget() async throws {
        let maps = baseTokenMaps()
        let arrayNode = GenerationSchema.ArrayNode(
            description: nil,
            items: .string(.init(enumChoices: ["a"])),
            minItems: 1,
            maxItems: 3
        )
        let schema = GenerationSchema.primitive([String].self, node: .array(arrayNode))
        let eosToken = 50
        let aToken = 8
        let rightBracket = 3

        // minItems=1 forces first element; model then closes (length 1), not budget-derived 3.
        // With maximumTokens 17 the old formula was minItems + (17 % 3) = 3.
        let backend = MockTokenBackend(
            tokenToText: maps.tokenToText,
            textToTokens: maps.textToTokens,
            eosToken: eosToken,
            endTokens: [eosToken],
            maximumTokens: 17,
            samplingQueue: [
                aToken,  // first "a"
                rightBracket,  // close after 1 (`,` would continue)
            ]
        )

        var generator = try ConstrainedJSONGenerator(backend: backend, schema: schema)
        let result = try await generator.generate()
        #expect(result == "[\"a\"]")
    }

    @Test func arrayLengthVariesWithSamplingQueue() async throws {
        let maps = baseTokenMaps()
        let arrayNode = GenerationSchema.ArrayNode(
            description: nil,
            items: .string(.init(enumChoices: ["a"])),
            minItems: 1,
            maxItems: 3
        )
        let schema = GenerationSchema.primitive([String].self, node: .array(arrayNode))
        let eosToken = 50
        let aToken = 8
        let comma = 1
        let rightBracket = 3

        // Emit two elements then close — different length than the previous test.
        let backend = MockTokenBackend(
            tokenToText: maps.tokenToText,
            textToTokens: maps.textToTokens,
            eosToken: eosToken,
            endTokens: [eosToken],
            maximumTokens: 64,
            samplingQueue: [
                aToken,  // "a"
                comma,  // continue
                aToken,  // "a"
                rightBracket,  // close
            ]
        )

        var generator = try ConstrainedJSONGenerator(backend: backend, schema: schema)
        let result = try await generator.generate()
        #expect(result == "[\"a\",\"a\"]")
    }

    @Test func arrayRespectsMaxItems() async throws {
        let maps = baseTokenMaps()
        let arrayNode = GenerationSchema.ArrayNode(
            description: nil,
            items: .string(.init(enumChoices: ["a"])),
            minItems: 1,
            maxItems: 2
        )
        let schema = GenerationSchema.primitive([String].self, node: .array(arrayNode))
        let eosToken = 50
        let aToken = 8
        let comma = 1

        // Model always continues; generator must still stop at maxItems=2.
        let backend = MockTokenBackend(
            tokenToText: maps.tokenToText,
            textToTokens: maps.textToTokens,
            eosToken: eosToken,
            endTokens: [eosToken],
            maximumTokens: 64,
            samplingQueue: [
                aToken,
                comma,
                aToken,
                // further commas would be illegal once max is reached — close is forced
            ]
        )

        var generator = try ConstrainedJSONGenerator(backend: backend, schema: schema)
        let result = try await generator.generate()
        #expect(result == "[\"a\",\"a\"]")
    }

    @Test func arrayRespectsMinItemsBeforeClose() async throws {
        let maps = baseTokenMaps()
        let arrayNode = GenerationSchema.ArrayNode(
            description: nil,
            items: .string(.init(enumChoices: ["a"])),
            minItems: 2,
            maxItems: 4
        )
        let schema = GenerationSchema.primitive([String].self, node: .array(arrayNode))
        let eosToken = 50
        let aToken = 8
        let rightBracket = 3

        // After first element, `]` is not offered — only forced `,` + second element, then close.
        let backend = MockTokenBackend(
            tokenToText: maps.tokenToText,
            textToTokens: maps.textToTokens,
            eosToken: eosToken,
            endTokens: [eosToken],
            maximumTokens: 64,
            samplingQueue: [
                aToken,  // first
                // no close offered here — comma is emitted forcibly
                aToken,  // second (satisfies minItems)
                rightBracket,  // model closes
            ]
        )

        var generator = try ConstrainedJSONGenerator(backend: backend, schema: schema)
        let result = try await generator.generate()
        #expect(result == "[\"a\",\"a\"]")
    }

    @Test func emptyArrayWhenModelClosesImmediately() async throws {
        let maps = baseTokenMaps()
        let arrayNode = GenerationSchema.ArrayNode(
            description: nil,
            items: .string(.init(enumChoices: ["a"])),
            minItems: nil,
            maxItems: nil
        )
        let schema = GenerationSchema.primitive([String].self, node: .array(arrayNode))
        let eosToken = 50
        let rightBracket = 3

        let backend = MockTokenBackend(
            tokenToText: maps.tokenToText,
            textToTokens: maps.textToTokens,
            eosToken: eosToken,
            endTokens: [eosToken],
            maximumTokens: 64,
            samplingQueue: [rightBracket]
        )

        var generator = try ConstrainedJSONGenerator(backend: backend, schema: schema)
        let result = try await generator.generate()
        #expect(result == "[]")
    }

    @Test func emptyArrayProbeAdmitsMergedTokens() async throws {
        var maps = baseTokenMaps()
        // Byte-pair vocabularies carry the item start and the close on merged tokens.
        let spacedBracket = 60
        let quoteA = 61
        maps.tokenToText[spacedBracket] = " ]"
        maps.tokenToText[quoteA] = "\"a"
        let arrayNode = GenerationSchema.ArrayNode(
            description: nil,
            items: .string(.init(enumChoices: ["a"])),
            minItems: nil,
            maxItems: 1
        )
        let schema = GenerationSchema.primitive([String].self, node: .array(arrayNode))
        let eosToken = 50

        // The probe must offer the whitespace-prefixed close, and choosing it closes the array.
        let closing = MockTokenBackend(
            tokenToText: maps.tokenToText,
            textToTokens: maps.textToTokens,
            eosToken: eosToken,
            endTokens: [eosToken],
            maximumTokens: 64,
            samplingQueue: [spacedBracket]
        )
        var closingGenerator = try ConstrainedJSONGenerator(backend: closing, schema: schema)
        #expect(try await closingGenerator.generate() == "[]")

        // The probe must offer the merged item start, and choosing it fills the array.
        let filling = MockTokenBackend(
            tokenToText: maps.tokenToText,
            textToTokens: maps.textToTokens,
            eosToken: eosToken,
            endTokens: [eosToken],
            maximumTokens: 64,
            samplingQueue: [quoteA]
        )
        var fillingGenerator = try ConstrainedJSONGenerator(backend: filling, schema: schema)
        #expect(try await fillingGenerator.generate() == "[\"a\"]")
    }

    @Test func arrayTruncatesUnderBudgetPressure() async throws {
        let maps = baseTokenMaps()
        let arrayNode = GenerationSchema.ArrayNode(
            description: nil,
            items: .string(.init(enumChoices: ["a"])),
            minItems: 1,
            maxItems: 8
        )
        let schema = GenerationSchema.primitive([String].self, node: .array(arrayNode))
        let eosToken = 50
        let aToken = 8
        let comma = 1

        // Mock maps encode `]` / `"` / `a` but not `[`, so the opening bracket is free.
        // Each element costs 3 tokens (`"`, `a`, `"`).
        // With budget 7, remaining after the first element is 4, and another one with its comma
        // and `]` needs 5 → force-close. Sampling queue would happily continue with `,`.
        let backend = MockTokenBackend(
            tokenToText: maps.tokenToText,
            textToTokens: maps.textToTokens,
            eosToken: eosToken,
            endTokens: [eosToken],
            maximumTokens: 7,
            samplingQueue: [
                aToken,
                comma,  // would continue if offered — must not be consumed if we truncate
                aToken,
            ]
        )

        var generator = try ConstrainedJSONGenerator(backend: backend, schema: schema)
        let result = try await generator.generate()
        // Force-close after satisfying minItems under budget pressure.
        #expect(result == "[\"a\"]")
    }

    // MARK: - Model-driven optional object properties

    private func objectTokenMaps() -> (
        tokenToText: [Int: String],
        textToTokens: [String: [Int]]
    ) {
        // Structural + single-letter keys so `"x":` / `,"y":` tokenize without collisions.
        var maps = baseTokenMaps()
        maps.tokenToText[15] = "{"
        maps.textToTokens["{"] = [15]
        let quote = 0
        let comma = 1
        let colon = 4
        let x = 10
        let y = 11
        let z = 12
        maps.textToTokens["\"x\":"] = [quote, x, quote, colon]
        maps.textToTokens["\"y\":"] = [quote, y, quote, colon]
        maps.textToTokens["\"z\":"] = [quote, z, quote, colon]
        maps.textToTokens[",\"x\":"] = [comma, quote, x, quote, colon]
        maps.textToTokens[",\"y\":"] = [comma, quote, y, quote, colon]
        maps.textToTokens[",\"z\":"] = [comma, quote, z, quote, colon]
        return maps
    }

    private func allOptionalObjectSchema() -> GenerationSchema {
        let stringNode = GenerationSchema.Node.string(.init(enumChoices: ["a"]))
        let objectNode = GenerationSchema.ObjectNode(
            description: nil,
            properties: [
                "x": stringNode,
                "y": stringNode,
                "z": stringNode,
            ],
            required: []
        )
        // Type argument is unused; only the node shapes generation.
        return GenerationSchema.primitive(String.self, node: .object(objectNode))
    }

    @Test func optionalObjectKeysAreChosenBySamplingNotNameHash() async throws {
        let maps = objectTokenMaps()
        let schema = allOptionalObjectSchema()
        let eosToken = 50
        let quote = 0
        let y = 11
        let aToken = 8
        let colon = 4
        let rightBrace = 2

        // Open with "y": (not lexicographically first), value "a", then close — leave x/z out.
        // generateChoice samples every token of the chosen property-start and the enum value.
        let backend = MockTokenBackend(
            tokenToText: maps.tokenToText,
            textToTokens: maps.textToTokens,
            eosToken: eosToken,
            endTokens: [eosToken],
            maximumTokens: 64,
            samplingQueue: [
                quote, y, quote, colon,  // "y":
                aToken,  // enum value "a"
                rightBrace,  // close
            ]
        )

        var generator = try ConstrainedJSONGenerator(backend: backend, schema: schema)
        let result = try await generator.generate()
        #expect(result == #"{"y":"a"}"#)
        #expect(!result.contains("\"x\""))
        #expect(!result.contains("\"z\""))
    }

    @Test func optionalObjectKeysVaryWithSamplingQueue() async throws {
        let maps = objectTokenMaps()
        let schema = allOptionalObjectSchema()
        let eosToken = 50
        let quote = 0
        let x = 10
        let z = 12
        let aToken = 8
        let comma = 1
        let colon = 4
        let rightBrace = 2

        // Emit x then z (skip y) — different key set than the previous test.
        let backend = MockTokenBackend(
            tokenToText: maps.tokenToText,
            textToTokens: maps.textToTokens,
            eosToken: eosToken,
            endTokens: [eosToken],
            maximumTokens: 64,
            samplingQueue: [
                quote, x, quote, colon,  // "x":
                aToken,  // "a"
                comma, quote, z, quote, colon,  // ,"z":
                aToken,  // "a"
                rightBrace,
            ]
        )

        var generator = try ConstrainedJSONGenerator(backend: backend, schema: schema)
        let result = try await generator.generate()
        #expect(result == #"{"x":"a","z":"a"}"#)
        #expect(!result.contains("\"y\""))
    }

    @Test func requiredObjectKeysMustBeEmittedBeforeClose() async throws {
        let maps = objectTokenMaps()
        let stringNode = GenerationSchema.Node.string(.init(enumChoices: ["a"]))
        let objectNode = GenerationSchema.ObjectNode(
            description: nil,
            properties: [
                "x": stringNode,
                "y": stringNode,
            ],
            required: ["x"]
        )
        let schema = GenerationSchema.primitive(String.self, node: .object(objectNode))
        let eosToken = 50
        let quote = 0
        let x = 10
        let aToken = 8
        let colon = 4
        let rightBrace = 2

        // "}" is not among candidates until required "x" is emitted.
        let backend = MockTokenBackend(
            tokenToText: maps.tokenToText,
            textToTokens: maps.textToTokens,
            eosToken: eosToken,
            endTokens: [eosToken],
            maximumTokens: 64,
            samplingQueue: [
                quote, x, quote, colon,
                aToken,
                rightBrace,
            ]
        )

        var generator = try ConstrainedJSONGenerator(backend: backend, schema: schema)
        let result = try await generator.generate()
        #expect(result == #"{"x":"a"}"#)
        #expect(generator.generatedTokenCount == backend.capture.tokens.count)
        #expect(generator.generatedTokenCount == 9)
    }

    @Test func emptyObjectWhenModelClosesImmediately() async throws {
        let maps = objectTokenMaps()
        let schema = allOptionalObjectSchema()
        let eosToken = 50
        let rightBrace = 2

        let backend = MockTokenBackend(
            tokenToText: maps.tokenToText,
            textToTokens: maps.textToTokens,
            eosToken: eosToken,
            endTokens: [eosToken],
            maximumTokens: 64,
            samplingQueue: [rightBrace]
        )

        var generator = try ConstrainedJSONGenerator(backend: backend, schema: schema)
        let result = try await generator.generate()
        #expect(result == "{}")
        #expect(generator.generatedTokenCount == 2)
    }

    // MARK: - Tokens that decode with a leading space

    /// Token maps like a SentencePiece vocabulary that adds a leading space:
    /// the first piece of each text decodes with one.
    private func spacedTokenMaps() -> (tokenToText: [Int: String], textToTokens: [String: [Int]]) {
        var maps = objectTokenMaps()
        maps.tokenToText[0] = " \""
        maps.tokenToText[1] = " ,"
        maps.tokenToText[2] = " }"
        maps.tokenToText[3] = " ]"
        maps.tokenToText[8] = " a"
        maps.tokenToText[15] = " {"
        maps.textToTokens["["] = [17]
        maps.tokenToText[17] = " ["
        return maps
    }

    @Test func objectKeysAndCloseCanDecodeWithLeadingSpaces() async throws {
        let maps = spacedTokenMaps()
        let backend = MockTokenBackend(
            tokenToText: maps.tokenToText,
            textToTokens: maps.textToTokens,
            eosToken: 50,
            endTokens: [50],
            maximumTokens: 64,
            samplingQueue: [0, 10, 0, 4, 8, 1, 0, 12, 0, 4, 8, 2]  // "x":"a","z":"a"}
        )
        var generator = try ConstrainedJSONGenerator(backend: backend, schema: allOptionalObjectSchema())
        #expect(try await generator.generate() == #"{"x":"a","z":"a"}"#)
    }

    @Test func arrayCloseCanDecodeWithLeadingSpace() async throws {
        let maps = spacedTokenMaps()
        let array = GenerationSchema.ArrayNode(
            description: nil,
            items: .string(.init(enumChoices: ["a"])),
            minItems: 1,
            maxItems: 4
        )
        let backend = MockTokenBackend(
            tokenToText: maps.tokenToText,
            textToTokens: maps.textToTokens,
            eosToken: 50,
            endTokens: [50],
            maximumTokens: 64,
            samplingQueue: [8, 1, 8, 3]  // "a","a"]
        )
        var generator = try ConstrainedJSONGenerator(
            backend: backend,
            schema: .primitive([String].self, node: .array(array))
        )
        #expect(try await generator.generate() == #"["a","a"]"#)
    }

    @Test func freeStringDecodesItsTokensTogether() async throws {
        let maps = baseTokenMaps()
        var backend = MockTokenBackend(
            tokenToText: maps.tokenToText,
            textToTokens: maps.textToTokens,
            eosToken: 50,
            endTokens: [50],
            maximumTokens: 64,
            samplingQueue: [8, 9, 0]  // ab"
        )
        // Like a decoder that strips the leading space of the whole text, not of each token.
        backend.decodeTogether = { tokens in
            let pieces = [0: " \"", 8: "a", 9: " b"]
            return String(tokens.map { pieces[$0]! }.joined().drop { $0 == " " })
        }
        var generator = try ConstrainedJSONGenerator(backend: backend, schema: String.generationSchema)
        #expect(try await generator.generate() == #""a b""#)
    }

    // MARK: - Discriminated unions

    /// A union like the schema of an enumeration with associated values:
    /// case `a` has the property `x`, and case `b` has the property `y`.
    private func discriminatedUnionSchema() -> GenerationSchema {
        func caseNode(_ type: String, property: String) -> GenerationSchema.Node {
            .object(
                GenerationSchema.ObjectNode(
                    description: nil,
                    properties: [
                        "type": .string(.init(enumChoices: [type], isConstant: true)),
                        property: .string(.init(enumChoices: ["a"])),
                    ],
                    required: ["type", property]
                )
            )
        }
        return GenerationSchema(
            root: .anyOf([.ref("A"), .ref("B")]),
            defs: ["A": caseNode("a", property: "x"), "B": caseNode("b", property: "y")]
        )
    }

    /// Generates the union of `discriminatedUnionSchema()`, sampling the tokens in `queue`.
    private func generateDiscriminatedUnion(
        sampling queue: (_ token: (String) -> Int) -> [Int]
    ) async throws -> (result: String, generatedTokens: Int, decodedTokens: Int) {
        var maps = objectTokenMaps()
        let typeToken = 16
        maps.tokenToText[typeToken] = "type"
        maps.textToTokens["\"type\":"] = [0, typeToken, 0, 4]
        maps.textToTokens[",\"type\":"] = [1, 0, typeToken, 0, 4]
        let tokens = maps.textToTokens
        let backend = MockTokenBackend(
            tokenToText: maps.tokenToText,
            textToTokens: maps.textToTokens,
            eosToken: 50,
            endTokens: [50],
            maximumTokens: 64,
            samplingQueue: queue { tokens[$0]![0] }
        )
        var generator = try ConstrainedJSONGenerator(backend: backend, schema: discriminatedUnionSchema())
        let result = try await generator.generate()
        return (result, generator.generatedTokenCount, backend.capture.tokens.count)
    }

    @Test(arguments: [("a", "x"), ("b", "y")])
    func modelChoosesTheObjectOfADiscriminatedUnion(_ type: String, _ property: String) async throws {
        // `{"type":` is forced; the model chooses the value of `type`, then the case's property.
        let (result, generated, decoded) = try await generateDiscriminatedUnion { token in
            [token(type), token(","), token("\""), token(property), token("\""), token(":"), token("a")]
        }
        #expect(result == #"{"type":"\#(type)","\#(property)":"a"}"#)
        #expect(generated == decoded)
    }

    /// Unlike other unions, whose keys come in the order the model writes them,
    /// the object of an enumeration case starts with its `type`.
    @Test func caseTypeComesBeforeTheOtherKeys() async throws {
        await #expect(throws: ConstrainedGenerationError.self) {
            try await generateDiscriminatedUnion { token in
                [token("\""), token("y"), token("\""), token(":"), token("a")]
            }
        }
    }

    // MARK: - Decimal / number token mask

    private func numberTokenMaps() -> (
        tokenToText: [Int: String],
        textToTokens: [String: [Int]]
    ) {
        var maps = baseTokenMaps()
        let dotToken = 20
        maps.tokenToText[dotToken] = "."
        maps.textToTokens["."] = [dotToken]
        return maps
    }

    @Test func repeatedInitializationReusesAllTokenSets() throws {
        var maps = numberTokenMaps()
        maps.tokenToText[1000] = "<cache-reuse-eos>"
        let backend = MockTokenBackend(
            tokenToText: maps.tokenToText,
            textToTokens: maps.textToTokens,
            eosToken: 1000,
            endTokens: [1000],
            maximumTokens: 64
        )
        let schema = String.generationSchema
        let cache = StructuredGenerationTokenCache()

        _ = try ConstrainedJSONGenerator(backend: backend, schema: schema, tokenCache: cache)
        let coldTextCalls = backend.capture.tokenTextCalls
        let coldSpecialCalls = backend.capture.specialTokenCalls
        #expect(coldTextCalls == backend.vocabSize)
        #expect(coldSpecialCalls == backend.vocabSize)

        _ = try ConstrainedJSONGenerator(backend: backend, schema: schema, tokenCache: cache)
        #expect(backend.capture.tokenTextCalls == coldTextCalls)
        #expect(backend.capture.specialTokenCalls == coldSpecialCalls)
    }

    @Test(arguments: ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ".", "-"])
    func numericTokenCachesDistinguishTokenMappings(numericText: String) async throws {
        let numberNode: GenerationSchema.NumberNode =
            numericText != "."
            ? .integer(description: nil, bounds: .unbounded)
            : .floatingPoint(description: nil, bounds: .unbounded)
        let schema = GenerationSchema.primitive(Double.self, node: .number(numberNode))
        let output = numericText == "." ? "1.0" : numericText == "-" ? "-1" : numericText

        // Both vocabularies have identical original samples. Moving every numeric
        // token preserves even the ordered numeric sample texts. Each loaded
        // tokenizer must own a separate cache.
        for offset in [60, 80] {
            var maps = baseTokenMaps()
            maps.tokenToText = maps.tokenToText.filter { !$0.value.contains(where: { "0123456789-".contains($0) }) }
            for (index, text) in ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ".", "-"].enumerated() {
                maps.tokenToText[offset + index] = text
                maps.textToTokens[text] = [offset + index]
            }
            maps.tokenToText[200] = "<numeric-mapping-eos>"
            let queue = output.flatMap { maps.textToTokens[String($0)] ?? [] } + [2]
            let backend = MockTokenBackend(
                tokenToText: maps.tokenToText,
                textToTokens: maps.textToTokens,
                eosToken: 200,
                endTokens: [200],
                maximumTokens: 64,
                samplingQueue: queue
            )
            var generator = try ConstrainedJSONGenerator(
                backend: backend,
                schema: schema,
                tokenCache: StructuredGenerationTokenCache()
            )
            #expect(try await generator.generate() == output)
        }
    }

    @Test func numericTokenCachesDistinguishSpecialTokens() async throws {
        var maps = numberTokenMaps()
        maps.tokenToText[300] = "<numeric-special-eos>"
        let numberNode = GenerationSchema.NumberNode.integer(description: nil, bounds: .unbounded)
        let schema = GenerationSchema.primitive(Int.self, node: .number(numberNode))
        var backend = MockTokenBackend(
            tokenToText: maps.tokenToText,
            textToTokens: maps.textToTokens,
            specialTokens: [6],
            eosToken: 300,
            endTokens: [300],
            maximumTokens: 64,
            samplingQueue: [6, 2]
        )
        _ = try ConstrainedJSONGenerator(backend: backend, schema: schema, tokenCache: StructuredGenerationTokenCache())

        backend.specialTokens = []
        var generator = try ConstrainedJSONGenerator(
            backend: backend,
            schema: schema,
            tokenCache: StructuredGenerationTokenCache()
        )
        #expect(try await generator.generate() == "1")
    }

    @Test func decimalNumberEmitsStandaloneDot() async throws {
        // Qwen2.5-style tokenization of 473.00 is 4 7 3 . 0 0. Standalone `.` must be
        // in the decimal mask; otherwise the model cannot place the point and pads digits
        // until the token cap (re-serialized as e+31 after Double conversion).
        var maps = numberTokenMaps()
        maps.tokenToText[30] = "4"
        maps.tokenToText[31] = "7"
        maps.tokenToText[32] = "3"
        maps.textToTokens["4"] = [30]
        maps.textToTokens["7"] = [31]
        maps.textToTokens["3"] = [32]
        let numberNode = GenerationSchema.NumberNode.floatingPoint(description: nil, bounds: .unbounded)
        let schema = GenerationSchema.primitive(Double.self, node: .number(numberNode))
        let eosToken = 50
        let fourToken = 30
        let sevenToken = 31
        let threeToken = 32
        let dotToken = 20
        let zeroToken = 5
        let rightBrace = 2

        let backend = MockTokenBackend(
            tokenToText: maps.tokenToText,
            textToTokens: maps.textToTokens,
            eosToken: eosToken,
            endTokens: [eosToken],
            maximumTokens: 64,
            samplingQueue: [
                fourToken, sevenToken, threeToken,  // 473
                dotToken, zeroToken, zeroToken,  // .00
                rightBrace,  // terminate
            ]
        )

        var generator = try ConstrainedJSONGenerator(backend: backend, schema: schema)
        let result = try await generator.generate()
        #expect(result == "473.00")
    }

    @Test func standaloneMinusIsAllowedInIntegerMask() async throws {
        // Standalone `-` then digit, as BPE tokenizers encode negatives.
        let maps = baseTokenMaps()
        let numberNode = GenerationSchema.NumberNode.integer(
            description: nil,
            bounds: Bounds<Int>(minimum: -10, maximum: 0)!
        )
        let schema = GenerationSchema.primitive(Int.self, node: .number(numberNode))
        let eosToken = 50
        let minusToken = 13
        let oneToken = 6
        let rightBrace = 2

        let backend = MockTokenBackend(
            tokenToText: maps.tokenToText,
            textToTokens: maps.textToTokens,
            eosToken: eosToken,
            endTokens: [eosToken],
            maximumTokens: 8,
            samplingQueue: [minusToken, oneToken, rightBrace]
        )

        var generator = try ConstrainedJSONGenerator(backend: backend, schema: schema)
        let result = try await generator.generate()
        #expect(result == "-1")
    }
}
