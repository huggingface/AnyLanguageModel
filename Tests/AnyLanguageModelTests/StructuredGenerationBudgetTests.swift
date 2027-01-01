import Foundation
import Testing

@testable import AnyLanguageModel

struct StructuredGenerationBudgetTests {
    private let freeString = GenerationSchema.Node.string(.init(description: nil, pattern: nil, enumChoices: nil))

    /// A string that takes `count` tokens and its quotation marks.
    private func constant(_ count: Int) -> GenerationSchema.Node {
        .string(.init(enumChoices: [text("c", count)]))
    }

    private func text(_ letter: String, _ count: Int) -> String { String(repeating: letter, count: count) }

    private func object(
        _ properties: [String: GenerationSchema.Node],
        required: Set<String>? = nil
    ) -> GenerationSchema.Node {
        .object(.init(description: nil, properties: properties, required: required ?? Set(properties.keys)))
    }

    private func array(of items: GenerationSchema.Node) -> GenerationSchema.Node { .array(.init(items: items)) }

    /// Generates JSON with a model that samples the lowest token it may.
    ///
    /// It prefers a longer string to a closing quotation mark, another item to `]`,
    /// another key to `}`, the keys `x`, `p`, `u`, `v`, and `y` in that order, and an object to `null`.
    /// Each key takes one token with the punctuation around it,
    /// and a free string goes on for `stringLength` tokens or until its limit.
    private func generateWithLowestTokens(
        _ root: GenerationSchema.Node,
        defs: [String: GenerationSchema.Node] = [:],
        budget: Int,
        stringLength: Int = .max
    ) async throws -> (json: String, tokenCount: Int) {
        let texts = [
            "a", "\"", ",", "[", "{", "f", "al", "se", "true", "null", "c",
            "\"x\":", ",\"x\":", "\"p\":", ",\"p\":", "\"u\":", ",\"u\":", "\"v\":", ",\"v\":", "\"y\":", ",\"y\":",
            "}", "]", ":",
        ]
        let backend = TextBackend(texts: texts, budget: budget) { allowed, decoded in
            let isLongEnough = decoded.reversed().prefix { $0 == "a" }.count >= stringLength
            return isLongEnough && allowed.contains(1) ? 1 : allowed.min()
        }
        var generator = try ConstrainedJSONGenerator(
            backend: backend,
            schema: GenerationSchema(root: root, defs: defs)
        )
        return try await (generator.generate(), generator.generatedTokenCount)
    }

    /// `GeneratedContent` completes JSON that is cut, so this is stricter.
    private func parse(_ json: String) throws { _ = try JSONSerialization.jsonObject(with: Data(json.utf8)) }

    /// Generates JSON with a model that writes `target`, whose words and other characters take a token each.
    private func generate(
        _ target: String,
        root: GenerationSchema.Node,
        budget: Int
    ) async throws -> (json: String, tokenCount: Int) {
        var generator = try ConstrainedJSONGenerator(
            backend: TextBackend(writing: target, budget: budget),
            schema: GenerationSchema(root: root, defs: [:])
        )
        return try await (generator.generate(), generator.generatedTokenCount)
    }

    // MARK: - Schemas that contain themselves

    /// The largest number of arrays and objects that are open at one place.
    private func nesting(of json: String) -> Int {
        var open = 0
        return json.reduce(into: 0) { largest, character in
            if "[{".contains(character) { open += 1 }
            if "]}".contains(character) { open -= 1 }
            largest = max(largest, open)
        }
    }

    /// The model opens another level whenever it may, and there are tokens for a thousand.
    ///
    /// What reads so many levels would overflow the stack.
    @Test func modelThatAlwaysOpensAnotherLevelEndsWithATree() async throws {
        let keys = ["\"children\":", ",\"children\":", "\"name\":", ",\"name\":"]
        let texts = ["a", "\"", ",", "[", "{"] + keys + ["}", "]", ":"]
        for budget in [60, 300, 6_000] {
            let backend = TextBackend(texts: texts, budget: budget) { allowed, decoded in
                decoded.hasSuffix("a") && allowed.contains(1) ? 1 : allowed.min()
            }
            var generator = try ConstrainedJSONGenerator(backend: backend, schema: Recursive.Tree.generationSchema)
            let json = try await generator.generate()
            #expect(generator.generatedTokenCount <= budget)
            #expect(nesting(of: json) <= 102)
            #expect(budget < 6_000 || nesting(of: json) >= 100)
            try parse(json)
            let content = try GeneratedContent(json: json)
            let tree = try Recursive.Tree(content)
            #expect(try Recursive.Tree(tree.generatedContent) == tree)
        }
    }

    /// The model prefers each choice that has another one of itself in it.
    @Test func unionThatContainsItselfEnds() async throws {
        let union = GenerationSchema.Node.anyOf([array(of: .ref("A")), object(["x": .ref("A")]), .null])
        let result = try await generateWithLowestTokens(.ref("A"), defs: ["A": union], budget: 3_000)
        #expect((100 ... 102).contains(nesting(of: result.json)))
        try parse(result.json)
    }

    /// Required values go on below the limit for optional ones.
    @Test func requiredLevelsAreNotCut() async throws {
        var node = object(["x": constant(1)])
        for _ in 0 ..< 119 { node = object(["x": node]) }
        let result = try await generateWithLowestTokens(node, budget: 1_000)
        #expect(nesting(of: result.json) == 120)
        try parse(result.json)
    }

    @Generable struct Endless {
        var name: String
        @Guide(.count(1)) var next: [Endless]
    }

    /// No value of such a type ends, so the error names the type and doesn't ask for more tokens.
    @Test func typeThatAlwaysNeedsAnotherValueThrows() async throws {
        func expectEndless(
            _ name: String,
            _ root: GenerationSchema.Node,
            _ defs: [String: GenerationSchema.Node]
        ) async throws {
            var generator = try ConstrainedJSONGenerator(
                backend: TextBackend(writing: "", budget: 2_000),
                schema: GenerationSchema(root: root, defs: defs)
            )
            let error = await #expect(throws: ConstrainedGenerationError.self) { try await generator.generate() }
            guard case .endlessValue(name)? = error else {
                Issue.record("Unexpected error: \(String(describing: error))")
                return
            }
            #expect(generator.generatedTokenCount == 0)
            #expect(error?.errorDescription?.contains("maximumResponseTokens") == false)
        }
        let endless = Endless.generationSchema
        let name = String(reflecting: Endless.self)
        try await expectEndless(name, endless.root, endless.defs)
        try await expectEndless(name, .array(.init(items: endless.root, minItems: 1)), endless.defs)
        let union = GenerationSchema.Node.anyOf([object(["x": .ref("A")])])
        try await expectEndless("A", object(["x": .boolean, "y": .ref("A")]), ["A": union])
    }

    /// These schemas have no value either, but not because one contains another.
    @Test func otherSchemasWithoutAValueKeepTheirErrors() async throws {
        let missing = await #expect(throws: ConstrainedGenerationError.self) {
            try await generateWithLowestTokens(.ref("A"), defs: ["A": object(["x": .ref("B")])], budget: 100)
        }
        if case .missingReference("B")? = missing {} else { Issue.record("\(String(describing: missing))") }
        let empty = await #expect(throws: ConstrainedGenerationError.self) {
            try await generateWithLowestTokens(.ref("A"), defs: ["A": object(["x": .anyOf([])])], budget: 100)
        }
        if case .emptyAnyOf? = empty {} else { Issue.record("\(String(describing: empty))") }
    }

    /// The references lead back to the definition before any value does.
    @Test func definitionThatIsAReferenceToItself() async throws {
        await #expect(throws: ConstrainedGenerationError.self) {
            try await generateWithLowestTokens(.ref("A"), defs: ["A": .ref("A")], budget: 100)
        }
        await #expect(throws: ConstrainedGenerationError.self) {
            try await generateWithLowestTokens(.ref("A"), defs: ["A": .ref("B"), "B": .ref("A")], budget: 100)
        }

        let defs: [String: GenerationSchema.Node] = ["A": .anyOf([.ref("A"), .boolean, .ref("B")]), "B": .ref("A")]
        for root in [GenerationSchema.Node.ref("A"), .ref("B")] {
            #expect(try await generateWithLowestTokens(root, defs: defs, budget: 100).json == "false")
        }
        let items = try await generateWithLowestTokens(array(of: .ref("A")), defs: defs, budget: 12)
        #expect(items.json == "[false,false]")
    }

    /// Each definition has the next one twice, so there are a billion paths to the last one.
    @Test func definitionsThatShareADefinition() async throws {
        var defs: [String: GenerationSchema.Node] = ["A30": .boolean]
        for index in 0 ..< 30 { defs["A\(index)"] = .anyOf([.ref("A\(index + 1)"), .ref("A\(index + 1)")]) }
        let result = try await generateWithLowestTokens(array(of: .ref("A0")), defs: defs, budget: 12)
        #expect(result.json == "[false,false]")
    }

    // MARK: - Strings

    /// The string can use half of the budget, which leaves tokens for the values after one that never ends.
    @Test func freeStringThatNeverEndsLeavesTheRestOfTheBudget() async throws {
        let result = try await generateWithLowestTokens(object(["x": freeString, "y": constant(20)]), budget: 200)
        #expect(result.json == #"{"x":"\#(text("a", 100))","y":"\#(text("c", 20))"}"#)
    }

    @Test func freeStringLeavesItsQuotationMark() async throws {
        #expect(try await generateWithLowestTokens(freeString, budget: 8).json == #""aaaaaa""#)
    }

    @Test func freeStringLeavesTheReservedTokens() async throws {
        // {"x":" takes 3 tokens, and " and ,"y":"…" and } take 50.
        let constants = object(["x": freeString, "y": constant(45)])
        let first = try await generateWithLowestTokens(constants, budget: 64)
        #expect(first.json == #"{"x":"\#(text("a", 11))","y":"\#(text("c", 45))"}"#)
        #expect(first.tokenCount == 64)

        // A later string has a typical length of 8 tokens in the reserve, and a split literal counts whole.
        let strings = object(["x": freeString, "p": .boolean, "y": freeString])
        let second = try await generateWithLowestTokens(strings, budget: 28)
        #expect(second.json == #"{"x":"\#(text("a", 8))","p":false,"y":"\#(text("a", 8))"}"#)
        #expect(second.tokenCount == 28)
    }

    /// Escaping a later choice for JSON adds tokens, and the reserve holds those too.
    @Test func freeStringLeavesBudgetForEscapedChoice() async throws {
        let choice = String(repeating: "\"", count: 20)
        let root = object(["x": freeString, "y": .string(.init(enumChoices: [choice]))])
        let backend = TextBackend(
            texts: ["a", "\"", ",", "}", "]", ":", "{", "\\", "\"x\":", ",\"x\":", "\"y\":", ",\"y\":"],
            budget: 60
        ) { allowed, decoded in decoded.isEmpty ? 0 : allowed.contains(8) ? 8 : allowed.min() }
        var generator = try ConstrainedJSONGenerator(backend: backend, schema: GenerationSchema(root: root, defs: [:]))
        // {"x":" takes 3 tokens, and " and ,"y":"…" and } take 45.
        #expect(
            try await generator.generate()
                == #"{"x":"\#(text("a", 12))","y":"\#(String(repeating: #"\""#, count: 20))"}"#
        )
        #expect(generator.generatedTokenCount == 60)
    }

    // MARK: - Values without structure around them

    /// A number has no end of its own, so the generator can't know that the model wrote all of it.
    @Test func numberThatTheLimitCutsThrows() async throws {
        let integer = GenerationSchema.Node.number(.integer(description: nil, bounds: .unbounded))
        for budget in 1 ... 4 {
            await #expect(throws: ConstrainedGenerationError.self) {
                try await generate("1969,", root: integer, budget: budget)
            }
        }
        #expect(try await generate("1969,", root: integer, budget: 5).json == "1969")

        // No digit can follow, so the number is complete.
        let digit = GenerationSchema.Node.number(.integer(description: nil, bounds: .closed(0 ... 9)))
        #expect(try await generate("7", root: digit, budget: 1).json == "7")
    }

    /// `false` takes the tokens `f`, `al`, and `se` here.
    @Test func booleanThatTheLimitCutsThrows() async throws {
        await #expect(throws: ConstrainedGenerationError.self) {
            try await generateWithLowestTokens(.boolean, budget: 2)
        }
        #expect(try await generateWithLowestTokens(.boolean, budget: 3).json == "false")
    }

    // MARK: - Optional structure

    /// The reserve of many required strings must not take the room of an array before them.
    @Test(arguments: [512, 2048])
    func requiredStringsDoNotEmptyAnArray(budget: Int) async throws {
        let names = (0 ..< 20).map { "k" + String(UnicodeScalar(UInt8(97 + $0))) }
        var properties = ["tags": array(of: freeString)]
        for name in names { properties[name] = freeString }
        let tags = Array(repeating: #""tag""#, count: 20).joined(separator: ",")
        let target = #"{"tags":[\#(tags)],"# + names.map { #""\#($0)":"short text""# }.joined(separator: ",") + "}"
        #expect(try await generate(target, root: object(properties), budget: budget).json == target)
    }

    /// Items go on until the limit, without a part of the budget that they can't use.
    @Test func arrayThatFitsIsWrittenWhole() async throws {
        let words = Array(repeating: "word", count: 8).joined(separator: " ")
        let items = Array(repeating: "{\"name\":\"\(words)\"}", count: 40).joined(separator: ",")
        let root = object(["items": array(of: object(["name": freeString]))])
        let target = "{\"items\":[\(items)]}"
        let tokenCount = try await generate(target, root: root, budget: 4096).tokenCount
        // The size of an object counts a comma before its first key.
        let result = try await generate(target, root: root, budget: tokenCount + 1)
        #expect(result.json == target)
    }

    @Test func optionalKeyIsOfferedWhenATypicalValueFits() async throws {
        let root = object(["x": freeString, "y": constant(20)], required: ["y"])
        // x takes 11 tokens and { and the rest 25.
        #expect(try await generateWithLowestTokens(root, budget: 35).json == #"{"y":"\#(text("c", 20))"}"#)
        let result = try await generateWithLowestTokens(root, budget: 36)
        #expect(result.json == #"{"x":"\#(text("a", 8))","y":"\#(text("c", 20))"}"#)
        #expect(result.tokenCount == 36)
    }

    @Test func itemIsOfferedWhenATypicalOneFits() async throws {
        let root = object(["y": array(of: object(["x": freeString]))])
        #expect(try await generateWithLowestTokens(root, budget: 17).json == #"{"y":[]}"#)
        let one = try await generateWithLowestTokens(root, budget: 18)
        #expect(one.json == #"{"y":[{"x":"\#(text("a", 8))"}]}"#)
        #expect(one.tokenCount == 18)
        // Another item takes a comma more.
        let less = try await generateWithLowestTokens(root, budget: 31, stringLength: 8)
        #expect(less.json == one.json)
        let two = try await generateWithLowestTokens(root, budget: 32, stringLength: 8)
        #expect(two.json == #"{"y":[{"x":"\#(text("a", 8))"},{"x":"\#(text("a", 8))"}]}"#)
        #expect(two.tokenCount == 32)
    }

    /// The items below the minimum are reserved, and the ones above it are optional.
    @Test func minimumOfAnArrayIsReserved() async throws {
        let strings = GenerationSchema.Node.array(.init(items: freeString, minItems: 2, maxItems: nil))
        let result = try await generateWithLowestTokens(object(["x": strings, "y": constant(2)]), budget: 31)
        #expect(result.json == #"{"x":["\#(text("a", 8))","\#(text("a", 8))"],"y":"cc"}"#)
        #expect(result.tokenCount == 31)
    }

    @Test func minimumOfAnArrayCanBeLargerThanAnyLimit() async throws {
        let strings = GenerationSchema.Node.array(.init(items: freeString, minItems: .max, maxItems: nil))
        await #expect(throws: ConstrainedGenerationError.self) {
            _ = try await generateWithLowestTokens(strings, budget: 30)
        }
    }

    /// Numbers can't be cut, and these take 10 tokens each, more than the typical size.
    /// They have no zeros, because the model could start one with a zero after a string that is cut.
    @Test func longNumbersCloseWithEveryBudget() async throws {
        let integer = GenerationSchema.Node.number(.integer(description: nil, bounds: .unbounded))
        let words = Array(repeating: "word", count: 12).joined(separator: " ")
        func list(_ item: String) -> String { Array(repeating: item, count: 60).joined(separator: ",") }
        let item = #"{"at":1711111111,"by":1711111111,"in":1711111111,"to":1711111111}"#
        let cases = [
            // In the items, more in the items than the margin covers, the same in inner arrays,
            // after a string, after a string in the items, after an array, and after two strings that never end
            (
                #"{"times":[\#(list(#"{"at":1711111111,"to":1711111111}"#))]}"#,
                object(["times": array(of: object(["at": integer, "to": integer]))])
            ),
            (
                #"{"times":[\#(list(item))]}"#,
                object(["times": array(of: object(["at": integer, "by": integer, "in": integer, "to": integer]))])
            ),
            (
                "[\(list("[\(item),\(item)]"))]",
                array(of: array(of: object(["at": integer, "by": integer, "in": integer, "to": integer])))
            ),
            (
                #"{"items":[\#(list(#"{"x":"\#(words)","y":1711111111}"#))]}"#,
                object(["items": array(of: object(["x": freeString, "y": integer]))])
            ),
            (
                #"{"items":[\#(list(#"{"x":"\#(words) \#(words)","at":1711111111,"by":1711111111,"to":1711111111}"#))]}"#,
                object(["items": array(of: object(["x": freeString, "at": integer, "by": integer, "to": integer]))])
            ),
            (
                #"{"x":[\#(list("\"\(words)\""))],"y":1711111111}"#,
                object(["x": array(of: freeString), "y": integer])
            ),
            (
                #"{"x":"\#(text("a", 600))","p":"\#(text("a", 600))","y":1711111111}"#,
                object(["x": freeString, "p": freeString, "y": integer])
            ),
        ]
        for (target, root) in cases {
            for budget in 450 ... 569 {
                // These take many seconds together and never suspend, so let other tests use the thread.
                await Task.yield()
                let result = try await generate(target, root: root, budget: budget)
                #expect(throws: Never.self, "\(budget): \(result.json)") { try parse(result.json) }
            }
        }
    }

    // MARK: - Unions

    /// Values that can be `null` must not reserve the tokens of the objects that they could be.
    @Test func requiredNullableObjectsDoNotEmptyAnArray() async throws {
        let address = object(Dictionary(uniqueKeysWithValues: "abcde".map { (String($0), freeString) }))
        let keys = "pqrstu".map { String($0) }
        var properties = ["items": array(of: freeString)]
        for key in keys { properties[key] = .anyOf([address, .null]) }
        let items = Array(repeating: #""short text""#, count: 20).joined(separator: ",")
        let target = #"{"items":[\#(items)],"# + keys.map { #""\#($0)":null"# }.joined(separator: ",") + "}"
        #expect(try await generate(target, root: object(properties), budget: 512).json == target)
    }

    /// An item is offered when the smallest variant fits, and then the variants that fit.
    @Test func largeVariantLeavesTheSmallOnes() async throws {
        let fields = "abcdefgh".flatMap { first in "abcde".map { "\(first)\($0)" } }
        let form = object(Dictionary(uniqueKeysWithValues: fields.map { ($0, freeString) }))
        let block = GenerationSchema.Node.anyOf([object(["text": freeString]), form])
        let blocks = Array(repeating: #"{"text":"some words"}"#, count: 12).joined(separator: ",")
        let target = #"{"blocks":[\#(blocks)]}"#
        #expect(try await generate(target, root: object(["blocks": array(of: block)]), budget: 512).json == target)

        let optional = object(["name": freeString, "block": block], required: ["name"])
        let named = #"{"name":"word","block":{"text":"some words"}}"#
        #expect(try await generate(named, root: optional, budget: 512).json == named)
    }

    /// `u` is required in the small variant, but in the large one it's optional
    /// and would take the tokens of `v`, so it leaves the small one only.
    @Test func keyIsOfferedForTheVariantsWhereItFits() async throws {
        let large = object(["u": freeString, "v": constant(20)], required: ["v"])
        let small = object(["u": constant(2)])
        // u takes 11 tokens in the large variant, and { and the rest take 25.
        let result = try await generateWithLowestTokens(.anyOf([large, small]), budget: 35)
        #expect(result.json == #"{"u":"cc"}"#)
    }

    /// The larger variant fits only when `x` is short, so it must not cut an `x` that is longer.
    @Test func sharedStringIsNotCutForALargerVariant() async throws {
        let root = GenerationSchema.Node.anyOf([
            object(["x": freeString]),
            object(["x": freeString, "y": constant(20)]),
        ])
        let short = try await generateWithLowestTokens(root, budget: 50, stringLength: 20)
        #expect(short.json == #"{"x":"\#(text("a", 20))","y":"\#(text("c", 20))"}"#)
        let long = try await generateWithLowestTokens(root, budget: 50, stringLength: 24)
        #expect(long.json == #"{"x":"\#(text("a", 24))"}"#)
    }

    /// One long inner array must not end the outer one, because the other inner arrays can be short.
    @Test func longInnerArrayLeavesRoomForShortOnes() async throws {
        let integer = GenerationSchema.Node.number(.integer(description: nil, bounds: .unbounded))
        func row(_ count: Int) -> String {
            "[" + Array(repeating: "1711111111", count: count).joined(separator: ",") + "]"
        }
        let target = "[" + ([row(30)] + Array(repeating: row(2), count: 5)).joined(separator: ",") + "]"
        #expect(try await generate(target, root: array(of: array(of: integer)), budget: 512).json == target)
    }

    /// Once the value of `x` chooses the variant without `y`, nothing is reserved for `y`.
    @Test func valueThatChoosesAVariantUsesTheTokensOfTheOthers() async throws {
        let words = Array(repeating: "word", count: 30).joined(separator: " ")
        let texts = object(["x": array(of: freeString), "y": constant(100)])
        let nested = object(["x": object(["p": freeString]), "y": constant(100)])
        let list = Array(repeating: #""word""#, count: 12).joined(separator: ",")
        let cases = [
            (#"{"x":"\#(words)"}"#, GenerationSchema.Node.anyOf([texts, object(["x": freeString])])),
            (
                #"{"x":[\#(list)]}"#,
                .anyOf([object(["x": freeString, "y": constant(100)]), object(["x": array(of: freeString)])])
            ),
            (#"{"x":{"u":"\#(words)"}}"#, .anyOf([nested, object(["x": object(["u": freeString])])])),
        ]
        for (target, root) in cases {
            for budget in stride(from: 130, through: 250, by: 10) {
                #expect(try await generate(target, root: root, budget: budget).json == target)
            }
        }
    }

    /// The value of `x` chooses the variant, so it must leave the tokens of `y`, which only the larger one has.
    @Test func valueThatChoosesAVariantLeavesItsRest() async throws {
        let root = GenerationSchema.Node.anyOf([
            object(["x": object(["p": array(of: freeString)]), "y": constant(20)]),
            object(["x": object(["u": freeString])]),
        ])
        for budget in 100 ... 140 {
            let result = try await generateWithLowestTokens(root, budget: budget, stringLength: 12)
            #expect(throws: Never.self, "\(budget): \(result.json)") { try parse(result.json) }
            #expect(result.json.hasSuffix(#""y":"\#(text("c", 20))"}"#))
        }
    }

    // MARK: - Recursive schemas

    /// Each node takes 14 tokens when its string has a typical length, and the `null` after the last one takes 1.
    @Test(arguments: [1, 2, 5])
    func recursiveVariantIsOfferedWhenATypicalOneFits(count: Int) async throws {
        let list = object(["x": freeString, "y": .anyOf([.ref("List"), .null])])
        let budget = count * 14 + 1
        let result = try await generateWithLowestTokens(
            .ref("List"),
            defs: ["List": list],
            budget: budget,
            stringLength: 8
        )
        let nodes = String(repeating: #"{"x":"\#(text("a", 8))","y":"#, count: count)
        #expect(result.json == nodes + "null" + text("}", count))
        #expect(result.tokenCount == budget)
    }

    /// The schemas for `y` are different, but the values are all objects,
    /// so their keys choose. The model prefers `x`, but it starts another level, which doesn't fit.
    @Test func recursiveObjectOfOneVariantLeavesTheReservedTokens() async throws {
        let level = object(["x": constant(2), "y": .ref("Tree")])
        let root = GenerationSchema.Node.anyOf([
            object(["y": .ref("Tree"), "p": .boolean]),
            object(["y": object(["u": constant(2)])]),
        ])
        let defs = ["Tree": .anyOf([.ref("Level"), object(["v": constant(2)])]), "Level": level]
        let backend = TextBackend(
            texts: [
                "\"y\":", ",\"y\":", "\"x\":", ",\"x\":", "\"u\":", ",\"u\":", "\"v\":", ",\"v\":", "\"p\":", ",\"p\":",
                "\"", "c", "true", "false", ",", "}", "]", ":", "{",
            ],
            budget: 16
        ) { allowed, _ in allowed.min() }
        var generator = try ConstrainedJSONGenerator(backend: backend, schema: GenerationSchema(root: root, defs: defs))
        #expect(try await generator.generate() == #"{"y":{"u":"cc"}}"#)
    }

    @Test func mutuallyRecursiveValuesCloseWithEveryBudget() async throws {
        let defs = [
            "Tree": GenerationSchema.Node.anyOf([.ref("Node"), constant(20)]),
            "Node": object(["x": .ref("Tree"), "y": array(of: .ref("Node"))]),
        ]
        for budget in 29 ... 200 {
            let result = try await generateWithLowestTokens(.ref("Node"), defs: defs, budget: budget)
            #expect(throws: Never.self, "\(budget): \(result.json)") { try parse(result.json) }
        }
    }

    /// Both variants can lead back to the union, which is written inline and not as a definition.
    private var inlineRecursion: (root: GenerationSchema.Node, defs: [String: GenerationSchema.Node]) {
        (
            .ref("Not"),
            [
                "Not": object(["x": .anyOf([.ref("Not"), .ref("Group")])]),
                "Group": object(["y": .anyOf([.ref("Not"), .ref("Group"), .null])]),
            ]
        )
    }

    @Test func inlineUnionThatLeadsBackToItselfCloses() async throws {
        let schema = inlineRecursion
        for budget in 7 ... 60 {
            let result = try await generateWithLowestTokens(schema.root, defs: schema.defs, budget: budget)
            #expect(throws: Never.self, "\(budget): \(result.json)") { try parse(result.json) }
        }
    }

    @Test func schemaWithoutFiniteValuesThrows() async throws {
        let defs = ["Node": object(["x": .anyOf([.ref("Node")])])]
        let error = await #expect(throws: ConstrainedGenerationError.self) {
            _ = try await generateWithLowestTokens(.ref("Node"), defs: defs, budget: 50)
        }
        guard case .endlessValue("Node")? = error else {
            Issue.record("Unexpected error: \(String(describing: error))")
            return
        }
    }

    // MARK: - Sizes

    private func size(
        of node: GenerationSchema.Node,
        defs: [String: GenerationSchema.Node] = [:]
    ) throws -> Int {
        // A key takes a token for each character.
        try StructuredGenerationSizes(schema: GenerationSchema(root: node, defs: defs)) { $0.count }.size(of: node)
    }

    @Test func sizesCountTypicalValues() throws {
        #expect(try size(of: freeString) == 10)
        #expect(try size(of: .number(.integer(description: nil, bounds: .unbounded))) == 4)
        #expect(try size(of: .boolean) == 5)
        #expect(try size(of: .string(.init(enumChoices: ["a", "b\"c"]))) == 6)
        #expect(try size(of: .anyOf([freeString, .null])) == 4)
        #expect(try size(of: array(of: freeString)) == 2)
        #expect(try size(of: .array(.init(items: freeString, minItems: 3, maxItems: nil))) == 35)
        // The braces, and ,"x": with a string
        #expect(try size(of: object(["x": freeString, "y": freeString], required: ["x"])) == 17)
        // No sum overflows.
        let many = GenerationSchema.Node.array(.init(items: freeString, minItems: .max, maxItems: nil))
        #expect(try size(of: .array(.init(items: many, minItems: .max, maxItems: nil))) == 1 << 20)
    }

    /// A definition that refers to itself has the size of its smallest value.
    @Test func sizesOfRecursiveDefinitions() throws {
        let defs = [
            "U": GenerationSchema.Node.anyOf([.ref("N1"), .ref("N2")]),
            "N1": object(["x": .ref("X")]),
            "N2": object(["c": .ref("V"), "s": freeString]),
            "V": .anyOf([.ref("U"), .null]),
            "X": object(["u": .ref("U")]),
            "Endless": object(["x": .ref("Endless")]),
        ]
        let sizes = try StructuredGenerationSizes(schema: GenerationSchema(root: .ref("U"), defs: defs)) { $0.count }
        #expect(try sizes.size(of: .ref("V")) == 4)
        #expect(try sizes.size(of: .ref("N2")) == 2 + 5 + 4 + 5 + 10)
        #expect(try sizes.size(of: .ref("U")) == 26)
        #expect(try sizes.size(of: .ref("X")) == 2 + 5 + 26)
        #expect(try sizes.size(of: .ref("N1")) == 2 + 5 + 33)
        #expect(try sizes.size(of: .ref("Endless")) == 1 << 20)
    }

    /// Each definition refers to the next one twice, so measuring every reference would take 2^60 steps.
    @Test func sizesOfManyNestedDefinitionsAreMeasuredOnce() throws {
        var defs = ["L60": object(["a": .null])]
        for level in 0 ..< 60 {
            let next = GenerationSchema.Node.ref("L\(level + 1)")
            defs["L\(level)"] = object(["a": .anyOf([next, .boolean]), "b": .anyOf([next, .null]), "c": next])
        }
        #expect(try size(of: .ref("L59"), defs: defs) == 2 + (5 + 5) + (5 + 4) + (5 + 11))
        #expect(try size(of: .ref("L58"), defs: defs) == 2 + (5 + 5) + (5 + 4) + (5 + 37))
    }

    // MARK: - Errors

    @Test func errorNamesTheLimitThatRanOut() async throws {
        let root = object(["x": constant(20)])
        let budgetError = await #expect(throws: ConstrainedGenerationError.self) {
            _ = try await generateWithLowestTokens(root, budget: 10)
        }
        #expect(budgetError?.errorDescription?.contains("maximumResponseTokens") == true)

        let backend = TextBackend(writing: #"{"x":"\#(text("c", 20))"}"#, budget: 8)
        var generator = try ConstrainedJSONGenerator(backend: backend, schema: GenerationSchema(root: root, defs: [:]))
        let contextError = await #expect(throws: LanguageModelSession.GenerationError.self) {
            _ = try await generator.generate(requestedTokens: 9)
        }
        guard case .exceededContextWindowSize(let context) = contextError else {
            Issue.record("Unexpected error: \(String(describing: contextError))")
            return
        }
        #expect(!context.debugDescription.contains("maximumResponseTokens"))
    }

    // MARK: - Random schemas

    /// The model adds all the structure it may, and its strings never end,
    /// but the JSON must still close when the limit holds the required structure.
    @Test func requiredStructureFitsWhateverTheModelAdds() async throws {
        let tokenCache = StructuredGenerationTokenCache()
        for seed in 0 ..< 200 {
            var random = SeededGenerator(state: UInt64(seed))
            let root = randomObject(depth: 3, using: &random)
            let minimum = tokensForRequiredStructure(root)
            for budget in [minimum, minimum + 1, minimum + 10, minimum + 30, minimum + 100] {
                var generator = try ConstrainedJSONGenerator(
                    backend: ExpensiveBackend(budget: budget),
                    schema: GenerationSchema(root: root, defs: [:]),
                    tokenCache: tokenCache
                )
                do {
                    let json = try await generator.generate()
                    let value = try JSONSerialization.jsonObject(with: Data(json.utf8))
                    #expect(matches(value, root), "seed \(seed), budget \(budget): \(json)")
                } catch {
                    Issue.record("seed \(seed), budget \(budget): \(error)")
                }
            }
        }
    }

    private func randomNode(depth: Int, using random: inout SeededGenerator) -> GenerationSchema.Node {
        switch Int.random(in: 0 ... (depth > 0 ? 7 : 4), using: &random) {
        case 0, 1:
            return .string(.init(description: nil, pattern: nil, enumChoices: nil))
        case 2:
            let choices = ["a", "a\"", "b\\\n", "c\"long\"\\\nchoice\""]
            return .string(.init(enumChoices: Array(choices.shuffled(using: &random).prefix(2))))
        case 3:
            return .number(
                Bool.random(using: &random)
                    ? .integer(description: nil, bounds: .unbounded)
                    : .floatingPoint(description: nil, bounds: .unbounded)
            )
        case 4:
            return .boolean
        case 5:
            let minItems = Int.random(in: 0 ... 2, using: &random)
            let maxItems = Bool.random(using: &random) ? nil : minItems + 1
            return .array(
                .init(items: randomNode(depth: depth - 1, using: &random), minItems: minItems, maxItems: maxItems)
            )
        default:
            return randomObject(depth: depth, using: &random)
        }
    }

    /// The backend prefers uppercase keys, so those are the optional ones.
    private func randomObject(depth: Int, using random: inout SeededGenerator) -> GenerationSchema.Node {
        var properties: [String: GenerationSchema.Node] = [:]
        for key in ["d", "e", "D", "E"] where Bool.random(using: &random) {
            properties[key] = randomNode(depth: depth - 1, using: &random)
        }
        return .object(
            .init(description: nil, properties: properties, required: Set(properties.keys.filter { $0 > "Z" }))
        )
    }

    /// The tokens that the required structure takes when each free string and number has a typical length.
    private func tokensForRequiredStructure(_ node: GenerationSchema.Node) -> Int {
        switch node {
        case .object(let object):
            // Each key takes a comma, two quotation marks, one letter, and a colon.
            return object.required.reduce(2) { $0 + 5 + tokensForRequiredStructure(object.properties[$1]!) }
        case .array(let array):
            return 2 + (array.minItems ?? 0) * (1 + tokensForRequiredStructure(array.items))
        case .string(let string):
            // Each character that JSON escapes takes two tokens.
            let choices = string.enumChoices?.map { choice in
                choice.reduce(2) { $0 + ("\"\\\n".contains($1) ? 2 : 1) }
            }
            return choices?.max() ?? 10
        case .number:
            return 4
        default:
            return "false".count
        }
    }

    private func matches(_ value: Any, _ node: GenerationSchema.Node) -> Bool {
        switch node {
        case .object(let object):
            guard let value = value as? [String: Any] else { return false }
            return object.required.isSubset(of: value.keys)
                && value.allSatisfy { key, value in object.properties[key].map { matches(value, $0) } ?? false }
        case .array(let array):
            guard let value = value as? [Any] else { return false }
            return value.count >= array.minItems ?? 0 && value.count <= array.maxItems ?? .max
                && value.allSatisfy { matches($0, array.items) }
        case .string(let string):
            guard let value = value as? String else { return false }
            return string.enumChoices?.contains(value) ?? true
        case .number:
            return value is NSNumber
        default:
            return value is Bool
        }
    }
}

/// A model whose tokens are single characters, and that samples the most expensive one,
/// but ends each number after 4 characters.
private struct ExpensiveBackend: TokenBackend {
    /// From the least to the most expensive to sample.
    private static let characters = Array(
        "}]\",:.0123456789-[{\\" + "abcdefghijklmnopqrstuvwxyz" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    )
    private static let tokens = Dictionary(uniqueKeysWithValues: characters.enumerated().map { ($1, $0) })

    let totalTokenBudget: Int
    var remainingTokens: Int
    private var isInNumber = false
    private var charactersInNumber = 0

    init(budget: Int) {
        totalTokenBudget = budget
        remainingTokens = budget
    }

    var eosToken: Int { Self.characters.count }
    var endTokens: Set<Int> { [eosToken] }
    var vocabSize: Int { Self.characters.count + 1 }

    func tokenize(_ text: String) throws -> [Int] { text.map { Self.tokens[$0]! } }
    func tokenText(_ token: Int) -> String? { token == eosToken ? nil : String(Self.characters[token]) }
    func isSpecialToken(_ token: Int) -> Bool { token == eosToken }

    mutating func decode(_ token: Int) async throws {
        isInNumber = "-0123456789".contains(Self.characters[token])
        charactersInNumber = isInNumber ? charactersInNumber + 1 : 0
        remainingTokens -= 1
    }

    mutating func sample(from allowedTokens: Set<Int>) async throws -> Int {
        var allowed = allowedTokens.subtracting(endTokens)
        if charactersInNumber == 4, allowed.contains(Self.tokens[","]!) { return Self.tokens[","]! }
        // A sign can only start a number.
        if isInNumber { allowed.remove(Self.tokens["-"]!) }
        // The largest digit would overflow an integer of 19 digits.
        let token = allowed.max()!
        return Self.characters[token] == "9" ? Self.tokens["1"]! : token
    }
}

/// A model that samples what `choose` returns, for a vocabulary of `texts`.
///
/// It encodes text with the longest token at each position.
private struct TextBackend: TokenBackend {
    let texts: [String]
    let totalTokenBudget: Int
    var remainingTokens: Int
    private var decoded = ""
    private let choose: (_ allowed: Set<Int>, _ decoded: String) -> Int?

    init(texts: [String], budget: Int, choose: @escaping (_ allowed: Set<Int>, _ decoded: String) -> Int?) {
        self.texts = texts
        self.choose = choose
        totalTokenBudget = budget
        remainingTokens = budget
    }

    /// Writes `target`, whose words take a token each, with the space before them, and other characters too.
    init(writing target: String, budget: Int) {
        var words = Set<String>()
        var word = ""
        for character in target + "\"" {
            if !character.isLetter {
                words.insert(word)
                word = ""
            }
            if character == " " || character.isLetter { word.append(character) }
        }
        let texts =
            "\",}]:{[1234567890abcdefghijklmnopqrstuvwxyz".map { String($0) } + words.filter { $0.count > 1 }.sorted()
        self.init(texts: texts, budget: budget) { allowed, decoded in
            let rest = target.dropFirst(decoded.count)
            return allowed.filter { rest.hasPrefix(texts[$0]) }.max { texts[$0].count < texts[$1].count }
                ?? allowed.min()
        }
    }

    var eosToken: Int { texts.count }
    var endTokens: Set<Int> { [] }
    var vocabSize: Int { texts.count }

    func tokenize(_ text: String) throws -> [Int] {
        var tokens: [Int] = []
        var rest = text[...]
        while !rest.isEmpty {
            let matches = texts.indices.filter { rest.hasPrefix(texts[$0]) }
            guard let token = matches.max(by: { texts[$0].count < texts[$1].count }) else { return [] }
            tokens.append(token)
            rest.removeFirst(texts[token].count)
        }
        return tokens
    }

    func tokenText(_ token: Int) -> String? { texts[token] }
    func isSpecialToken(_ token: Int) -> Bool { false }

    mutating func decode(_ token: Int) async throws {
        decoded += texts[token]
        remainingTokens -= 1
    }

    mutating func sample(from allowedTokens: Set<Int>) async throws -> Int {
        guard let token = choose(allowedTokens, decoded) else { throw ConstrainedGenerationError.tokenizationFailed }
        return token
    }
}

private struct SeededGenerator: RandomNumberGenerator {
    var state: UInt64

    /// SplitMix64
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var mixed = state
        mixed = (mixed ^ (mixed >> 30)) &* 0xBF58_476D_1CE4_E5B9
        mixed = (mixed ^ (mixed >> 27)) &* 0x94D0_49BB_1331_11EB
        return mixed ^ (mixed >> 31)
    }
}
