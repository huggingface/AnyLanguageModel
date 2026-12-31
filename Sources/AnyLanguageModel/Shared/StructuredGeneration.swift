import Foundation

// MARK: - Token Backend

/// A token-level backend used by ``ConstrainedJSONGenerator``.
///
/// Implementations provide tokenization, sampling, and decoding state so the
/// generator can constrain output to valid JSON for a schema.
protocol TokenBackend {
    func tokenize(_ text: String) throws -> [Int]
    func tokenText(_ token: Int) -> String?
    func isSpecialToken(_ token: Int) -> Bool
    /// Whether `token` stands for one byte of text, like `<0x2E>` for the period.
    func isByteToken(_ token: Int) -> Bool
    mutating func decode(_ token: Int) async throws
    mutating func sample(from allowedTokens: Set<Int>) async throws -> Int

    var eosToken: Int { get }
    var endTokens: Set<Int> { get }
    /// The tokens that end the model's turn, which can end a response that is one integer.
    ///
    /// Unlike ``endTokens``, a string can't end with them.
    var turnEndTokens: Set<Int> { get }
    var vocabSize: Int { get }
    var remainingTokens: Int { get set }
    var totalTokenBudget: Int { get }

    /// Returns the text that `tokens` add after the token `previous`.
    func text(of tokens: [Int], after previous: Int) -> String
}

extension TokenBackend {
    func isByteToken(_ token: Int) -> Bool { false }
    var turnEndTokens: Set<Int> { [] }

    /// Returns the text of one token.
    ///
    /// Decoders that drop the leading space of the first token have no text for a space alone.
    ///
    /// - Parameters:
    ///   - decoded: The text that the decoder gives for the token alone.
    ///   - piece: The token as the vocabulary writes it. SentencePiece writes a space as `▁`.
    static func tokenText(decoded: String, piece: @autoclosure () -> String?) -> String? {
        guard decoded.isEmpty else { return decoded }
        return piece() == "\u{2581}" ? " " : nil
    }

    /// Whether `piece`, a token as the vocabulary writes it, stands for one byte, like `<0x2E>`.
    static func isBytePiece(_ piece: String) -> Bool {
        piece.utf8.count == 6 && piece.hasPrefix("<0x") && piece.hasSuffix(">")
            && piece.dropFirst(3).dropLast().allSatisfy(\.isHexDigit)
    }

    func text(of tokens: [Int], after previous: Int) -> String {
        tokens.map { tokenText($0) ?? "" }.joined()
    }

    /// Returns the text that `tokens` add after the token `previous`, decoding them together.
    ///
    /// Some decoders drop the leading space of the first token,
    /// so decoding each token alone would join words.
    func text(of tokens: [Int], after previous: Int, decode: ([Int]) -> String) -> String {
        let prefix = decode([previous])
        let decoded = decode([previous] + tokens)
        guard decoded.hasPrefix(prefix) else { return decode(tokens) }
        return String(decoded.dropFirst(prefix.count))
    }
}

/// Vocabulary-derived token sets, independent of generation-specific end tokens.
///
/// Real vocabularies join the end of a value to the structure after it, as in `",` or `."}`,
/// and a model prefers those tokens to the bare ones. The sets hold every token that shows
/// what the model wants, and the generator then writes only the part that the schema needs.
struct StructuredGenerationTokenSets: Sendable {
    /// A token that ends a string.
    struct StringEnd: Sendable {
        /// The token for the content before the quotation mark, or `nil` when there's none.
        let content: Int?
        /// The text from the quotation mark on, without whitespace.
        let structure: String
    }

    /// Tokens of string content whose escape sequences, like `\n` or `\"`, are complete.
    let stringContent: Set<Int>
    /// Tokens of string content that end with the backslash of an escape sequence.
    let stringEscapeStarts: Set<Int>
    /// Tokens of the one character that completes an escape sequence.
    let stringEscapeEnds: Set<Int>
    /// Tokens of valid string content, possibly none, then `"`,
    /// then only JSON structure and whitespace.
    let stringEnds: [Int: StringEnd]
    /// The text of each token that starts or ends a curly quotation.
    let quotationTexts: [Int: String]
    /// Tokens of string content that end with a digit.
    let digitEnds: Set<Int>
    /// Tokens of string content that end with whitespace.
    let whitespaceEnds: Set<Int>
    let integerContent: Set<Int>
    let decimalContent: Set<Int>
    /// The text of each token in ``decimalContent``, which has every token in ``integerContent`` too.
    let numberTexts: [Int: String]
    /// Tokens that start with a comma, a closing bracket or brace, or whitespace.
    let numberEnds: Set<Int>
    /// Tokens of whitespace and then the sign of a negative number.
    ///
    /// They also end a number, because they start with whitespace.
    let spacedSigns: Set<Int>
    /// Tokens of one space, alone or before digits, which some models write before a number without a sign.
    ///
    /// A line break or an indent isn't one, because a model writes it before any item of a list.
    let unsignedStarts: Set<Int>
    /// Tokens that join the bracket of an array to the sign of its first number.
    let signedBrackets: Set<Int>
    /// Tokens that have both brackets of an empty array.
    let emptyBrackets: Set<Int>
    /// Tokens that start with a closing brace, by the character after it, like the comma of `},`.
    ///
    /// The key is `nil` for a brace alone, and whitespace doesn't count.
    let objectEnds: [Character?: Set<Int>]
    /// Tokens that join the end of a property name to the start of an array or a negative number, like `":[`.
    ///
    /// The key is the text through the colon,
    /// and each token has the text after it, without whitespace.
    let valueStarts: [String: [Int: String]]
    /// Decimal content that can start a number, which a decimal point can't.
    let decimalStarts: Set<Int>
    /// Tokens that, after leading whitespace, are the start of `true` or `false`.
    let booleanStarts: Set<Int>
    /// Tokens that, after leading whitespace, are the start of `null`.
    let nullStarts: Set<Int>
    private let structureStarts: [Character: Set<Int>]

    /// Classifies all tokens in one synchronous vocabulary pass.
    init<Backend: TokenBackend>(backend: Backend) {
        let allowedWhitespace: Set<Character> = [" ", "\t", "\n"]
        var strings = Set<Int>()
        var escapeStarts = Set<Int>()
        var escapeEnds = Set<Int>()
        var integers = Set<Int>()
        var decimals = Set<Int>()
        var numberTexts: [Int: String] = [:]
        var decimalStarts = Set<Int>()
        var numberEnds = Set<Int>()
        var spacedSigns = Set<Int>()
        var unsignedStarts = Set<Int>()
        var signedBrackets = Set<Int>()
        var emptyBrackets = Set<Int>()
        var objectEnds: [Character?: Set<Int>] = [:]
        var valueStarts: [String: [Int: String]] = [:]
        var booleans = Set<Int>()
        var nulls = Set<Int>()
        var structures: [Character: Set<Int>] = ["\"": [], "{": [], "[": [], ",": [], "]": [], "}": []]
        var contentTokens: [String: [Int]] = [:]
        var quoted: [Int] = []
        var quotationTexts: [Int: String] = [:]
        var digitEnds = Set<Int>()
        var whitespaceEnds = Set<Int>()
        strings.reserveCapacity(backend.vocabSize / 4)

        for token in 0 ..< backend.vocabSize {
            if backend.isSpecialToken(token) { continue }
            guard let text = backend.tokenText(token), let first = text.first else { continue }
            // DeepSeek tokenizers don't list all their markers, such as `<｜User｜>`, as special.
            if text.hasPrefix("<｜"), text.hasSuffix("｜>") { continue }

            switch Self.stringContent(text) {
            case .complete:
                if !text.allSatisfy({ $0.isWhitespace })
                    || (text.count == 1 && allowedWhitespace.contains(first))
                {
                    strings.insert(token)
                    switch QuotationContext(after: text) {
                    case .digit: digitEnds.insert(token)
                    case .whitespace: whitespaceEnds.insert(token)
                    case .other: break
                    }
                    // Models read a byte token only in a character without a token of its own.
                    // In place of the normal token, it makes them continue with unrelated text.
                    if text.utf8.count > 1 || !backend.isByteToken(token) {
                        contentTokens[text, default: []].append(token)
                    }
                }
            case .startsEscape:
                escapeStarts.insert(token)
            case nil:
                if text.contains("\"") { quoted.append(token) }
            }
            if text.count == 1, Self.escapedCharacters.contains(first), !backend.isByteToken(token) {
                escapeEnds.insert(token)
            }

            if text.unicodeScalars.contains(where: { $0 == "“" || $0 == "„" || $0 == "”" }) {
                quotationTexts[token] = text
            }

            let hasDigit = text.contains { Self.isASCIIDigit($0) }
            // Standalone signs and decimal points are needed by split numeric encodings.
            if text.allSatisfy({ Self.isASCIIDigit($0) || $0 == "-" }),
                hasDigit || text == "-"
            {
                integers.insert(token)
            }
            if text.allSatisfy({ Self.isASCIIDigit($0) || $0 == "-" || $0 == "." }),
                hasDigit || text == "-" || text == "."
            {
                decimals.insert(token)
                numberTexts[token] = text
                if first != "." { decimalStarts.insert(token) }
            }
            if first == "," || first == "}" || first == "]" || first.isWhitespace {
                numberEnds.insert(token)
            }

            if first == " ", text.dropFirst().allSatisfy(Self.isASCIIDigit) { unsignedStarts.insert(token) }
            let trimmed = text.drop(while: { $0.isWhitespace })
            guard let start = trimmed.first else { continue }
            structures[start]?.insert(token)
            for name in ["\":", ":"] where text.hasPrefix(name) {
                let value = text.dropFirst(name.count).filter { !$0.isWhitespace }
                if value.hasPrefix("[") || value == "-" { valueStarts[name, default: [:]][token] = value }
            }
            if first.isWhitespace, trimmed == "-" { spacedSigns.insert(token) }
            if start == "}" {
                objectEnds[trimmed.dropFirst().first { !$0.isWhitespace }, default: []].insert(token)
            }
            if start == "[" {
                switch trimmed.dropFirst().first(where: { !$0.isWhitespace }) {
                case "-": signedBrackets.insert(token)
                case "]": emptyBrackets.insert(token)
                default: break
                }
            }
            if "true".hasPrefix(trimmed) || "false".hasPrefix(trimmed) { booleans.insert(token) }
            if "null".hasPrefix(trimmed) { nulls.insert(token) }
        }

        self.stringContent = strings
        // A space that a decoder drops, or that a vocabulary puts before each quotation mark,
        // can't be between a backslash and its character.
        if !escapeStarts.isEmpty, let quote = try? backend.tokenize("\"").first {
            escapeEnds = escapeEnds.filter { backend.text(of: [$0], after: quote).count == 1 }
        }
        self.stringEscapeEnds = escapeEnds
        self.stringEscapeStarts = escapeEnds.isEmpty ? [] : escapeStarts
        // Decoders can drop the leading space of a token that they decode alone.
        if !quotationTexts.isEmpty, let quote = try? backend.tokenize("\"").first {
            quotationTexts = Dictionary(
                uniqueKeysWithValues: quotationTexts.keys.map { ($0, backend.text(of: [$0], after: quote)) }
            )
        }
        self.quotationTexts = quotationTexts
        self.digitEnds = digitEnds
        self.whitespaceEnds = whitespaceEnds
        self.stringEnds = Self.stringEnds(among: quoted, contentTokens: contentTokens, backend: backend)
        self.integerContent = integers
        self.decimalContent = decimals
        self.numberTexts = numberTexts
        self.numberEnds = numberEnds
        self.spacedSigns = spacedSigns
        self.unsignedStarts = unsignedStarts
        self.signedBrackets = signedBrackets
        self.emptyBrackets = emptyBrackets
        self.objectEnds = objectEnds
        self.valueStarts = valueStarts
        self.decimalStarts = decimalStarts
        self.booleanStarts = booleans
        self.nullStarts = nulls
        self.structureStarts = structures
    }

    /// Tokens whose first character after leading whitespace is `character`,
    /// one of the characters that open a value, separate items, or close an array or an object.
    func starting(with character: Character) -> Set<Int> {
        structureStarts[character] ?? []
    }

    /// The characters that can follow the backslash of an escape sequence.
    ///
    /// JSON also has escape sequences for the backspace, the form feed, and code points, which text doesn't need.
    private static let escapedCharacters: Set<Character> = ["\"", "\\", "/", "n", "r", "t"]

    /// What comes before a curly quotation mark, which shows what a `”` without an open quotation is.
    enum QuotationContext: CaseIterable {
        /// A `”` after a digit stands for inches or seconds.
        case digit
        /// A `”` after whitespace, or at the start of a string, starts a quotation, as in Swedish and Finnish.
        case whitespace
        case other

        init(after text: String) {
            // In JSON, a line break is an escape sequence. Most vocabularies have a token for it.
            self = text.hasSuffix("\\n") ? .whitespace : text.unicodeScalars.last.map(Self.init) ?? .other
        }

        init(after scalar: Unicode.Scalar) {
            switch scalar.properties.generalCategory {
            case .decimalNumber, .otherNumber: self = .digit
            default: self = scalar.properties.isWhitespace ? .whitespace : .other
            }
        }
    }

    /// Returns how many curly quotations are open after `text`, when `count` are open before it.
    ///
    /// The result is negative if a quotation ends that didn't start.
    /// German quotations start with `„` and end with `“`, which counts as the start of another one,
    /// so `”` stays possible after them.
    static func openQuotations(after text: String, count: Int = 0, in context: QuotationContext) -> Int {
        var count = count
        var context = context
        for scalar in text.unicodeScalars {
            switch (scalar, context) {
            case ("“", _), ("„", _): count += 1
            case ("”", _) where count > 0: count -= 1
            case ("”", .digit): break
            case ("”", .whitespace): count += 1
            case ("”", .other): return -1
            default: break
            }
            context = QuotationContext(after: scalar)
        }
        return count
    }

    /// Tokens with a `”` that neither ends a quotation nor can follow `context`.
    func misplacedQuotationMarks(in context: QuotationContext) -> Set<Int> {
        Set(quotationTexts.filter { Self.openQuotations(after: $0.value, in: context) < 0 }.keys)
    }

    private enum StringContent {
        case complete
        case startsEscape
    }

    /// Returns how `text` ends as the content of a JSON string, or `nil` when it isn't such content.
    private static func stringContent(_ text: some StringProtocol) -> StringContent? {
        var isEscaped = false
        for character in text {
            if isEscaped {
                guard escapedCharacters.contains(character) else { return nil }
                isEscaped = false
            } else if character == "\\" {
                isEscaped = true
            } else if !character.isValidJSONStringCharacter {
                return nil
            }
        }
        return isEscaped ? .startsEscape : .complete
    }

    private static func stringEnds<Backend: TokenBackend>(
        among tokens: [Int],
        contentTokens: [String: [Int]],
        backend: Backend
    ) -> [Int: StringEnd] {
        guard let quote = try? backend.tokenize("\"").first else { return [:] }
        var ends = [quote: StringEnd(content: nil, structure: "\"")]
        for token in tokens where token != quote {
            // Decoders can drop the leading space of a token that they decode alone.
            let text = backend.text(of: [token], after: quote)
            // The first quotation mark after complete content ends the string. Another one is escaped.
            let mark = text.indices.first { text[$0] == "\"" && stringContent(text[..<$0]) == .complete }
            guard let mark else { continue }
            let content = String(text[..<mark])
            let rest = text[mark...]
            guard rest.allSatisfy({ $0.isWhitespace || "\",:{}[]".contains($0) }) else { continue }
            let structure = rest.filter { !$0.isWhitespace }

            // SentencePiece vocabularies can write every quotation mark with a leading space,
            // which isn't content.
            if content.isEmpty || (content == " " && backend.text(of: [quote], after: quote).hasPrefix(" ")) {
                ends[token] = StringEnd(content: nil, structure: structure)
                continue
            }
            // Without a token that spells the content, the model's context and the JSON would differ.
            let spellings = [content, String(content.drop(while: { $0 == " " }))].flatMap { contentTokens[$0] ?? [] }
            if let match = spellings.first(where: { backend.text(of: [$0], after: quote) == content }) {
                ends[token] = StringEnd(content: match, structure: structure)
            }
        }
        return ends
    }

    /// JSON numbers accept ASCII digits only, not other Unicode number characters.
    private static func isASCIIDigit(_ character: Character) -> Bool {
        character >= "0" && character <= "9"
    }
}

/// Owned by one loaded tokenizer with immutable token text and special-token classification.
/// Replacing the tokenizer or special-token registry requires a new cache; changing only
/// end tokens does not. Vocabulary size indexes valid token-ID ranges, not tokenizer identity.
final class StructuredGenerationTokenCache: Sendable {
    private let tokensByVocabSize = Locked<[Int: StructuredGenerationTokenSets]>([:])

    func tokens<Backend: TokenBackend>(for backend: Backend) -> StructuredGenerationTokenSets {
        tokensByVocabSize.withLock { entries in
            if let tokens = entries[backend.vocabSize] {
                return tokens
            }
            // Hold this owner's lock through construction and publication so concurrent
            // first use performs one scan. Classification does no inference or async work
            // and must not recursively access this cache. No backend is retained.
            let tokens = StructuredGenerationTokenSets(backend: backend)
            entries[backend.vocabSize] = tokens
            return tokens
        }
    }
}

// MARK: - JSON Generator

/// Generates JSON that conforms to a schema using constrained token sampling.
struct ConstrainedJSONGenerator<Backend: TokenBackend> {
    /// The part of the token budget that one free string can use, as a divisor.
    ///
    /// A small model can repeat itself until the tokens run out,
    /// and the values after such a string need tokens too.
    private static var freeStringBudgetDivisor: Int { 2 }

    /// Upper bounds for numeric token generation heuristics.
    private static var maxIntegerTokenLimit: Int { 20 }
    private static var maxDecimalTokenLimit: Int { 32 }
    /// The largest part of the token budget to keep free for long numbers, as a divisor.
    private static var numberMarginDivisor: Int { 16 }
    /// The number of open arrays and objects from which the model gets only what the schema requires.
    ///
    /// In a schema that contains itself, a model can open one level after another until the tokens run out.
    /// What reads the JSON recurses for each level, and overflows the stack of a concurrency thread
    /// at about 200 levels in a debug build.
    /// This leaves room for required values below ``JSONCompleter/maximumDepth``.
    private static var maximumNesting: Int { 100 }

    /// Includes sampled content and forced syntax decoded through the backend.
    var generatedTokenCount: Int { backend.totalTokenBudget - backend.remainingTokens }

    private var backend: Backend
    private let schema: GenerationSchema
    private var emittedText = ""
    /// Structure that the model sampled at the end of the last value, and that isn't written yet.
    private var sampledStructure = ""
    private let quoteToken: Int

    private let tokens: StructuredGenerationTokenSets
    private let stringInitialAllowedTokens: Set<Int>
    /// The tokens that can continue a string while no curly quotation is open in it.
    private let stringContinuationAllowedTokens: [StructuredGenerationTokenSets.QuotationContext: Set<Int>]
    /// The tokens that can continue a string while a curly quotation is open in it.
    private let quotationAllowedTokens: Set<Int>
    /// Tokens that end a string without adding content to it.
    private let stringTerminators: Set<Int>
    private let numberTerminators: Set<Int>

    private let sizes: StructuredGenerationSizes
    /// The tokens that the structure after the current value typically takes.
    private var reservedTokens = 0
    /// Room for a number longer than its typical size, because a number can't be cut.
    private let numberMargin: Int
    /// The tokens that numbers took beyond their typical size, without those in optional array items.
    private var extraNumberTokens = 0
    /// The most of these tokens that an item of each array schema took, beyond the margin.
    ///
    /// Numbers as long as those before must fit in another item, also when it starts a new array.
    private var extraItemTokens: [(items: GenerationSchema.Node, tokens: Int)] = []
    /// The tokens that the current value, with what is optional in it, can use.
    private var availableTokens: Int { backend.remainingTokens - reservedTokens - numberMargin }
    /// The number of arrays and objects that are open.
    private var nesting = 0
    /// What can come after the current value in each array and object around it, the innermost last.
    private var surroundings: [Surrounding] = []
    /// The tokens for the parts of a value that the schema doesn't require, such as another item of an array.
    private var optionalTokens: Int { nesting < Self.maximumNesting ? availableTokens : 0 }

    /// What can come after a value in the array or object that has it, by the schema.
    ///
    /// The tokens can still leave no room for what the schema allows.
    private struct Surrounding {
        /// The bracket or brace that ends the array or object.
        let end: Character
        let canEnd: Bool
        let canContinue: Bool
    }

    /// Creates a constrained JSON generator.
    ///
    /// - Parameters:
    ///   - backend: A backend that provides tokenization and sampling.
    ///   - schema: The generation schema to satisfy.
    ///   - tokenCache: The loaded tokenizer's cache, or nil to classify fresh token sets.
    /// - Throws: ``ConstrainedGenerationError`` when required tokens cannot be tokenized.
    init(
        backend: Backend,
        schema: GenerationSchema,
        tokenCache: StructuredGenerationTokenCache? = nil
    ) throws {
        self.backend = backend
        self.schema = schema

        let quoteToken = try Self.singleToken(for: "\"", backend: backend)
        self.quoteToken = quoteToken

        var structuralTokens = Set<Int>()
        for structuralText in [",", "}", "]", ":"] {
            let token = try Self.singleToken(for: structuralText, backend: backend)
            structuralTokens.insert(token)
        }
        let tokens = tokenCache?.tokens(for: backend) ?? StructuredGenerationTokenSets(backend: backend)
        self.tokens = tokens
        self.numberTerminators = tokens.numberEnds.union(structuralTokens).subtracting(backend.endTokens)
        self.stringTerminators = Set(tokens.stringEnds.filter { $0.value.content == nil }.keys)

        let stringContentTokens = tokens.stringContent.union(tokens.stringEscapeStarts).subtracting(backend.endTokens)
        self.stringInitialAllowedTokens = stringContentTokens.subtracting(
            tokens.misplacedQuotationMarks(in: .whitespace)
        )
        let quotationAllowedTokens =
            stringContentTokens
            .union(tokens.stringEnds.keys)
            .union(backend.endTokens)
        self.quotationAllowedTokens = quotationAllowedTokens
        self.stringContinuationAllowedTokens = Dictionary(
            uniqueKeysWithValues: StructuredGenerationTokenSets.QuotationContext.allCases.map { context in
                (context, quotationAllowedTokens.subtracting(tokens.misplacedQuotationMarks(in: context)))
            }
        )

        let longestNumber = schema.numbers.map(Self.tokenLimit).max() ?? 0
        self.numberMargin = min(
            max(0, longestNumber - StructuredGenerationSizes.numberTokens),
            backend.totalTokenBudget / Self.numberMarginDivisor
        )

        var tokenCounts: [String: Int] = [:]
        self.sizes = try StructuredGenerationSizes(schema: schema) { text in
            if let count = tokenCounts[text] { return count }
            let count = try backend.tokenize(text).count
            tokenCounts[text] = count
            return count
        }
    }

    /// Generates a JSON string that conforms to the schema.
    ///
    /// - Parameter requestedTokens: The token limit of the request, or `nil` when the context's limit isn't known.
    ///   A smaller budget means that the context set it,
    ///   so a larger ``GenerationOptions/maximumResponseTokens`` can't help.
    /// - Returns: A JSON string that satisfies the schema. If the backend emits
    ///   an end token early, the partial output is returned.
    /// - Throws: ``ConstrainedGenerationError`` if generation fails, or
    ///   ``LanguageModelSession/GenerationError/exceededContextWindowSize(_:)``
    ///   if the budget runs out and the context set it.
    mutating func generate(requestedTokens: Int? = nil) async throws -> String {
        // No number of tokens is enough for such a value.
        if let name = try sizes.endlessDefinition(in: schema.root, defs: schema.defs) {
            throw ConstrainedGenerationError.endlessValue(name)
        }
        do {
            return try await generateNode(schema.root)
        } catch let error as ConstrainedGenerationError {
            if case .earlyTermination(let partial) = error {
                return partial
            }
            if case .tokenBudgetExceeded = error, let requestedTokens, backend.totalTokenBudget < requestedTokens {
                throw LanguageModelSession.GenerationError.exceededContextWindowSize(
                    .init(
                        debugDescription:
                            "The response needs more than the \(backend.totalTokenBudget) tokens "
                            + "that the prompt leaves in the model's context"
                    )
                )
            }
            throw error
        }
    }

    private static func singleToken(for text: String, backend: Backend) throws -> Int {
        let tokens = try backend.tokenize(text)
        guard tokens.count == 1, let token = tokens.first else {
            throw ConstrainedGenerationError.unsupportedTokenizer("Expected single-token encoding for '\(text)'")
        }
        return token
    }

    private mutating func emit(_ text: String) async throws -> String {
        for token in try backend.tokenize(text) {
            guard backend.remainingTokens > 0 else {
                throw ConstrainedGenerationError.tokenBudgetExceeded
            }
            try await backend.decode(token)
        }
        record(text)
        return text
    }

    /// Adds `text`, which the backend decoded, to the output.
    ///
    /// Structure that the model sampled earlier stays known only while the output follows it.
    private mutating func record(_ text: String) {
        emittedText += text
        sampledStructure =
            sampledStructure.hasPrefix(text) ? String(sampledStructure.dropFirst(text.count)) : ""
    }

    /// A free string leaves its closing quotation mark and the reserved tokens,
    /// but it can always have a typical length.
    private func maxFreeStringTokens() -> Int {
        let limit = min(availableTokens - 1, backend.totalTokenBudget / Self.freeStringBudgetDivisor)
        return min(max(limit, StructuredGenerationSizes.stringTokens), backend.remainingTokens - 1)
    }

    /// Generates the content of a string, escaped for JSON, which is also the text that the model sees.
    ///
    /// A small model can write `”` where it means to end the string, and then the rest of the JSON as text.
    /// So the string can have that mark only where text has it: at the end of a quotation, after a digit,
    /// and before a word.
    private mutating func generateFreeString(maxTokens: Int) async throws -> String {
        var tokens: [Int] = []
        var end: StructuredGenerationTokenSets.StringEnd?
        var isEscaped = false
        var openQuotations = 0
        var context = StructuredGenerationTokenSets.QuotationContext.whitespace

        while backend.remainingTokens > 0, tokens.count < maxTokens {
            var allowed =
                if tokens.isEmpty {
                    stringInitialAllowedTokens
                } else if openQuotations > 0 {
                    quotationAllowedTokens
                } else {
                    stringContinuationAllowedTokens[context] ?? []
                }
            if isEscaped {
                allowed = self.tokens.stringEscapeEnds
            } else if tokens.count == maxTokens - 1 {
                // An escape sequence that starts here couldn't be complete.
                allowed.subtract(self.tokens.stringEscapeStarts)
            }
            let token = try await backend.sample(from: allowed)
            if backend.endTokens.contains(token) {
                throw ConstrainedGenerationError.earlyTermination(
                    emittedText + backend.text(of: tokens, after: quoteToken)
                )
            }
            // Only the content before the quotation mark is decoded. The caller writes the mark.
            end = isEscaped ? nil : self.tokens.stringEnds[token]
            guard let content = end == nil ? token : end?.content else { break }
            tokens.append(content)
            if let text = self.tokens.quotationTexts[content] {
                openQuotations = max(
                    0,
                    StructuredGenerationTokenSets.openQuotations(after: text, count: openQuotations, in: context)
                )
            }
            context =
                if self.tokens.digitEnds.contains(content) {
                    .digit
                } else if self.tokens.whitespaceEnds.contains(content) {
                    .whitespace
                } else {
                    .other
                }
            isEscaped = !isEscaped && self.tokens.stringEscapeStarts.contains(content)
            try await backend.decode(content)
            if end != nil { break }
        }

        let result = backend.text(of: tokens, after: quoteToken)
        record(result)
        sampledStructure = end?.structure ?? ""
        return result
    }

    /// Generates the content of a string that is one of `choices`, escaped for JSON.
    ///
    /// The caller must emit the closing quotation mark, which this doesn't decode.
    ///
    /// - Returns: The escaped text, and the position in `choices` of the choice,
    ///   or `nil` when the budget runs out before one is complete.
    private mutating func generateStringChoice(_ choices: [String]) async throws -> (json: String, index: Int?) {
        let escapedChoices = try choices.map { try GenerationSchema.escapedForJSON($0) }
        let choice = try await generateIndexedChoice(escapedChoices, terminators: stringTerminators)
        return (choice.text, choice.index)
    }

    private mutating func generateChoice(_ candidates: [String]) async throws -> String {
        let choice = try await generateIndexedChoice(candidates)
        guard choice.index != nil else { throw ConstrainedGenerationError.tokenBudgetExceeded }
        return choice.text
    }

    /// Generates one of `candidates`.
    ///
    /// When one choice is complete and longer ones continue it,
    /// the model selects the complete one by sampling one of `terminators`.
    /// This doesn't decode it, so the caller must emit the quotation mark.
    /// Without terminators, the complete choice ends the generation.
    ///
    /// - Parameters:
    ///   - sample: A token that the model already sampled, which the choice starts with if a candidate does.
    ///   - joinedNames: The positions of the candidates that are the name of a property
    ///     whose value ``canJoinName(_:)``. The token that ends such a name can show how the value starts.
    /// - Returns: The choice the sampled tokens spell, and its position in `candidates`.
    ///   The tokens can decode to other text, like a piece with a leading space,
    ///   so the choice comes from the token IDs.
    ///   When the budget runs out before a choice is complete,
    ///   the text is what the tokens decode to and the position is `nil`.
    private mutating func generateIndexedChoice(
        _ candidates: [String],
        terminators: Set<Int> = [],
        startingWith sample: Int? = nil,
        joinedNames: Set<Int> = []
    ) async throws -> (text: String, index: Int?) {
        guard !candidates.isEmpty else {
            throw ConstrainedGenerationError.tokenizationFailed
        }

        let tokenized = try candidates.map { try backend.tokenize($0) }
        for (candidate, tokens) in zip(candidates, tokenized) {
            if candidate.isEmpty { continue }
            if tokens.isEmpty {
                throw ConstrainedGenerationError.tokenizationFailed
            }
        }

        var prefixes = Array(tokenized.indices)
        var emitted = ""
        var structure = ""
        var position = 0

        while backend.remainingTokens > 0 {
            let isComplete = prefixes.contains { tokenized[$0].count == position }
            var allowed = Set(
                prefixes.compactMap { index -> Int? in
                    guard position < tokenized[index].count else { return nil }
                    return tokenized[index][position]
                }
            )
            if isComplete {
                guard !terminators.isEmpty, !allowed.isEmpty else { break }
                allowed.formUnion(terminators)
            }

            var valueStarts: [Int: String] = [:]
            let last = tokenized[prefixes[0]][position...]
            if prefixes.count == 1, joinedNames.contains(prefixes[0]), last.count == 1, let end = last.first {
                valueStarts = tokens.valueStarts[backend.tokenText(end) ?? ""] ?? [:]
                allowed.formUnion(valueStarts.keys)
            }

            var token: Int
            if position == 0, let sample, allowed.contains(sample) {
                token = sample
            } else {
                token = try await backend.sample(from: allowed)
            }
            if backend.endTokens.contains(token) {
                throw ConstrainedGenerationError.earlyTermination(emittedText + emitted)
            }
            if isComplete, terminators.contains(token) {
                structure = tokens.stringEnds[token]?.structure ?? ""
                break
            }
            if let value = valueStarts[token], let end = last.first {
                structure = value
                token = end
            }
            emitted += backend.tokenText(token) ?? ""
            try await backend.decode(token)

            prefixes = prefixes.filter { tokenized[$0].count > position && tokenized[$0][position] == token }
            position += 1
            if prefixes.isEmpty { break }
        }

        let index = prefixes.first { tokenized[$0].count == position }
        let text = index.map { candidates[$0] } ?? emitted
        record(text)
        if !structure.isEmpty { sampledStructure = structure }
        return (text, index)
    }

    /// The most tokens that a number can take.
    private static func tokenLimit(for node: GenerationSchema.NumberNode) -> Int {
        let limit = node.isInteger ? maxIntegerTokenLimit : maxDecimalTokenLimit

        // Room for the longest integer the bounds allow, its sign included.
        if case .integer(_, .closed(let range)) = node {
            let digits = max(String(range.lowerBound.magnitude).count, String(range.upperBound.magnitude).count)
            return max(limit, digits + 1)
        }
        return limit
    }

    /// Generates a number that is valid wherever the model ends it.
    ///
    /// The model can write only what leads to a number within the bounds of `node`,
    /// and it can end only such a number.
    private mutating func generateNumber(_ node: GenerationSchema.NumberNode) async throws -> String {
        let number = StructuredGenerationNumber(node: node)
        let numericTokens = node.isInteger ? tokens.integerContent : tokens.decimalContent
        var result = ""
        let maxTokens = Self.tokenLimit(for: node)
        var generatedTokens = 0
        var structure = ""
        let canBeNegative = number.canStart(with: "-")

        // The structure before the number, like `,-`, can already have its sign.
        if canBeNegative, sampledStructure == "-" {
            result = try await emit("-")
            generatedTokens = 1
        }

        while generatedTokens < maxTokens {
            let isLast = generatedTokens == maxTokens - 1
            var candidates = numericTokens.filter { token in
                let text = result + (tokens.numberTexts[token] ?? "")
                return isLast ? number.isComplete(text) : number.canStart(with: text)
            }
            guard backend.remainingTokens > 0 else {
                // The limit can cut a number that is valid without its last digits, like 19 for 1969.
                if number.isComplete(result), candidates.isEmpty { break }
                throw ConstrainedGenerationError.tokenBudgetExceeded
            }
            if number.isComplete(result) {
                candidates.formUnion(numberTerminators)
                // After an integer that is the whole response, a model ends its turn.
                // Without that token, it can choose another digit.
                // Small models also end their turn at the decimal point of a number, which would cut it.
                if node.isInteger, emittedText == result { candidates.formUnion(backend.turnEndTokens) }
            }
            guard !candidates.isEmpty else {
                throw ConstrainedGenerationError.numberOutOfRange(
                    "No number that the schema allows starts with '\(result)'"
                )
            }
            // A model that writes a space before a number can join it to the sign.
            // Without that token, the model would choose a digit, and the sign would be lost.
            let token =
                if result.isEmpty, canBeNegative {
                    try await sampleStart(from: candidates.union(tokens.spacedSigns))
                } else {
                    try await backend.sample(from: candidates)
                }
            if backend.endTokens.contains(token) {
                throw ConstrainedGenerationError.earlyTermination(emittedText)
            }
            if result.isEmpty, tokens.spacedSigns.contains(token) {
                result = try await emit("-")
                generatedTokens += 1
                continue
            }
            guard let text = tokens.numberTexts[token] else {
                structure = self.structure(of: token)
                break
            }

            result += text
            record(text)
            generatedTokens += 1
            try await backend.decode(token)
        }

        sampledStructure = structure
        extraNumberTokens += max(0, generatedTokens - StructuredGenerationSizes.numberTokens)
        return result
    }

    /// Samples among `starts`, the tokens that can start a value, without decoding the sample.
    ///
    /// Most vocabularies join a space to a sign, but not to a digit, so a model writes the space alone before a digit.
    /// If it couldn't choose that token, it would choose the sign, and the number would become negative.
    /// So after a sample of the space, this samples again among the tokens that don't start with one.
    private mutating func sampleStart(from starts: Set<Int>) async throws -> Int {
        let token = try await backend.sample(from: starts.union(tokens.unsignedStarts))
        guard tokens.unsignedStarts.contains(token) else { return token }
        return try await backend.sample(from: starts.subtracting(tokens.numberEnds))
    }

    private mutating func generateNode(_ node: GenerationSchema.Node) async throws -> String {
        guard backend.remainingTokens > 0 else {
            throw ConstrainedGenerationError.tokenBudgetExceeded
        }

        switch node {
        case .object(let objectNode):
            return try await generateObject(objectNode)
        case .array(let arrayNode):
            nesting += 1
            defer { nesting -= 1 }
            return try await generateArray(arrayNode)
        case .string(let stringNode):
            return try await generateString(stringNode)
        case .number(let numberNode):
            return try await generateNumber(numberNode)
        case .boolean:
            return try await generateChoice(["true", "false"])
        case .null:
            return try await emit("null")
        case .ref(let typeName):
            guard let referenced = schema.defs[typeName] else {
                throw ConstrainedGenerationError.missingReference(typeName)
            }
            // A definition that is only a reference can lead back to itself.
            if case .ref = referenced { return try await generateAnyOf([referenced]) }
            return try await generateNode(referenced)
        case .anyOf(let variants):
            guard !variants.isEmpty else {
                throw ConstrainedGenerationError.emptyAnyOf
            }
            return try await generateAnyOf(variants)
        }
    }

    /// Lets the model choose a variant of an `anyOf`.
    ///
    /// Samples once, without decoding, among the tokens that can start each variant and
    /// continues with the variants that can start with the sample, as
    /// ``sampleWhetherToCloseEmptyArray(items:)`` does for an array's first item.
    /// Object variants all start with `{`, so the keys the model emits tell them apart.
    /// Other variants that start alike, like two strings, fall back to the first of them.
    private mutating func generateAnyOf(_ variants: [GenerationSchema.Node]) async throws -> String {
        let candidates = try offeredVariants(of: .anyOf(variants))
        guard let first = candidates.first else {
            throw ConstrainedGenerationError.emptyAnyOf
        }
        guard candidates.count > 1 else {
            return try await generateNode(first)
        }

        let matching = try await variantsStartingWithSample(candidates).map { candidates[$0] }
        let objects = matching.compactMap { variant -> GenerationSchema.ObjectNode? in
            if case .object(let object) = variant { return object }
            return nil
        }
        if objects.count > 1, objects.count == matching.count {
            return try await generateObject(oneOf: objects).output
        }
        // Known limitation: variants that start alike but aren't all objects (two strings,
        // integer and number, two arrays) can't be told apart by their first token, so the
        // first of them is generated.
        return try await generateNode(matching[0])
    }

    /// The flattened variants of `node` that the model can choose from.
    ///
    /// The size of a union is that of its smallest variant, so a larger one,
    /// like the next node of a list, is offered only when a typical one fits and leaves `reserve` tokens.
    private func offeredVariants(
        of node: GenerationSchema.Node,
        leaving reserve: Int = 0
    ) throws -> [GenerationSchema.Node] {
        let tokens = try max(sizes.size(of: node), optionalTokens - reserve)
        return try flattenedVariants([node]).filter { try sizes.size(of: $0) <= tokens }
    }

    /// Resolves references and flattens nested unions, keeping declaration order.
    ///
    /// Each definition is expanded at most once: a later reference to it, including one
    /// from inside itself, would only repeat variants already in the list. That keeps the
    /// result linear in the number of definitions, where expanding every reference would
    /// double the list at each union that refers to the same definition twice.
    private func flattenedVariants(_ variants: [GenerationSchema.Node]) throws -> [GenerationSchema.Node] {
        var expanded = Set<String>()
        return try flattenedVariants(variants, expanded: &expanded)
    }

    private func flattenedVariants(
        _ variants: [GenerationSchema.Node],
        expanded: inout Set<String>
    ) throws -> [GenerationSchema.Node] {
        var flattened: [GenerationSchema.Node] = []
        for variant in variants {
            switch variant {
            case .ref(let typeName):
                guard let referenced = schema.defs[typeName] else {
                    throw ConstrainedGenerationError.missingReference(typeName)
                }
                guard expanded.insert(typeName).inserted else { continue }
                flattened += try flattenedVariants([referenced], expanded: &expanded)
            case .anyOf(let nested):
                flattened += try flattenedVariants(nested, expanded: &expanded)
            default:
                flattened.append(variant)
            }
        }
        return flattened
    }

    /// Samples among the tokens that can start each variant, without decoding the sample,
    /// and returns the positions of the variants that can start with it. Returns every
    /// position without sampling when the variants all start alike.
    private mutating func variantsStartingWithSample(
        _ variants: [GenerationSchema.Node]
    ) async throws -> [Int] {
        // The structure before the value, like `,-`, can already have the sign of a number.
        // It can also have the bracket of an array. That shows the choice only between arrays and null,
        // because the token before didn't offer the starts of other values, like `":"`.
        let first = sampledStructure.first
        if try sampledStructure == "-" || (first == "[" && isArrayOrNull(.anyOf(variants))), let first {
            let matching = variants.indices.filter { canStart(variants[$0], with: first) }
            if !matching.isEmpty { return matching }
        }
        let starts = try variants.map { try itemStartTokens(for: $0) }
        guard starts.dropFirst().contains(where: { $0 != starts[0] }) else {
            return Array(variants.indices)
        }
        let allowed = starts.reduce(into: Set<Int>()) { $0.formUnion($1) }
        guard !allowed.isEmpty else { return Array(variants.indices) }
        let token =
            if variants.contains(where: { canStart($0, with: "-") }) {
                try await sampleStart(from: allowed)
            } else {
                try await backend.sample(from: allowed)
            }
        let matching = starts.indices.filter { starts[$0].contains(token) }
        return matching.isEmpty ? Array(variants.indices) : matching
    }

    private mutating func generateObject(_ node: GenerationSchema.ObjectNode) async throws -> String {
        try await generateObject(oneOf: [node]).output
    }

    /// Generates an object matching one of `variants`.
    ///
    /// With several variants, the mask offers the keys of every variant still in play, and
    /// each emitted key keeps only the variants that declare it.
    /// When the variants are the cases of an enumeration with associated values,
    /// the object starts with the case's `type`, whose value chooses the case.
    ///
    /// - Parameters:
    ///   - variants: The variants that the model can choose from.
    ///   - reserves: The tokens to leave after the object for each variant, or `nil` for none.
    /// - Returns: The object, and the positions in `variants` of the variants it still matches.
    private mutating func generateObject(
        oneOf variants: [GenerationSchema.ObjectNode],
        leaving reserves: [Int]? = nil
    ) async throws -> (output: String, live: [Int]) {
        // Object *key set* is model-driven under the JSON grammar. The previous
        // implementation pre-filtered optional properties with a hash of the field
        // name XOR the token budget, so each optional was always-on or always-off
        // for a given budget — decided before the model was consulted.
        //
        // After each property the mask permits any not-yet-emitted key of a live
        // variant, and permits `}` once some live variant has all of its required
        // properties. For schemas with no required properties that makes `{}`
        // reachable (schema-valid, and what the model asked for) — a visible
        // behaviour change for such schemas.
        nesting += 1
        defer { nesting -= 1 }
        var live = Array(variants.indices)
        var emittedKeys = Set<String>()
        var output = try await emit("{")

        let sizesByKey = try variants.map { variant in
            try Dictionary(uniqueKeysWithValues: variant.properties.map { ($0, try sizes.size(ofKey: $0, $1)) })
        }
        /// The tokens for the closing brace, the required properties that the variant at `index` still misses,
        /// and what follows the object.
        func tokensToFinish(_ index: Int) -> Int {
            variants[index].required.subtracting(emittedKeys)
                .reduce(1 + (reserves?[index] ?? 0)) { $0 + (sizesByKey[index][$1] ?? 0) }
        }
        /// Whether the object has all required properties of the variant at `index`.
        func isComplete(_ index: Int) -> Bool {
            let variant = variants[index]
            return variant.required.allSatisfy { emittedKeys.contains($0) || variant.properties[$0] == nil }
        }

        // Like Foundation Models, the object of an enumeration case starts with its `type`,
        // whose value chooses the case. Other unions follow the keys the model writes.
        if variants.count > 1, let key = try caseTypeKey(of: variants) {
            output += try await emit("\(try GenerationSchema.jsonString(key)):")
            emittedKeys.insert(key)
            output += try await generateValue(
                forKey: key,
                of: variants,
                narrowing: &live,
                leaving: live.map(tokensToFinish)
            )
        }

        while true {
            // A string that several variants share can leave too few tokens for the larger ones.
            let tokens = max(optionalTokens, live.map(tokensToFinish).min() ?? 1)
            live = live.filter { tokensToFinish($0) <= tokens }

            let closable = live.filter(isComplete)
            let canClose = !closable.isEmpty
            let emittedAnyProperty = !emittedKeys.isEmpty
            // An optional key is offered when its typical value fits before the required structure of its variant.
            var keysByVariant: [Int: Set<String>] = [:]
            for index in live {
                let spareTokens = optionalTokens - tokensToFinish(index)
                for (key, size) in sizesByKey[index] where !emittedKeys.contains(key) {
                    let isRequired = variants[index].required.contains(key)
                    if isRequired || size <= spareTokens {
                        keysByVariant[index, default: []].insert(key)
                    }
                }
            }
            let keysToOffer = keysByVariant.values.reduce(into: Set<String>()) { $0.formUnion($1) }.sorted()
            // Required keys are always offered, so every live variant is complete.
            if keysToOffer.isEmpty { break }

            let candidates: [String] = try keysToOffer.map { key in
                let prefix = emittedAnyProperty ? "," : ""
                return try "\(prefix)\(GenerationSchema.jsonString(key)):"
            }
            // Closing is legal once some live variant has all of its required properties.
            // The model may leave remaining optionals out; that is schema-valid JSON.
            var sample: Int?
            if canClose {
                let choice = try await sampleWhetherToClose(with: "}", orContinueWith: emittedAnyProperty ? "," : "\"")
                if choice.closes {
                    live = closable
                    break
                }
                sample = choice.sample
            }

            let joinedNames = keysToOffer.indices.filter { index in
                live.contains { variants[$0].properties[keysToOffer[index]].map(canJoinName) ?? false }
            }
            let (choice, index) = try await generateIndexedChoice(
                candidates,
                startingWith: sample,
                joinedNames: Set(joinedNames)
            )
            guard let index else {
                throw ConstrainedGenerationError.tokenBudgetExceeded
            }
            output += choice

            let key = keysToOffer[index]
            live = live.filter { keysByVariant[$0]?.contains(key) == true }
            guard !live.isEmpty else {
                throw ConstrainedGenerationError.tokenizationFailed
            }
            emittedKeys.insert(key)
            surroundings.append(
                Surrounding(
                    end: "}",
                    canEnd: live.contains(where: isComplete),
                    canContinue: live.contains { !emittedKeys.isSuperset(of: variants[$0].properties.keys) }
                )
            )
            output += try await generateValue(
                forKey: key,
                of: variants,
                narrowing: &live,
                leaving: live.map(tokensToFinish)
            )
            surroundings.removeLast()
        }

        try await sampleEndOfObject()
        output += try await emit("}")
        return (output, live)
    }

    /// Generates a value of `node` that leaves `reserve` more tokens for the structure after it.
    private mutating func generateNode(_ node: GenerationSchema.Node, leaving reserve: Int) async throws -> String {
        reservedTokens += reserve
        let output = try await generateNode(node)
        reservedTokens -= reserve
        return output
    }

    /// Generates the value of `key`, keeping in `live` only the variants whose schema for
    /// it the value matches.
    ///
    /// Variants that agree on the key's schema all stay. Variants that name themselves with
    /// a string choice, like the `type` of an enum case, are told apart by the choice.
    /// Variants whose values are all objects are told apart by the keys of the nested
    /// object. Otherwise the value's first token chooses, and the first matching variant stays.
    ///
    /// The value leaves the tokens in `reserves`, one for each variant in `live`, of a variant that stays.
    /// When several stay, the one that needs the fewest counts, so a larger one doesn't cut the value.
    private mutating func generateValue(
        forKey key: String,
        of variants: [GenerationSchema.ObjectNode],
        narrowing live: inout [Int],
        leaving reserves: [Int]
    ) async throws -> String {
        let nodes = live.compactMap { variants[$0].properties[key] }
        guard let first = nodes.first, nodes.count == live.count else {
            throw ConstrainedGenerationError.tokenizationFailed
        }
        // Descriptions don't change what gets generated, so variants whose schemas for
        // this key differ only in their descriptions all stay live.
        let comparable = nodes.map { withoutDescriptions($0) }
        if comparable.allSatisfy({ $0 == comparable[0] }) {
            return try await generateNode(first, leaving: reserves.min() ?? 0)
        }

        let choices = try nodes.map { try stringChoices(of: $0) }
        if choices.allSatisfy({ $0 != nil }) {
            var all: [String] = []
            for choice in choices.compactMap({ $0 }).joined() where !all.contains(choice) {
                all.append(choice)
            }
            var output = try await emit("\"")
            let (value, index) = try await generateStringChoice(all)
            output += value
            output += try await emit("\"")
            // Without a choice, the budget ran out and the live variants stay as they were.
            if let index {
                live = zip(live, choices).filter { $0.1?.contains(all[index]) == true }.map(\.0)
            }
            return output
        }

        let starting = try await variantsStartingWithSample(nodes)
        if let objects = try distinctObjects(in: starting.map { nodes[$0] }, leaving: starting.map { reserves[$0] }) {
            // Every value is an object and they all start with `{`, so the nested keys
            // choose: the variants stay whose nested object the generated one still matches.
            let (output, survivors) = try await generateObject(
                oneOf: objects.map(\.object),
                leaving: objects.map { $0.owners.map { reserves[starting[$0]] }.min() ?? 0 }
            )
            let kept = Set(survivors.flatMap { objects[$0].owners })
            live = kept.sorted().map { live[starting[$0]] }
            return output
        }

        // Same limitation as in `generateAnyOf(_:)`: among values that start alike, the first
        // variant's schema is used.
        let chosen = nodes[starting[0]]
        let chosenShape = comparable[starting[0]]
        let staying = live.indices.filter { comparable[$0] == chosenShape }
        live = staying.map { live[$0] }
        return try await generateNode(chosen, leaving: staying.map { reserves[$0] }.min() ?? 0)
    }

    /// The distinct objects that `nodes` resolve to, each with the positions in `nodes` that
    /// can be it, or `nil` when a node can be something other than an object.
    ///
    /// Each object leaves the tokens in `reserves` of its node.
    private func distinctObjects(
        in nodes: [GenerationSchema.Node],
        leaving reserves: [Int]
    ) throws -> [(object: GenerationSchema.ObjectNode, owners: [Int])]? {
        var objects: [(object: GenerationSchema.ObjectNode, shape: GenerationSchema.Node, owners: [Int])] = []
        for (position, node) in nodes.enumerated() {
            let flattened = try offeredVariants(of: node, leaving: reserves[position])
            guard !flattened.isEmpty else { return nil }
            for variant in flattened {
                guard case .object(let object) = variant else { return nil }
                let shape = withoutDescriptions(variant)
                if let index = objects.firstIndex(where: { $0.shape == shape }) {
                    if !objects[index].owners.contains(position) {
                        objects[index].owners.append(position)
                    }
                } else {
                    objects.append((object, shape, [position]))
                }
            }
        }
        return objects.map { ($0.object, $0.owners) }
    }

    /// How many references one ``withoutDescriptions(_:)`` call resolves before it leaves the
    /// rest as references.
    private static var comparableReferenceBudget: Int { 256 }

    /// `node` without any descriptions, so nodes that generate the same values compare equal.
    ///
    /// References are resolved, except one already being resolved further up, which stays a
    /// reference so a recursive definition can't expand forever. Resolution also stops after
    /// ``comparableReferenceBudget`` references: a definition that refers to another one twice,
    /// at each level, would otherwise expand exponentially. A reference left unresolved only
    /// compares equal to the same reference, so two schemas then differ sooner, never later.
    private func withoutDescriptions(_ node: GenerationSchema.Node) -> GenerationSchema.Node {
        var budget = Self.comparableReferenceBudget
        return withoutDescriptions(node, resolving: [], budget: &budget)
    }

    private func withoutDescriptions(
        _ node: GenerationSchema.Node,
        resolving: Set<String>,
        budget: inout Int
    ) -> GenerationSchema.Node {
        switch node {
        case .object(var object):
            object.description = nil
            for key in object.properties.keys.sorted() {
                object.properties[key] = withoutDescriptions(
                    object.properties[key]!,
                    resolving: resolving,
                    budget: &budget
                )
            }
            return .object(object)
        case .array(var array):
            array.description = nil
            array.items = withoutDescriptions(array.items, resolving: resolving, budget: &budget)
            return .array(array)
        case .string(var string):
            string.description = nil
            return .string(string)
        case .number(var number):
            number.description = nil
            return .number(number)
        case .anyOf(let variants):
            var stripped: [GenerationSchema.Node] = []
            for variant in variants {
                stripped.append(withoutDescriptions(variant, resolving: resolving, budget: &budget))
            }
            return .anyOf(stripped)
        case .ref(let typeName):
            guard budget > 0, !resolving.contains(typeName), let referenced = schema.defs[typeName] else {
                return node
            }
            budget -= 1
            return withoutDescriptions(referenced, resolving: resolving.union([typeName]), budget: &budget)
        case .boolean, .null:
            return node
        }
    }

    /// The key that names the case, if every variant is the object of a different case
    /// of an enumeration with associated values.
    ///
    /// That's a required `type` with a different single string choice in each variant,
    /// as `GenerationSchema(type:description:cases:)` writes it.
    private func caseTypeKey(of variants: [GenerationSchema.ObjectNode]) throws -> String? {
        let key = GenerationSchema.caseTypeProperty
        var names = Set<String>()
        for variant in variants {
            guard variant.required.contains(key),
                let node = variant.properties[key],
                let choices = try stringChoices(of: node), choices.count == 1,
                names.insert(choices[0]).inserted
            else { return nil }
        }
        return key
    }

    /// The choices of a string enum without a pattern, through references.
    private func stringChoices(of node: GenerationSchema.Node) throws -> [String]? {
        let flattened = try flattenedVariants([node])
        guard flattened.count == 1, case .string(let string) = flattened[0], string.pattern == nil,
            let choices = string.enumChoices, !choices.isEmpty
        else { return nil }
        return choices
    }

    private mutating func generateArray(_ node: GenerationSchema.ArrayNode) async throws -> String {
        // Array *length* is model-driven under the JSON grammar — same family of fix as
        // model-driven optional object keys. After each element the mask permits both
        // continuing (`,`) and closing (`]`), subject to schema `minItems` / `maxItems`.
        // A budget-derived fixed count (or `totalTokenBudget % rangeSize`) would force the
        // same length for every document and invent filler or truncate real items.
        let minItems = max(0, node.minItems ?? 0)
        let maxItems = node.maxItems

        if let maxItems, minItems > maxItems {
            throw ConstrainedGenerationError.invalidArrayBounds(
                "Minimum items \(minItems) exceeds maximum \(maxItems)"
            )
        }

        // An item, with its comma or the closing bracket
        let itemTokens = try 1 + sizes.size(of: node.items)
        let extra = extraItemTokens.firstIndex { $0.items == node.items } ?? extraItemTokens.count
        if extra == extraItemTokens.count { extraItemTokens.append((node.items, 0)) }
        // After a bracket alone, a model that knows a token for both brackets, or for the bracket and a sign,
        // often doesn't write the rest of it, so this asks for the token before it writes the bracket.
        // If the token that ended the property name already has more than the bracket, like `":["`,
        // that sample shows the choice. One with the bracket alone, like `":[`, leaves open whether the array is empty,
        // because few vocabularies have a token for `":[]`.
        // In the first row of an array of arrays, small models would copy the sign of a number before the array,
        // or leave the row empty.
        // At the start of a response, the question didn't give more right answers about the sign alone.
        let hasBracket = sampledStructure.hasPrefix("[")
        let asksForSign =
            !emittedText.isEmpty && !hasBracket && !tokens.signedBrackets.isEmpty && canStart(node.items, with: "-")
        let asksForEnd = canBeEmptyToken(node) && (!hasBracket || sampledStructure == "[")
        if !emittedText.hasSuffix("["), asksForSign || asksForEnd {
            let token = try await backend.sample(from: tokens.starting(with: "["))
            sampledStructure = tokens.signedBrackets.contains(token) ? "[-" : structure(of: token)
        }
        var output = try await emit("[")
        var count = 0

        while true {
            if let maxItems, count >= maxItems {
                break
            }

            let canClose = count >= minItems
            // Another item is offered when a typical one fits with its comma and the closing bracket.
            if canClose, optionalTokens < itemTokens + extraItemTokens[extra].tokens + (count > 0 ? 1 : 0) {
                break
            }

            if count > 0 {
                if canClose {
                    // Model chooses continue vs close.
                    if try await sampleWhetherToClose(with: "]", orContinueWith: ",").closes {
                        output += try await emit("]")
                        return output
                    }
                    output += try await emit(",")
                } else {
                    // Still below minItems — must emit another element.
                    output += try await emit(",")
                }
            } else if canClose {
                // Empty array is legal (`minItems == 0`). Probe whether the model wants
                // `]` or a first element. Sampling is non-committing for non-`]` tokens
                // (see ``sampleWhetherToCloseEmptyArray``); the element is then generated
                // from the same decode state.
                if try await sampleWhetherToCloseEmptyArray(items: node.items) {
                    output += try await emit("]")
                    return output
                }
            }

            count += 1
            // The product can't overflow after the clamp, and no token limit is as large.
            let tokensAfterItem = 1 + min(max(0, minItems - count), 1 << 20) * itemTokens
            let extraTokensBefore = extraNumberTokens
            surroundings.append(
                Surrounding(end: "]", canEnd: count >= minItems, canContinue: maxItems.map { count < $0 } ?? true)
            )
            // Strings in the item leave room for long numbers after them.
            output += try await generateNode(node.items, leaving: tokensAfterItem + extraItemTokens[extra].tokens)
            surroundings.removeLast()
            extraItemTokens[extra].tokens = max(
                extraItemTokens[extra].tokens,
                extraNumberTokens - extraTokensBefore - numberMargin
            )
            // An array around this one doesn't need room for the items that this one can leave out.
            if count > minItems { extraNumberTokens = extraTokensBefore }
        }

        output += try await emit("]")
        return output
    }

    /// Lets the model choose whether an array or an object ends, without decoding the sample.
    ///
    /// A token that ended the value before, like `",` or `"]`, can already show the choice.
    /// Otherwise this samples among all tokens that start with `end` or `next`,
    /// because vocabularies join them to the structure around them.
    ///
    /// - Returns: Whether the array or object ends, and the token that this sampled, if any.
    private mutating func sampleWhetherToClose(
        with end: Character,
        orContinueWith next: Character
    ) async throws -> (closes: Bool, sample: Int?) {
        if sampledStructure.hasPrefix(String(next)) { return (false, nil) }
        if sampledStructure.hasPrefix(String(end)) { return (true, nil) }
        let closeTokens = tokens.starting(with: end)
        let token = try await backend.sample(from: closeTokens.union(tokens.starting(with: next)))
        if backend.endTokens.contains(token) {
            throw ConstrainedGenerationError.earlyTermination(emittedText)
        }
        // A token like `}]` also shows whether the array around the object ends,
        // and one like `,-` shows the sign of the next number.
        sampledStructure = structure(of: token)
        return closeTokens.contains(token) ? (true, token) : (false, token)
    }

    /// Lets the model show whether the array or object around an object continues,
    /// before the brace that ends the object, and without decoding the sample.
    ///
    /// Vocabularies join the brace to the structure after it, as in `},`.
    /// After the brace alone, a model that wants another item can't choose its usual token,
    /// so it would end too many arrays.
    private mutating func sampleEndOfObject() async throws {
        // The token that ended the last value, like `"},`, can already have the brace.
        // Where only one thing can follow, up to the end of the response, there is no choice to show.
        guard !sampledStructure.hasPrefix("}"), let surrounding = surroundings.last,
            surroundings.reversed().prefix(while: \.canEnd).contains(where: \.canContinue)
        else { return }
        let brace = tokens.objectEnds[nil] ?? []
        // When small models want to end everything, they often forget the bracket of an array, as in `}}`.
        // Without that token, they would continue the array instead, so it shows the end here too.
        var allowed = ["]", "}"].reduce(into: brace) { $0.formUnion(tokens.objectEnds[$1] ?? []) }
        if surrounding.canContinue { allowed.formUnion(tokens.objectEnds[","] ?? []) }
        guard allowed.count > brace.count else { return }
        let token = try await backend.sample(from: allowed)
        if backend.endTokens.contains(token) {
            throw ConstrainedGenerationError.earlyTermination(emittedText)
        }
        sampledStructure = structure(of: token)
        if let next = sampledStructure.dropFirst().first, next != ",", next != surrounding.end {
            sampledStructure = "}\(surrounding.end)"
        }
    }

    /// The text of `token` without whitespace, which isn't part of the structure.
    private func structure(of token: Int) -> String {
        backend.tokenText(token)?.filter { !$0.isWhitespace } ?? ""
    }

    /// Whether a value of `node` can start with `character`, through references and unions.
    ///
    /// A reference without a definition can't.
    /// It isn't an error here, because the model can leave its value out.
    private func canStart(_ node: GenerationSchema.Node, with character: Character) -> Bool {
        guard let variants = try? flattenedVariants([node]) else { return false }
        return variants.contains { variant in
            switch variant {
            case .string: character == "\""
            case .object: character == "{"
            case .array: character == "["
            case .number(let number): StructuredGenerationNumber(node: number).canStart(with: String(character))
            case .boolean: character == "t" || character == "f"
            case .null: character == "n"
            case .ref, .anyOf: false
            }
        }
    }

    /// Whether each value of `node` is an array or null, through references and unions.
    private func isArrayOrNull(_ node: GenerationSchema.Node) throws -> Bool {
        try flattenedVariants([node]).allSatisfy { variant in
            if case .array = variant { return true }
            return variant == .null
        }
    }

    /// Whether the model can write `array` as one token, like `[]`.
    private func canBeEmptyToken(_ array: GenerationSchema.ArrayNode) -> Bool {
        !tokens.emptyBrackets.isEmpty && (array.minItems ?? 0) <= 0 && array.maxItems != 0
    }

    /// Whether the token that ends a property name can show something about its value, `node`:
    /// the sign of a number, or whether an array is empty.
    ///
    /// Many vocabularies have a token for `":["` but none for `":[]`.
    /// After the name alone, a model that wants an item can't choose its usual token,
    /// so it would leave too many arrays empty.
    private func canJoinName(_ node: GenerationSchema.Node) -> Bool {
        let variants = (try? flattenedVariants([node])) ?? []
        let values = variants.filter { $0 != .null }
        if values.count == 1, case .array(let array) = values[0] {
            return canBeEmptyToken(array) || (variants.count == 1 && canStart(array.items, with: "-"))
        }
        return canStart(node, with: "-")
    }

    /// Probe after `[` when `minItems == 0`: model may close immediately or start an item.
    ///
    /// Samples once among closing tokens and tokens that can start the item type. Choosing
    /// a close means close; any other sample is discarded without decoding so
    /// ``generateNode`` can emit the first element from the same backend state.
    ///
    /// Byte-pair vocabularies put most item-start probability on merged tokens (a quote
    /// fused with the first word, or a leading space), so the probe admits every token
    /// whose first non-whitespace character starts the item type, not just the bare
    /// single-character token.
    ///
    /// A token that the model sampled before, like `[]` or `["`, can already show the choice.
    private mutating func sampleWhetherToCloseEmptyArray(
        items: GenerationSchema.Node
    ) async throws -> Bool {
        if let first = sampledStructure.first {
            if first == "]" { return true }
            if canStart(items, with: first) { return false }
        }
        let closeTokens = tokens.starting(with: "]")
        var allowed = try itemStartTokens(for: items)
        allowed.formUnion(closeTokens)
        guard !allowed.isEmpty, !closeTokens.isEmpty else {
            return false
        }
        let token = try await backend.sample(from: allowed)
        return closeTokens.contains(token)
    }

    /// Tokens that can begin a JSON value for `node` (empty-array probe).
    private func itemStartTokens(for node: GenerationSchema.Node) throws -> Set<Int> {
        switch node {
        case .string:
            return tokens.starting(with: "\"")
        case .object:
            return tokens.starting(with: "{")
        case .array:
            return tokens.starting(with: "[")
        case .boolean:
            return tokens.booleanStarts
        case .null:
            return tokens.nullStarts
        case .number(let numberNode):
            let starts = numberNode.isInteger ? tokens.integerContent : tokens.decimalStarts
            let canBeNegative = StructuredGenerationNumber(node: numberNode).canStart(with: "-")
            return canBeNegative ? starts.union(tokens.spacedSigns) : starts
        case .ref, .anyOf:
            // A definition can lead back to itself, so this doesn't follow the references one by one.
            return try flattenedVariants([node]).reduce(into: []) { $0.formUnion(try itemStartTokens(for: $1)) }
        }
    }

    private mutating func generateString(_ node: GenerationSchema.StringNode) async throws -> String {
        var output = try await emit("\"")
        let regex = try node.pattern.map { try compilePattern($0) }

        if var choices = node.enumChoices, !choices.isEmpty {
            if let pattern = node.pattern, let regex {
                choices = choices.filter { matchesPattern($0, regex: regex) }
                guard !choices.isEmpty else {
                    throw ConstrainedGenerationError.patternMismatch("No enum choices match pattern '\(pattern)'")
                }
            }
            output += try await generateStringChoice(choices).json
        } else {
            let content = try await generateFreeString(maxTokens: maxFreeStringTokens())
            if let pattern = node.pattern, let regex {
                // The pattern describes the value, not its JSON text.
                let value = try JSONDecoder().decode(String.self, from: Data("\"\(content)\"".utf8))
                guard matchesPattern(value, regex: regex) else {
                    throw ConstrainedGenerationError.patternMismatch(
                        "Value '\(value)' does not match pattern '\(pattern)'"
                    )
                }
            }
            output += content
        }

        output += try await emit("\"")
        return output
    }

    private func compilePattern(_ pattern: String) throws -> NSRegularExpression {
        do {
            return try NSRegularExpression(pattern: pattern)
        } catch {
            throw ConstrainedGenerationError.patternMismatch("Invalid pattern '\(pattern)'")
        }
    }

    private func matchesPattern(_ value: String, regex: NSRegularExpression) -> Bool {
        let range = NSRange(value.startIndex..., in: value)
        return regex.firstMatch(in: value, range: range) != nil
    }
}

extension GenerationSchema {
    /// Every number in the schema and its definitions.
    fileprivate var numbers: [NumberNode] {
        func numbers(in node: Node) -> [NumberNode] {
            switch node {
            case .object(let object): object.properties.values.flatMap(numbers)
            case .array(let array): numbers(in: array.items)
            case .number(let number): [number]
            case .anyOf(let variants): variants.flatMap(numbers)
            case .string, .boolean, .null, .ref: []
            }
        }
        return ([root] + defs.values).flatMap(numbers)
    }

    /// Returns `text` as a JSON string, with its quotation marks.
    static func jsonString(_ text: String) throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = .withoutEscapingSlashes
        return String(decoding: try encoder.encode(text), as: UTF8.self)
    }

    /// Returns `text` as it appears between the quotation marks of a JSON string.
    static func escapedForJSON(_ text: String) throws -> String {
        String(try jsonString(text).dropFirst().dropLast())
    }
}

// MARK: - Errors

/// An error that can occur during constrained JSON generation.
enum ConstrainedGenerationError: LocalizedError {
    /// A required value failed to tokenize.
    case tokenizationFailed

    /// The generation exceeded the available token budget.
    case tokenBudgetExceeded

    /// The tokenizer does not support a required single-token encoding.
    ///
    /// The associated value contains a user-facing description.
    case unsupportedTokenizer(String)

    /// The generated value does not match the required pattern.
    ///
    /// The associated value contains a user-facing description.
    case patternMismatch(String)

    /// The generated number violates numeric bounds or is invalid.
    ///
    /// The associated value contains a user-facing description.
    case numberOutOfRange(String)

    /// The backend emitted an end token before completion.
    ///
    /// The associated value contains the partial output.
    case earlyTermination(String)

    /// The array bounds are invalid.
    ///
    /// The associated value contains a user-facing description.
    case invalidArrayBounds(String)

    /// A referenced schema definition is missing.
    case missingReference(String)

    /// An any-of schema has no choices.
    case emptyAnyOf

    /// Each value of a type needs another value of the same type.
    ///
    /// The associated value is the name of the type's definition.
    case endlessValue(String)

    var errorDescription: String? {
        switch self {
        case .tokenizationFailed:
            return "Failed to tokenize a required value"
        case .tokenBudgetExceeded:
            return "Generation ran out of tokens before the response was complete. "
                + "Raise 'maximumResponseTokens' in the generation options."
        case .unsupportedTokenizer(let details):
            return details
        case .patternMismatch(let details):
            return details
        case .numberOutOfRange(let details):
            return details
        case .earlyTermination:
            return "End token was generated before completion"
        case .invalidArrayBounds(let details):
            return details
        case .missingReference(let name):
            return "Missing referenced schema definition '\(name)'"
        case .emptyAnyOf:
            return "Any-of schema has no choices"
        case .endlessValue(let name):
            return "Each value of '\(name)' needs another value of '\(name)', so no value can be complete. "
                + "Make the property that leads back to the type optional, or an array that can be empty."
        }
    }
}
