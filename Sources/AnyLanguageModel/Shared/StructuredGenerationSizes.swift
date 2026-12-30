/// The tokens that the values of a schema typically take.
///
/// A free string counts for ``stringTokens`` and a number for ``numberTokens``,
/// whatever the token limit is. An object counts its required properties, an array its minimum of items,
/// and a union its smallest variant.
struct StructuredGenerationSizes {
    /// The tokens that the content of a free string typically takes, about 30 characters of English.
    static let stringTokens = 8
    /// The tokens that a number typically takes, up to four digits when each one takes a token.
    static let numberTokens = 4
    /// The size of a value that never ends. It also keeps the sums from overflowing.
    private static let largest = 1 << 20

    private let tokenCount: (String) throws -> Int
    /// The size of each definition that has a finite value.
    private var definitions: [String: Int] = [:]

    /// Measures the definitions of `schema`.
    ///
    /// - Parameter tokenCount: Returns the number of tokens that encode a text.
    init(schema: GenerationSchema, tokenCount: @escaping (String) throws -> Int) throws {
        self.tokenCount = tokenCount
        // Definitions can refer to each other, so each round measures them with the sizes that are known.
        // A size only gets smaller when another one does, and the smallest value of a definition
        // never contains the definition, so this ends after a round for each definition at most.
        var isChanged = true
        while isChanged {
            isChanged = false
            for (name, node) in schema.defs {
                let size = try knownSize(of: node)
                if size != definitions[name] {
                    definitions[name] = size
                    isChanged = true
                }
            }
        }
    }

    /// The tokens that `node` typically takes.
    func size(of node: GenerationSchema.Node) throws -> Int {
        try knownSize(of: node) ?? Self.largest
    }

    /// The tokens that the property `key` typically takes, with the comma before it.
    func size(ofKey key: String, _ node: GenerationSchema.Node) throws -> Int {
        try tokenCount(",\(GenerationSchema.jsonString(key)):") + size(of: node)
    }

    /// Returns the name of a definition that each value of `node` contains again and again,
    /// or `nil` when some value of `node` ends.
    ///
    /// It's also `nil` when there's no value for another reason, such as a reference without a definition.
    func endlessDefinition(
        in node: GenerationSchema.Node,
        defs: [String: GenerationSchema.Node]
    ) throws -> String? {
        var node = node
        var visitedNames: Set<String> = []
        // Follow what has no known size until a definition comes again.
        while try knownSize(of: node) == nil {
            let next: GenerationSchema.Node?
            switch node {
            case .ref(let name):
                guard visitedNames.insert(name).inserted else { return name }
                next = defs[name]
            case .object(let object):
                next = try object.required.sorted().lazy.compactMap { object.properties[$0] }
                    .first { try knownSize(of: $0) == nil }
            case .array(let array):
                next = array.items
            case .anyOf(let variants):
                next = variants.first
            case .string, .number, .boolean, .null:
                next = nil
            }
            guard let next else { return nil }
            node = next
        }
        return nil
    }

    /// The size of `node`, or `nil` when no finite value of it is known.
    private func knownSize(of node: GenerationSchema.Node) throws -> Int? {
        switch node {
        case .object(let object):
            var size = 2
            for key in object.required {
                guard let property = object.properties[key] else { continue }
                guard let propertySize = try knownSize(of: property) else { return nil }
                size += try tokenCount(",\(GenerationSchema.jsonString(key)):") + propertySize
            }
            return min(size, Self.largest)
        case .array(let array):
            let minItems = min(max(0, array.minItems ?? 0), Self.largest)
            guard minItems > 0 else { return 2 }
            return try knownSize(of: array.items).map { min(2 + minItems * (1 + $0), Self.largest) }
        case .string(let string):
            // A choice can't be cut, so the longest one counts.
            let choices = try string.enumChoices?.map { try tokenCount(GenerationSchema.escapedForJSON($0)) }
            return 2 + (choices?.max() ?? Self.stringTokens)
        case .number:
            return Self.numberTokens
        case .boolean:
            return try max(tokenCount("true"), tokenCount("false"))
        case .null:
            return try tokenCount("null")
        case .ref(let name):
            return definitions[name]
        case .anyOf(let variants):
            return try variants.compactMap { try knownSize(of: $0) }.min()
        }
    }
}
