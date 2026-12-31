import Foundation
import JSONSchema

extension GenerationSchema {
    /// Converts the schema to a `JSONSchema` with every `$ref` inlined.
    ///
    /// `JSONSchema` has no `$defs` table,
    /// so decoding a schema with nested `@Generable` types
    /// would leave their `$ref`s dangling.
    /// Providers that send the schema over the wire use this instead.
    ///
    /// - Parameters:
    ///   - omitAdditionalProperties: Overrides the encoder's
    ///     `additionalProperties` handling when set.
    ///   - constantsAsEnums: Whether to encode a constant string as a one-choice `enum`,
    ///     for providers whose schemas don't support `const`.
    /// - Throws: An error if a reference is missing or recursive,
    ///   or if inlining exceeds the depth or node limit.
    func inlinedJSONSchema(omitAdditionalProperties: Bool? = nil, constantsAsEnums: Bool = false) throws -> JSONSchema {
        let encoder = JSONEncoder()
        if let omitAdditionalProperties {
            encoder.userInfo[GenerationSchema.omitAdditionalPropertiesKey] = omitAdditionalProperties
        }
        encoder.userInfo[GenerationSchema.constantsAsEnumsKey] = constantsAsEnums
        return try JSONDecoder().decode(JSONSchema.self, from: encoder.encode(inliningReferences()))
    }

    /// Encodes the schema as a JSON value with every `$ref` inlined.
    ///
    /// Unlike a `JSONSchema`, the value keeps an object's `properties` and `required` when they're empty.
    ///
    /// - Parameter constantsAsEnums: Whether to encode a constant string as a one-choice `enum`,
    ///   for providers whose schemas don't support `const`.
    /// - Throws: An error if a reference is missing or recursive,
    ///   or if inlining exceeds the depth or node limit.
    func inlinedJSONValue(constantsAsEnums: Bool) throws -> JSONValue {
        try inliningReferences().jsonValue(constantsAsEnums: constantsAsEnums)
    }

    private func inliningReferences() throws -> GenerationSchema {
        var remainingNodes = maxInlinedSchemaNodes
        return GenerationSchema(root: try inlineReferences(in: root, remainingNodes: &remainingNodes), defs: [:])
    }

    /// Encodes the schema, with its `$defs`, as a JSON value.
    ///
    /// - Parameter constantsAsEnums: Whether to encode a constant string as a one-choice `enum`,
    ///   for providers whose schemas don't support `const`.
    func jsonValue(constantsAsEnums: Bool) throws -> JSONValue {
        let encoder = JSONEncoder()
        encoder.userInfo[GenerationSchema.constantsAsEnumsKey] = constantsAsEnums
        return try JSONDecoder().decode(JSONValue.self, from: encoder.encode(self))
    }

    enum InliningError: Error, Equatable, LocalizedError {
        case undefinedReference(String)
        case recursiveReference(String)
        case depthLimitExceeded
        case nodeLimitExceeded

        var errorDescription: String? {
            switch self {
            case .undefinedReference(let name):
                return "The schema references an undefined type '\(name)'."
            case .recursiveReference(let name):
                return "The schema contains a recursive reference to '\(name)'. "
                    + "This model gets a schema without references, which can't describe a type that contains itself."
            case .depthLimitExceeded:
                return "Schema inlining exceeds the depth limit of \(maxInlinedSchemaDepth)."
            case .nodeLimitExceeded:
                return "Schema inlining exceeds the node limit of \(maxInlinedSchemaNodes)."
            }
        }
    }

    private func inlineReferences(
        in node: Node,
        activeReferences: Set<String> = [],
        depth: Int = 0,
        remainingNodes: inout Int
    ) throws -> Node {
        guard depth < maxInlinedSchemaDepth else { throw InliningError.depthLimitExceeded }
        guard remainingNodes > 0 else { throw InliningError.nodeLimitExceeded }
        remainingNodes -= 1

        switch node {
        case .ref(let name):
            guard let definition = defs[name] else { throw InliningError.undefinedReference(name) }
            guard !activeReferences.contains(name) else { throw InliningError.recursiveReference(name) }
            return try inlineReferences(
                in: definition,
                activeReferences: activeReferences.union([name]),
                depth: depth + 1,
                remainingNodes: &remainingNodes
            )
        case .object(var object):
            // In a fixed order, so that a schema gives the same error each time.
            for (key, property) in object.properties.sorted(by: { $0.key < $1.key }) {
                object.properties[key] = try inlineReferences(
                    in: property,
                    activeReferences: activeReferences,
                    depth: depth + 1,
                    remainingNodes: &remainingNodes
                )
            }
            return .object(object)
        case .array(var array):
            array.items = try inlineReferences(
                in: array.items,
                activeReferences: activeReferences,
                depth: depth + 1,
                remainingNodes: &remainingNodes
            )
            return .array(array)
        case .anyOf(let choices):
            return .anyOf(
                try choices.map {
                    try inlineReferences(
                        in: $0,
                        activeReferences: activeReferences,
                        depth: depth + 1,
                        remainingNodes: &remainingNodes
                    )
                }
            )
        case .string, .number, .boolean, .null:
            return node
        }
    }
}

// Bound recursion and repeated expansion of shared definitions.
// The node budget includes references and containers,
// with room for a response containing 5,000 scalar properties.
private let maxInlinedSchemaDepth = 64
private let maxInlinedSchemaNodes = 10_000
