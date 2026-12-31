import protocol Foundation.LocalizedError
import class Foundation.JSONEncoder
import class Foundation.JSONDecoder
import struct Foundation.Decimal

/// A type that describes the properties of an object and any guides
/// on their values.
///
/// Generation schemas guide the output of a ``SystemLanguageModel`` to deterministically
/// ensure the output is in the desired format.
public struct GenerationSchema: Equatable, Codable, CustomDebugStringConvertible, Sendable {
    indirect enum Node: Equatable, Codable, Sendable {
        case object(ObjectNode)
        case array(ArrayNode)
        case string(StringNode)
        case number(NumberNode)
        case boolean
        case null
        case anyOf([Node])
        case ref(String)

        // MARK: - Equatable

        static func == (lhs: GenerationSchema.Node, rhs: GenerationSchema.Node) -> Bool {
            switch (lhs, rhs) {
            case (.boolean, .boolean), (.null, .null):
                return true
            case (.ref(let lhsName), .ref(let rhsName)):
                return lhsName == rhsName
            case (.string(let lhsString), .string(let rhsString)):
                return lhsString.description == rhsString.description
                    && lhsString.pattern == rhsString.pattern
                    && lhsString.enumChoices == rhsString.enumChoices
                    && lhsString.isConstant == rhsString.isConstant
            case (.number(let lhsNumber), .number(let rhsNumber)):
                return lhsNumber == rhsNumber
            case (.array(let lhsArray), .array(let rhsArray)):
                return lhsArray.description == rhsArray.description
                    && lhsArray.minItems == rhsArray.minItems
                    && lhsArray.maxItems == rhsArray.maxItems
                    && lhsArray.items == rhsArray.items
            case (.object(let lhsObject), .object(let rhsObject)):
                return lhsObject.description == rhsObject.description
                    && lhsObject.required == rhsObject.required
                    && lhsObject.representsNilExplicitly == rhsObject.representsNilExplicitly
                    && (!lhsObject.representsNilExplicitly || lhsObject.propertyOrder == rhsObject.propertyOrder)
                    && lhsObject.properties.keys == rhsObject.properties.keys
                    && lhsObject.properties.allSatisfy { key, lhsNode in
                        guard let rhsNode = rhsObject.properties[key] else { return false }
                        return lhsNode == rhsNode
                    }
            case (.anyOf(let lhsNodes), .anyOf(let rhsNodes)):
                return lhsNodes.count == rhsNodes.count && zip(lhsNodes, rhsNodes).allSatisfy(==)
            default:
                return false
            }
        }

        // MARK: - Codable

        private enum CodingKeys: String, CodingKey {
            case type, properties, required, additionalProperties
            case items, minItems, maxItems
            case pattern, `enum`, const, anyOf, oneOf
            case ref = "$ref"
            case description
            case minimum, maximum
        }

        func encode(to encoder: Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)

            switch self {
            case .object(let obj):
                try container.encode("object", forKey: .type)
                if let desc = obj.description {
                    try container.encode(desc, forKey: .description)
                }
                var propsContainer = container.nestedContainer(
                    keyedBy: GenerationSchema.DynamicCodingKey.self,
                    forKey: .properties
                )
                for name in obj.properties.keys.sorted() {
                    guard let node = obj.properties[name] else { continue }
                    try propsContainer.encode(node, forKey: GenerationSchema.DynamicCodingKey(stringValue: name)!)
                }
                try container.encode(obj.required.sorted(), forKey: .required)

                // Check userInfo to see if additionalProperties should be omitted
                let shouldOmit = encoder.userInfo[GenerationSchema.omitAdditionalPropertiesKey] as? Bool ?? false
                if !shouldOmit {
                    try container.encode(false, forKey: .additionalProperties)
                }

            case .array(let arr):
                try container.encode("array", forKey: .type)
                if let desc = arr.description {
                    try container.encode(desc, forKey: .description)
                }
                try container.encode(arr.items, forKey: .items)
                if let min = arr.minItems {
                    try container.encode(min, forKey: .minItems)
                }
                if let max = arr.maxItems {
                    try container.encode(max, forKey: .maxItems)
                }

            case .string(let str):
                try container.encode("string", forKey: .type)
                if let desc = str.description {
                    try container.encode(desc, forKey: .description)
                }
                if let pattern = str.pattern {
                    try container.encode(pattern, forKey: .pattern)
                }
                if str.isConstant, let choices = str.enumChoices, choices.count == 1,
                    encoder.userInfo[GenerationSchema.constantsAsEnumsKey] as? Bool != true
                {
                    try container.encode(choices[0], forKey: .const)
                } else if let choices = str.enumChoices {
                    try container.encode(choices, forKey: .enum)
                }

            case .number(let num):
                try container.encode(num.isInteger ? "integer" : "number", forKey: .type)
                if let desc = num.description {
                    try container.encode(desc, forKey: .description)
                }
                switch num {
                case .integer(_, let bounds):
                    try container.encodeIfPresent(bounds.minimum, forKey: .minimum)
                    try container.encodeIfPresent(bounds.maximum, forKey: .maximum)
                case .floatingPoint(_, let bounds):
                    try container.encodeIfPresent(bounds.minimum, forKey: .minimum)
                    try container.encodeIfPresent(bounds.maximum, forKey: .maximum)
                }

            case .boolean:
                try container.encode("boolean", forKey: .type)

            case .null:
                try container.encode("null", forKey: .type)

            case .anyOf(let nodes):
                try container.encode(nodes, forKey: .anyOf)

            case .ref(let name):
                try container.encode("#/$defs/\(name)", forKey: .ref)
            }
        }

        init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)

            if container.contains(.ref) {
                let refString = try container.decode(String.self, forKey: .ref)
                let name = refString.replacingOccurrences(of: "#/$defs/", with: "")
                self = .ref(name)
                return
            }

            if container.contains(.anyOf) {
                let nodes = try container.decode([GenerationSchema.Node].self, forKey: .anyOf)
                self = .anyOf(nodes)
                return
            }

            // `oneOf` asks for exactly one choice, which generating one value always gives: it
            // reads as `anyOf`. Values described one by one are listed this way, as constants.
            if container.contains(.oneOf) {
                let nodes = try container.decode([GenerationSchema.Node].self, forKey: .oneOf)
                self = .anyOf(nodes)
                return
            }

            // Foundation Models encodes a constant string as `const` alone, without a `type`.
            if !container.contains(.type), let constant = try? container.decode(String.self, forKey: .const) {
                self = .string(
                    GenerationSchema.StringNode(
                        description: try container.decodeIfPresent(String.self, forKey: .description),
                        pattern: try container.decodeIfPresent(String.self, forKey: .pattern),
                        enumChoices: [constant],
                        isConstant: true
                    )
                )
                return
            }

            let type = try container.decode(String.self, forKey: .type)
            let description = try container.decodeIfPresent(String.self, forKey: .description)

            switch type {
            case "object":
                let propsContainer = try container.nestedContainer(
                    keyedBy: GenerationSchema.DynamicCodingKey.self,
                    forKey: .properties
                )
                var properties: [String: GenerationSchema.Node] = [:]
                for key in propsContainer.allKeys {
                    properties[key.stringValue] = try propsContainer.decode(GenerationSchema.Node.self, forKey: key)
                }
                let requiredArray = try container.decodeIfPresent([String].self, forKey: .required) ?? []
                let required = Set(requiredArray)
                self = .object(
                    GenerationSchema.ObjectNode(description: description, properties: properties, required: required)
                )

            case "array":
                let items = try container.decode(GenerationSchema.Node.self, forKey: .items)
                let minItems = try container.decodeIfPresent(Int.self, forKey: .minItems)
                let maxItems = try container.decodeIfPresent(Int.self, forKey: .maxItems)
                self = .array(
                    GenerationSchema.ArrayNode(
                        description: description,
                        items: items,
                        minItems: minItems,
                        maxItems: maxItems
                    )
                )

            case "string":
                let pattern = try container.decodeIfPresent(String.self, forKey: .pattern)
                if let constant = try container.decodeIfPresent(String.self, forKey: .const) {
                    self = .string(
                        GenerationSchema.StringNode(
                            description: description,
                            pattern: pattern,
                            enumChoices: [constant],
                            isConstant: true
                        )
                    )
                    return
                }
                let enumChoices = try container.decodeIfPresent([String].self, forKey: .enum)
                self = .string(
                    GenerationSchema.StringNode(description: description, pattern: pattern, enumChoices: enumChoices)
                )

            case "number", "integer":
                let minimum = try container.decodeIfPresent(Double.self, forKey: .minimum)
                let maximum = try container.decodeIfPresent(Double.self, forKey: .maximum)
                func impossible(_ reason: String) -> DecodingError {
                    .dataCorruptedError(forKey: .minimum, in: container, debugDescription: reason)
                }
                // Bounds out of order contradict each other, whatever kind of number they bound:
                // checked as given, before an integer's are rounded or dropped.
                if let minimum, let maximum, minimum > maximum {
                    throw impossible("The minimum \(minimum) is above the maximum \(maximum).")
                }
                if type == "integer" {
                    // An integer at least 1.5 is at least 2: its bounds are the whole numbers within them.
                    // A whole-number bound is decoded as an `Int`, which a `Double` may not hold exactly.
                    // A bound no `Int` can hold, such as one of a `UInt64` range, is dropped.
                    let wholeMinimum =
                        (try? container.decodeIfPresent(Int.self, forKey: .minimum))
                        ?? minimum.flatMap { Int(exactly: $0.rounded(.up)) }
                    let wholeMaximum =
                        (try? container.decodeIfPresent(Int.self, forKey: .maximum))
                        ?? maximum.flatMap { Int(exactly: $0.rounded(.down)) }
                    guard let bounds = Bounds(minimum: wholeMinimum, maximum: wholeMaximum) else {
                        throw impossible(
                            "No whole number is within minimum \(minimum as Any) and maximum \(maximum as Any)."
                        )
                    }
                    self = .number(.integer(description: description, bounds: bounds))
                } else {
                    guard let bounds = Bounds(minimum: minimum, maximum: maximum) else {
                        throw impossible("The minimum \(minimum as Any) is above the maximum \(maximum as Any).")
                    }
                    self = .number(.floatingPoint(description: description, bounds: bounds))
                }

            case "boolean":
                self = .boolean

            case "null":
                self = .null

            default:
                throw DecodingError.dataCorruptedError(
                    forKey: .type,
                    in: container,
                    debugDescription: "Unknown type: \(type)"
                )
            }
        }
    }

    struct ObjectNode: Sendable, Codable {
        var description: String?
        var properties: [String: Node]
        var required: Set<String>
        /// Whether generated content has a `null` value for each optional property
        /// that it would otherwise leave out.
        var representsNilExplicitly = false
        /// The property names in declaration order, when known.
        var propertyOrder: [String] = []

        private enum CodingKeys: String, CodingKey {
            case description, properties, required
        }
    }

    struct ArrayNode: Sendable, Codable {
        var description: String?
        var items: Node
        var minItems: Int?
        var maxItems: Int?
    }

    struct StringNode: Sendable, Codable {
        var description: String?
        var pattern: String?
        var enumChoices: [String]?
        /// Whether the string must be exactly its one choice,
        /// which encodes as `const` rather than a one-choice `enum`.
        var isConstant = false
    }

    /// A number: an integer, whose bounds are integers, or a floating-point number.
    enum NumberNode: Sendable, Equatable {
        case integer(description: String?, bounds: Bounds<Int>)
        case floatingPoint(description: String?, bounds: Bounds<Double>)

        var description: String? {
            get {
                switch self {
                case .integer(let description, _), .floatingPoint(let description, _): description
                }
            }
            set {
                switch self {
                case .integer(_, let bounds): self = .integer(description: newValue, bounds: bounds)
                case .floatingPoint(_, let bounds): self = .floatingPoint(description: newValue, bounds: bounds)
                }
            }
        }

        var isInteger: Bool {
            if case .integer = self { true } else { false }
        }
    }

    /// The root, and the definitions that it refers to.
    var root: Node { completed.storedRoot }
    var defs: [String: Node] { completed.storedDefs }

    var storedRoot: Node
    var storedDefs: [String: Node]
    /// The types that contain this schema and whose own schemas weren't ready, by the names that stand for them.
    ///
    /// Only the schema of a type that contains itself has them, while it's being made inside another schema.
    var openReferences: [String: any Generable.Type] = [:]
    /// The names, without a suffix, of the cases that have a temporary name, by the enumeration's name.
    var unnamedCases: [String: [String]] = [:]
    /// The names of the types in this schema that contain themselves, whose schemas this package made finite.
    ///
    /// They stay with the schema when a type keeps it, so that the schema means the same wherever it's used.
    /// A schema that is decoded has none.
    var cyclicNames: Set<String> = []
    /// The name that decoding gave to the root, if the JSON referred to it as `#`.
    var decodedRootName: String?

    private var completed: GenerationSchema {
        guard !openReferences.isEmpty else { return self }
        var schema = self
        schema.replaceOpenReferences()
        return schema
    }

    public static func == (lhs: GenerationSchema, rhs: GenerationSchema) -> Bool {
        let (lhs, rhs) = (lhs.completed, rhs.completed)
        return lhs.storedRoot == rhs.storedRoot && lhs.storedDefs == rhs.storedDefs
    }

    /// A string representation of the debug description.
    ///
    /// This string is not localized and is not appropriate for display to end users.
    public var debugDescription: String {
        var parts: [String] = []
        parts.append("GenerationSchema:")
        parts.append("  root: \(debugString(for: root, indent: 2))")
        if !defs.isEmpty {
            parts.append("  $defs:")
            for (name, node) in defs.sorted(by: { $0.key < $1.key }) {
                parts.append("    \(name): \(debugString(for: node, indent: 4))")
            }
        }
        return parts.joined(separator: "\n")
    }

    private func debugString(for node: Node, indent: Int) -> String {
        switch node {
        case .object(let obj):
            return "object(\(obj.properties.count) properties)"
        case .array(let arr):
            return "array(items: \(debugString(for: arr.items, indent: 0)))"
        case .string(let str):
            if str.isConstant, let constant = str.enumChoices?.first {
                return "string(const: \(constant))"
            } else if let choices = str.enumChoices {
                return "string(enum: \(choices))"
            } else if str.pattern != nil {
                return "string(pattern)"
            }
            return "string"
        case .number(let num):
            return num.isInteger ? "integer" : "number"
        case .boolean:
            return "boolean"
        case .null:
            return "null"
        case .anyOf(let nodes):
            return "anyOf(\(nodes.count) choices)"
        case .ref(let name):
            return "$ref(\(name))"
        }
    }

    /// Creates a schema by providing an array of properties.
    ///
    /// - Parameters:
    ///   - type: The type this schema represents.
    ///   - description: A natural language description of this schema.
    ///   - properties: An array of properties.
    public init(
        type: any Generable.Type,
        description: String? = nil,
        properties: [GenerationSchema.Property]
    ) {
        self.init(type: type, description: description, explicitNil: false, properties: properties)
    }

    /// Creates a schema by providing an array of properties.
    ///
    /// - Parameters:
    ///   - type: The type this schema represents.
    ///   - description: A natural language description of this schema.
    ///   - explicitNil: Whether generated content has a `null` value
    ///     for each optional property that it would otherwise leave out.
    ///     Like Foundation Models,
    ///     the schema's encoded form doesn't include this setting.
    ///   - properties: An array of properties.
    public init(
        type: any Generable.Type,
        description: String? = nil,
        representNilExplicitlyInGeneratedContent explicitNil: Bool,
        properties: [GenerationSchema.Property]
    ) {
        self.init(type: type, description: description, explicitNil: explicitNil, properties: properties)
    }

    private init(
        type: any Generable.Type,
        description: String?,
        explicitNil: Bool,
        properties: [GenerationSchema.Property]
    ) {
        let typeName = String(reflecting: type)
        var props: [String: Node] = [:]
        var required: Set<String> = []
        self.init(root: .ref(typeName), defs: [:])

        for property in properties {
            props[property.name] = property.node
            if !property.isOptional {
                required.insert(property.name)
            }
            include(property.schema)
        }

        let objectNode = ObjectNode(
            description: description,
            properties: props,
            required: required,
            representsNilExplicitly: explicitNil,
            propertyOrder: properties.map(\.name)
        )
        storedDefs[typeName] = .object(objectNode)
    }

    /// Creates a schema for a string enumeration.
    ///
    /// - Parameters:
    ///   - type: The type this schema represents.
    ///   - description: A natural language description of this schema.
    ///   - anyOf: The allowed choices.
    public init(
        type: any Generable.Type,
        description: String? = nil,
        anyOf choices: [String]
    ) {
        guard !choices.isEmpty else {
            fatalError("Empty choices for enum schema")
        }
        let node = StringNode(description: description, pattern: nil, enumChoices: choices)
        self.init(root: .string(node), defs: [:])
    }

    /// The property that names the case in the object of an enumeration case,
    /// as in Foundation Models.
    static let caseTypeProperty = "type"

    /// Creates a schema for an enumeration whose cases carry values, the way Foundation Models
    /// describes one: one object for each case, with a `type` property that names the case and a
    /// property for each of its values.
    ///
    /// - Parameters:
    ///   - type: The type this schema represents.
    ///   - description: A natural language description of this schema, given to each case.
    ///   - cases: Each case's name, with a property for each of its values.
    public init(
        type: any Generable.Type,
        description: String? = nil,
        cases: [(name: String, properties: [GenerationSchema.Property])]
    ) {
        let typeName = String(reflecting: type)
        self.init(root: .ref(typeName), defs: [:])

        // Collect the values' types first,
        // so that no case's definition takes the name of one of them.
        for property in cases.flatMap(\.properties) {
            include(property.schema)
        }

        // Name each case as Foundation Models does, after the enumeration.
        let baseNames = cases.map { "\(typeName).Discriminated\($0.name.prefix(1).uppercased() + $0.name.dropFirst())" }
        let caseNames: [String]
        if let names = Self.caseNames(baseNames, in: storedDefs[typeName]) {
            // A value contains the enumeration, so its cases already have names.
            caseNames = names
        } else if !openReferences.isEmpty {
            // Not all of the names to avoid are known yet.
            caseNames = baseNames.indices.map { Self.temporaryCaseName(baseNames[$0], at: $0) }
            unnamedCases[typeName] = baseNames
        } else {
            caseNames = Self.caseNames(baseNames, in: typeName, avoiding: Set(storedDefs.keys))
        }

        for ((name, properties), caseName) in zip(cases, caseNames) {
            // Like Foundation Models, `type` is a constant.
            // Providers whose schemas don't support `const` get a one-choice `enum`.
            let typeProperty = Self.caseTypeProperty
            var props: [String: Node] = [typeProperty: .string(StringNode(enumChoices: [name], isConstant: true))]
            var required: Set<String> = [typeProperty]
            for property in properties {
                props[property.name] = property.node
                if !property.isOptional {
                    required.insert(property.name)
                }
            }
            storedDefs[caseName] = .object(
                ObjectNode(
                    description: description,
                    properties: props,
                    required: required,
                    propertyOrder: [typeProperty] + properties.map(\.name)
                )
            )
        }
        storedDefs[typeName] = .anyOf(caseNames.map(Node.ref))
    }

    /// Creates a schema as the union of several other types.
    ///
    /// - Parameters:
    ///   - type: The type this schema represents.
    ///   - description: A natural language description of this schema.
    ///   - anyOf: The types this schema should be a union of.
    public init(
        type: any Generable.Type,
        description: String? = nil,
        anyOf types: [any Generable.Type]
    ) {
        guard !types.isEmpty else {
            fatalError("Empty types for anyOf schema")
        }

        self.init(root: .null, defs: [:])
        storedRoot = .anyOf(
            types.map { type in
                let choice = Self.schema(of: type)
                include(choice)
                // The definition can have another name than the type, as in a property.
                if case .ref = choice.storedRoot { return choice.storedRoot }
                let name = String(reflecting: type)
                storedDefs[name] = choice.storedRoot
                return .ref(name)
            }
        )
    }

    /// Creates a schema by providing an array of dynamic schemas.
    ///
    /// - Parameters:
    ///   - root: The root schema.
    ///   - dependencies: An array of dynamic schemas.
    /// - Throws: Throws there are schemas with naming conflicts or
    ///   references to undefined types.
    public init(root: DynamicGenerationSchema, dependencies: [DynamicGenerationSchema]) throws {
        var names: Set<String> = []
        var allDefs: [String: Node] = [:]

        for dep in dependencies {
            if let name = dep.name {
                if !names.insert(name).inserted {
                    throw SchemaError.duplicateType(
                        schema: nil,
                        type: name,
                        context: SchemaError.Context(debugDescription: "Duplicate dependency name")
                    )
                }
            }
        }

        if let rootName = root.name, names.contains(rootName) {
            throw SchemaError.duplicateType(
                schema: nil,
                type: rootName,
                context: SchemaError.Context(debugDescription: "Root name conflicts with dependency")
            )
        }

        let definedNames = dependencies.reduce(into: root.definedNames) { $0.formUnion($1.definedNames) }
        var types = GenerationSchema(root: .null, defs: [:])

        // Convert root
        let rootNode = try Self.convertDynamic(root, definedNames: definedNames, defs: &allDefs, types: &types)

        // Convert all dependencies
        for dep in dependencies {
            _ = try Self.convertDynamic(dep, definedNames: definedNames, defs: &allDefs, types: &types)
        }
        self.init(root: rootNode, defs: allDefs)
        try include(types, where: { _ in true })

        // Validate all references
        var undefinedRefs: [String] = []
        try Self.validateRefs(rootNode, defs: storedDefs, undefinedRefs: &undefinedRefs)
        for (_, defNode) in storedDefs {
            try Self.validateRefs(defNode, defs: storedDefs, undefinedRefs: &undefinedRefs)
        }
        undefinedRefs.removeAll { openReferences[$0] != nil }

        if !undefinedRefs.isEmpty {
            throw SchemaError.undefinedReferences(
                schema: root.name,
                references: Array(Set(undefinedRefs)),
                context: SchemaError.Context(debugDescription: "Undefined references")
            )
        }
    }

    init(root: Node, defs: [String: Node]) {
        self.storedRoot = root
        self.storedDefs = defs
    }

    static func primitive<T: Generable>(_: T.Type, node: Node) -> GenerationSchema {
        GenerationSchema(root: node, defs: [:])
    }

    func withResolvedRoot() -> GenerationSchema? {
        if case .ref(let refName) = root,
            let defNode = defs[refName]
        {
            return GenerationSchema(root: defNode, defs: defs)
        }
        return nil
    }

    /// Returns the node of a dynamic schema.
    ///
    /// The schemas that the app defines go to `defs`,
    /// and those that generable types bring go to `types`.
    private static func convertDynamic(
        _ dynamic: DynamicGenerationSchema,
        definedNames: Set<String>,
        defs: inout [String: Node],
        types: inout GenerationSchema,
        dynamicProp: DynamicGenerationSchema.Property? = nil
    ) throws -> Node {
        switch dynamic.body {
        case .object(let name, let desc, let properties):
            var props: [String: Node] = [:]
            var required: Set<String> = []
            for prop in properties {
                props[prop.name] = try convertDynamic(
                    prop.schema,
                    definedNames: definedNames,
                    defs: &defs,
                    types: &types,
                    dynamicProp: prop
                )
                if !prop.isOptional {
                    required.insert(prop.name)
                }
            }
            let node = Node.object(
                ObjectNode(
                    description: desc,
                    properties: props,
                    required: required,
                    representsNilExplicitly: dynamic.representsNilExplicitly,
                    propertyOrder: properties.map(\.name)
                )
            )
            if let name = name {
                defs[name] = node
                return .ref(name)
            }
            return node

        case .anyOf(let name, _, let choices):
            let nodes = try choices.map {
                try convertDynamic($0, definedNames: definedNames, defs: &defs, types: &types)
            }
            let node = Node.anyOf(nodes)
            if let name = name {
                defs[name] = node
                return .ref(name)
            }
            return node

        case .stringEnum(let name, let desc, let choices):
            guard !choices.isEmpty else {
                throw SchemaError.emptyTypeChoices(
                    schema: name ?? "",
                    context: SchemaError.Context(debugDescription: "Empty enum choices")
                )
            }
            let node = Node.string(StringNode(description: desc, pattern: nil, enumChoices: choices))
            if let name = name {
                defs[name] = node
                return .ref(name)
            }
            return node

        case .array(let item, let min, let max):
            let itemNode = try convertDynamic(item, definedNames: definedNames, defs: &defs, types: &types)
            return .array(
                ArrayNode(description: dynamicProp?.description, items: itemNode, minItems: min, maxItems: max)
            )

        case .type(let name, let makeSchema):
            if let name, definedNames.contains(name) { return .ref(name) }
            let schema = makeSchema(dynamicProp?.description)
            // The full name of a type has the name of its module and a dot.
            // A name without one is not a type's, so a schema with that name doesn't replace it.
            try types.include(schema, where: { !(definedNames.contains($0) && $0.contains(".")) })
            return schema.storedRoot

        case .null:
            return .null

        case .reference(let name):
            return .ref(name)
        }
    }

    private static func validateRefs(_ node: Node, defs: [String: Node], undefinedRefs: inout [String]) throws {
        switch node {
        case .ref(let name):
            if defs[name] == nil {
                undefinedRefs.append(name)
            }
        case .object(let obj):
            for (_, propNode) in obj.properties {
                try validateRefs(propNode, defs: defs, undefinedRefs: &undefinedRefs)
            }
        case .array(let arr):
            try validateRefs(arr.items, defs: defs, undefinedRefs: &undefinedRefs)
        case .anyOf(let nodes):
            for n in nodes {
                try validateRefs(n, defs: defs, undefinedRefs: &undefinedRefs)
            }
        default:
            break
        }
    }

    // MARK: - Codable

    private enum CodingKeys: String, CodingKey {
        case defs = "$defs"
        case ref = "$ref"
        case title
    }

    private struct DynamicCodingKey: CodingKey {
        var stringValue: String
        var intValue: Int?

        init?(stringValue: String) {
            self.stringValue = stringValue
            self.intValue = nil
        }

        init?(intValue: Int) {
            self.stringValue = String(intValue)
            self.intValue = intValue
        }
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)

        if container.contains(.defs) {
            let defsContainer = try container.nestedContainer(keyedBy: DynamicCodingKey.self, forKey: .defs)
            var defs: [String: Node] = [:]
            for key in defsContainer.allKeys {
                defs[key.stringValue] = try defsContainer.decode(Node.self, forKey: key)
            }
            self.storedDefs = defs
        } else {
            self.storedDefs = [:]
        }

        // Decode the root - could be inline or a ref
        if container.contains(.ref) {
            let refString = try container.decode(String.self, forKey: .ref)
            let name = refString.replacingOccurrences(of: "#/$defs/", with: "")
            self.storedRoot = .ref(name)
        } else {
            // Inline root - decode as a node
            self.storedRoot = try Node(from: decoder)
        }
        nameReferencesToRoot(title: try? container.decode(String.self, forKey: .title))
    }

    public func encode(to encoder: any Encoder) throws {
        guard completed.openReferences.isEmpty else {
            throw EncodingError.invalidValue(
                self,
                EncodingError.Context(
                    codingPath: encoder.codingPath,
                    debugDescription: "The schema refers to a type whose own schema isn't ready. "
                        + "Encode it after the type's `generationSchema` returns."
                )
            )
        }
        var container = encoder.container(keyedBy: CodingKeys.self)

        if !defs.isEmpty {
            var defsContainer = container.nestedContainer(keyedBy: DynamicCodingKey.self, forKey: .defs)
            for (name, node) in defs.sorted(by: { $0.key < $1.key }) {
                try defsContainer.encode(node, forKey: DynamicCodingKey(stringValue: name)!)
            }
        }

        // Encode root
        if case .ref(_) = root {
            try root.encode(to: encoder)
        } else {
            try root.encode(to: encoder)
        }
    }
}

// MARK: - GenerationSchema.Property

extension GenerationSchema {
    /// A property that belongs to a generation schema.
    ///
    /// Fields are named members of object types. Fields are strongly
    /// typed and have optional descriptions and guides.
    public struct Property: Sendable {
        let name: String
        let isOptional: Bool
        /// The property's node as the root, and the definitions that it refers to.
        let schema: GenerationSchema
        var node: Node { schema.storedRoot }

        /// Create a property that contains a generable type.
        ///
        /// - Parameters:
        ///   - name: The property's name.
        ///   - description: A natural language description of what content
        ///     should be generated for this property.
        ///   - type: The type this property represents.
        ///   - guides: A list of guides to apply to this property.
        public init<Value>(
            name: String,
            description: String? = nil,
            type: Value.Type,
            guides: [GenerationGuide<Value>] = []
        ) where Value: Generable {
            self.name = name
            self.isOptional = false
            self.schema = Self.schema(for: Value.self, description: description, guides: guides)
        }

        /// Create an optional property that contains a generable type.
        ///
        /// - Parameters:
        ///   - name: The property's name.
        ///   - description: A natural language description of what content
        ///     should be generated for this property.
        ///   - type: The type this property represents.
        ///   - guides: A list of guides to apply to this property.
        public init<Value>(
            name: String,
            description: String? = nil,
            type: Value?.Type,
            guides: [GenerationGuide<Value>] = []
        ) where Value: Generable {
            self.name = name
            self.isOptional = true
            self.schema = Self.schema(for: Value.self, description: description, guides: guides)
        }

        /// Create a property that contains a string type.
        ///
        /// - Parameters:
        ///   - name: The property's name.
        ///   - description: A natural language description of what content
        ///     should be generated for this property.
        ///   - type: The type this property represents.
        ///   - guides: An array of regexes to be applied to this string. If there're multiple regexes in the array, only the last one will be applied.
        public init<RegexOutput>(
            name: String,
            description: String? = nil,
            type: String.Type,
            guides: [Regex<RegexOutput>] = []
        ) {
            self.name = name
            self.isOptional = false
            self.schema = GenerationSchema(root: .string(StringNode(description: description)), defs: [:])
        }

        /// Create an optional property that contains a generable type.
        ///
        /// - Parameters:
        ///   - name: The property's name.
        ///   - description: A natural language description of what content
        ///     should be generated for this property.
        ///   - type: The type this property represents.
        ///   - guides: An array of regexes to be applied to this string. If there're multiple regexes in the array, only the last one will be applied.
        public init<RegexOutput>(
            name: String,
            description: String? = nil,
            type: String?.Type,
            guides: [Regex<RegexOutput>] = []
        ) {
            self.name = name
            self.isOptional = true
            self.schema = GenerationSchema(root: .string(StringNode(description: description)), defs: [:])
        }

        static func schema<Value: Generable>(
            for type: Value.Type,
            description: String?,
            guides: [GenerationGuide<Value>]
        ) -> GenerationSchema {
            func constrained(_ node: Node) -> Node { guides.reduce(node) { $1.constraining($0) } }

            // Check if it's a primitive type
            if type == Bool.self {
                return GenerationSchema(root: .boolean, defs: [:])
            } else if type == String.self {
                return GenerationSchema(root: constrained(.string(StringNode(description: description))), defs: [:])
            } else if type == Int.self {
                let node = Node.number(.integer(description: description, bounds: .unbounded))
                return GenerationSchema(root: constrained(node), defs: [:])
            } else if type == Float.self || type == Double.self || type == Decimal.self {
                let node = Node.number(.floatingPoint(description: description, bounds: .unbounded))
                return GenerationSchema(root: constrained(node), defs: [:])
            }

            // Complex type - use its schema
            var schema = GenerationSchema.schema(of: type)

            // Arrays should be inlined, not referenced
            if case .array(var arrayNode) = schema.storedRoot {
                arrayNode.description = description
                schema.storedRoot = constrained(.array(arrayNode))
            } else {
                schema.nameRoot(String(reflecting: type))
            }
            return schema
        }
    }
}

// MARK: - GenerationSchema.SchemaError

extension GenerationSchema {
    /// A error that occurs when there is a problem creating a generation schema.
    ///
    /// Add `@unknown default` to a `switch` over this type.
    /// AnyLanguageModel 2.0 requires it, as Foundation Models does.
    @nonexhaustive(warn)
    public enum SchemaError: Error, LocalizedError {

        /// The context in which the error occurred.
        public struct Context: Sendable {

            /// A string representation of the debug description.
            ///
            /// This string is not localized and is not appropriate for display to end users.
            public let debugDescription: String

            public init(debugDescription: String) {
                self.debugDescription = debugDescription
            }
        }

        /// An error that represents an attempt to construct a schema from dynamic schemas,
        /// and two or more of the subschemas have the same type name.
        case duplicateType(schema: String?, type: String, context: Context)

        /// An error that represents an attempt to construct a dynamic schema
        /// with properties that have conflicting names.
        case duplicateProperty(schema: String, property: String, context: Context)

        /// An error that represents an attempt to construct an anyOf schema with an
        /// empty array of type choices.
        case emptyTypeChoices(schema: String, context: Context)

        /// An error that represents an attempt to construct a schema from dynamic schemas,
        /// and one of those schemas references an undefined schema.
        case undefinedReferences(schema: String?, references: [String], context: Context)

        /// A string representation of the error description.
        public var errorDescription: String? {
            switch self {
            case .duplicateType(let schema, let type, _):
                return "Duplicate type '\(type)' in schema '\(schema ?? "root")'"
            case .duplicateProperty(let schema, let property, _):
                return "Duplicate property '\(property)' in schema '\(schema)'"
            case .emptyTypeChoices(let schema, _):
                return "Empty type choices in schema '\(schema)'"
            case .undefinedReferences(let schema, let references, _):
                return "Undefined references \(references) in schema '\(schema ?? "root")'"
            }
        }

        /// A suggestion that indicates how to handle the error.
        public var recoverySuggestion: String? {
            switch self {
            case .duplicateType:
                return "Ensure all types have unique names"
            case .duplicateProperty:
                return "Ensure all properties have unique names"
            case .emptyTypeChoices:
                return "Provide at least one type choice"
            case .undefinedReferences:
                return "Ensure all referenced schemas are defined"
            }
        }
    }
}

// MARK: - CodingUserInfoKey

extension GenerationSchema {
    /// A key used in the encoder's `userInfo` dictionary to control whether
    /// the `additionalProperties` field should be omitted from the encoded output.
    ///
    /// Set this to `true` to omit `additionalProperties` from object schemas.
    /// Defaults to `false` (includes `additionalProperties`) if not specified.
    ///
    /// Example:
    /// ```swift
    /// let encoder = JSONEncoder()
    /// encoder.userInfo[GenerationSchema.omitAdditionalPropertiesKey] = true
    /// let data = try encoder.encode(schema)
    /// ```
    static let omitAdditionalPropertiesKey = CodingUserInfoKey(rawValue: "GenerationSchema.omitAdditionalProperties")!

    /// A key for the encoder's `userInfo` dictionary that indicates whether
    /// a constant string should be encoded as a one-choice `enum` instead of `const`.
    ///
    /// Set this to `true` for providers whose schemas don't support `const`.
    /// Defaults to `false` (encodes `const`, as Foundation Models does) if not specified.
    static let constantsAsEnumsKey = CodingUserInfoKey(rawValue: "GenerationSchema.constantsAsEnums")!

}

// MARK: - Explicit nil

extension GenerationSchema {
    /// Returns generated content with a `null` value for each optional property
    /// that the content leaves out,
    /// in objects whose schema represents `nil` explicitly.
    ///
    /// Content for a schema without such objects is returned unchanged.
    func representingNilExplicitly(in content: GeneratedContent) -> GeneratedContent {
        let representsNilExplicitly = ([root] + Array(defs.values)).contains { node in
            if case .object(let object) = node { return object.representsNilExplicitly }
            return false
        }
        guard representsNilExplicitly else { return content }
        return representingNilExplicitly(in: content, node: root)
    }

    private func representingNilExplicitly(in content: GeneratedContent, node: Node) -> GeneratedContent {
        var visitedNames: Set<String> = []
        switch (container(for: content, in: node, isChoice: false, visitedNames: &visitedNames), content.kind) {
        case (.object(let object)?, .structure(var properties, var orderedKeys)):
            for (key, value) in properties {
                if let child = object.properties[key] {
                    properties[key] = representingNilExplicitly(in: value, node: child)
                }
            }
            if object.representsNilExplicitly {
                let declaredKeys = object.propertyOrder.isEmpty ? object.properties.keys.sorted() : object.propertyOrder
                for key in declaredKeys
                where properties[key] == nil && !object.required.contains(key) {
                    properties[key] = GeneratedContent(kind: .null)
                    orderedKeys.append(key)
                }
                // Put declared properties in declaration order, followed by any others.
                if !object.propertyOrder.isEmpty {
                    let declared = Set(object.propertyOrder)
                    orderedKeys =
                        object.propertyOrder.filter { properties[$0] != nil }
                        + orderedKeys.filter { !declared.contains($0) }
                }
            }
            return GeneratedContent(kind: .structure(properties: properties, orderedKeys: orderedKeys), id: content.id)
        case (.array(let array)?, .array(let elements)):
            let items = elements.map { representingNilExplicitly(in: $0, node: array.items) }
            return GeneratedContent(kind: .array(items), id: content.id)
        default:
            return content
        }
    }

    /// Returns the object or the array that describes the content,
    /// following references and the choices of unions.
    ///
    /// The first choice whose shape matches the content describes it:
    /// an object that declares every property in a structure,
    /// whose required properties the structure has, and whose constants, such as the name of a case, it has too,
    /// or an array for an array.
    ///
    /// - Parameter visitedNames: The definitions that this content was already compared with.
    ///   Definitions can lead back to themselves, and comparing again gives the same result.
    private func container(
        for content: GeneratedContent,
        in node: Node,
        isChoice: Bool,
        visitedNames: inout Set<String>
    ) -> Node? {
        switch (node, content.kind) {
        case (.ref(let name), _):
            guard let definition = defs[name], visitedNames.insert(name).inserted else { return nil }
            return container(for: content, in: definition, isChoice: isChoice, visitedNames: &visitedNames)
        case (.anyOf(let choices), _):
            for choice in choices {
                if let node = container(for: content, in: choice, isChoice: true, visitedNames: &visitedNames) {
                    return node
                }
            }
            return nil
        case (.object(let object), .structure(let properties, _)):
            guard isChoice else { return node }
            let matches =
                properties.allSatisfy { key, value in
                    guard let property = object.properties[key] else { return false }
                    guard case .string(let string) = property, string.isConstant else { return true }
                    return value.kind == string.enumChoices?.first.map(GeneratedContent.Kind.string)
                } && object.required.allSatisfy { properties[$0] != nil }
            return matches ? node : nil
        case (.array, .array):
            return node
        default:
            return nil
        }
    }

    /// Returns the node that a reference refers to, following any chain of references.
    func resolving(_ node: Node, depth: Int = 0) -> Node? {
        guard depth < 64 else { return nil }
        guard case .ref(let name) = node else { return node }
        return defs[name].flatMap { resolving($0, depth: depth + 1) }
    }
}
