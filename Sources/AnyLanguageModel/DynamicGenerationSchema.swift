import struct Foundation.Decimal

/// The dynamic counterpart to the generation schema type that you use to construct schemas at runtime.
///
/// An individual schema may reference other schemas by
/// name, and references are resolved when converting a set of
/// dynamic schemas into a ``GenerationSchema``.
public struct DynamicGenerationSchema: Sendable {

    internal indirect enum Body: Sendable {
        case object(name: String?, description: String?, properties: [Property])
        case anyOf(name: String?, description: String?, choices: [DynamicGenerationSchema])
        case stringEnum(name: String?, description: String?, choices: [String])
        case array(item: DynamicGenerationSchema, min: Int?, max: Int?)
        /// A generable type, whose schema `makeSchema` returns.
        ///
        /// Another schema with the type's name, such as a dependency, replaces the type's own.
        /// Booleans, strings, and numbers have no name.
        case type(name: String?, makeSchema: TypeSchema)
        case null
        case reference(String)
    }

    /// A function that returns the node of a type with a description, and the definitions it refers to.
    internal typealias TypeSchema =
        @Sendable (_ description: String?) -> (GenerationSchema.Node, [String: GenerationSchema.Node])

    internal let body: Body
    internal private(set) var representsNilExplicitly = false
    internal var name: String? {
        switch body {
        case .object(let name, _, _), .anyOf(let name, _, _), .stringEnum(let name, _, _):
            return name
        case .array, .type, .null, .reference:
            return nil
        }
    }

    /// The names that this schema and the schemas in it define.
    internal var definedNames: Set<String> {
        let schemas: [DynamicGenerationSchema]
        switch body {
        case .object(_, _, let properties):
            schemas = properties.map(\.schema)
        case .anyOf(_, _, let choices):
            schemas = choices
        case .array(let item, _, _):
            schemas = [item]
        case .stringEnum, .type, .null, .reference:
            schemas = []
        }
        return schemas.reduce(into: Set([name].compactMap { $0 })) { $0.formUnion($1.definedNames) }
    }

    /// Creates an object schema.
    ///
    /// - Parameters:
    ///   - name: A name this dynamic schema can be referenced by.
    ///   - description: A natural language description of this schema.
    ///   - properties: The properties to associated with this schema.
    public init(
        name: String,
        description: String? = nil,
        properties: [DynamicGenerationSchema.Property]
    ) {
        self.body = .object(name: name, description: description, properties: properties)
    }

    /// Creates an object schema.
    ///
    /// - Parameters:
    ///   - name: A name this dynamic schema can be referenced by.
    ///   - description: A natural language description of this schema.
    ///   - explicitNil: Whether generated content has a `null` value
    ///     for each optional property that it would otherwise leave out.
    ///     Like Foundation Models,
    ///     the encoded form of a schema built from this one doesn't include this setting.
    ///   - properties: The properties associated with this schema.
    public init(
        name: String,
        description: String? = nil,
        representNilExplicitlyInGeneratedContent explicitNil: Bool,
        properties: [DynamicGenerationSchema.Property]
    ) {
        self.body = .object(name: name, description: description, properties: properties)
        self.representsNilExplicitly = explicitNil
    }

    /// Creates an any-of schema.
    ///
    /// - Parameters:
    ///   - name: A name this schema can be referenecd by.
    ///   - description: A natural language description of this ``DynamicGenerationSchema``.
    ///   - choices: An array of schemas this one will be a union of.
    public init(
        name: String,
        description: String? = nil,
        anyOf choices: [DynamicGenerationSchema]
    ) {
        self.body = .anyOf(name: name, description: description, choices: choices)
    }

    /// Creates an enum schema.
    ///
    /// - Parameters:
    ///   - name: A name this schema can be referenced by.
    ///   - description: A natural language description of this ``DynamicGenerationSchema``.
    ///   - choices: An array of schemas this one will be a union of.
    public init(
        name: String,
        description: String? = nil,
        anyOf choices: [String]
    ) {
        self.body = .stringEnum(name: name, description: description, choices: choices)
    }

    /// Creates an array schema.
    ///
    /// - Parameters:
    ///   - arrayOf: A schema to use as the elements of the array.
    public init(
        arrayOf itemSchema: DynamicGenerationSchema,
        minimumElements: Int? = nil,
        maximumElements: Int? = nil
    ) {
        self.body = .array(item: itemSchema, min: minimumElements, max: maximumElements)
    }

    /// Creates a schema from a generable type and guides.
    ///
    /// The schema includes the types that `type` refers to,
    /// so you don't need to pass them as dependencies.
    /// If another schema in the same ``GenerationSchema`` has the full name of `type`,
    /// such as `MyApp.Pet`, that schema takes the place of the type's own.
    /// This doesn't apply to an enumeration without associated values in an array type, such as `[Kind]`,
    /// because the schema of the array contains the choices themselves.
    ///
    /// - Parameters:
    ///   - type: A `Generable` type
    ///   - guides: Generation guides to apply to this `DynamicGenerationSchema`.
    ///     They have the same effect as in a ``Guide(description:_:)`` attribute:
    ///     when several guides set the same bound, the last one applies.
    ///     A `pattern` guide has no effect.
    public init<Value>(
        type: Value.Type,
        guides: [GenerationGuide<Value>] = []
    ) where Value: Generable {
        let isScalar =
            type == Bool.self || type == String.self || type == Int.self
            || type == Float.self || type == Double.self || type == Decimal.self
        self.body = .type(name: isScalar ? nil : String(reflecting: type)) { description in
            GenerationSchema.Property.buildNode(for: type, description: description, guides: guides)
        }
    }

    /// A schema that represents a null value.
    ///
    /// Use a null schema to express a value that can't be absent but can be empty.
    /// For example, combine it with another schema in an any-of schema:
    ///
    /// ```swift
    /// let person = DynamicGenerationSchema(
    ///     name: "Person",
    ///     properties: [
    ///         DynamicGenerationSchema.Property(
    ///             name: "fullName",
    ///             schema: DynamicGenerationSchema(type: String.self)
    ///         )
    ///     ]
    /// )
    /// let nullablePerson = DynamicGenerationSchema(
    ///     name: "NullablePerson",
    ///     anyOf: [person, .null]
    /// )
    /// let schema = try GenerationSchema(root: nullablePerson, dependencies: [])
    /// ```
    public static var null: DynamicGenerationSchema {
        DynamicGenerationSchema(body: .null)
    }

    private init(body: Body) {
        self.body = body
    }

    /// Creates an refrence schema.
    ///
    /// - Parameters:
    ///   - name: The name of the ``DynamicGenerationSchema`` this is a reference to.
    public init(referenceTo name: String) {
        self.body = .reference(name)
    }
}

// MARK: - DynamicGenerationSchema.Property

extension DynamicGenerationSchema {
    /// A property that belongs to a dynamic generation schema.
    ///
    /// Fields are named members of object types. Fields are strongly
    /// typed and have optional descriptions.
    public struct Property: Sendable {
        internal let name: String
        internal let description: String?
        internal let schema: DynamicGenerationSchema
        internal let isOptional: Bool

        /// Creates a property referencing a dynamic schema.
        ///
        /// - Parameters:
        ///   - name: A name for this property.
        ///   - description: An optional natural language description of this
        ///     property's contents.
        ///   - schema: A schema representing the type this property contains.
        ///   - isOptional: Determines if this property is required or not.
        public init(
            name: String,
            description: String? = nil,
            schema: DynamicGenerationSchema,
            isOptional: Bool = false
        ) {
            self.name = name
            self.description = description
            self.schema = schema
            self.isOptional = isOptional
        }
    }
}
