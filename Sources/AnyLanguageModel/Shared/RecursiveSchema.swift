import Foundation

/// The generable types whose schemas are being made.
///
/// A type that contains itself asks for its own schema while that schema is being made.
/// It then gets an open reference, a reference with a temporary name,
/// and the call that makes the type's schema replaces that name when the schema is ready.
/// Only that call knows the name of the definition,
/// which is another one when a type returns the schema of another type or a dynamic one.
private struct SchemaScope: Sendable {
    @TaskLocal private static var inherited: SchemaScope?

    /// The scope of the getter that calls this.
    ///
    /// A task that a getter starts inherits the scope and can go on after the getter returns.
    /// It isn't a part of the getter, so it has no scope and makes complete schemas.
    ///
    /// A block that isn't in a task, and that runs on the same thread while the getter turns the run loop,
    /// counts as a part of the getter. It can't encode a schema that contains a type whose schema is being made.
    static var current: SchemaScope? {
        guard let scope = inherited, scope.task == currentTask, scope.isActive else { return nil }
        return scope
    }

    /// Identifies the task that calls this, or is `nil` outside of a task.
    ///
    /// Another task can have the same value after this one ends, but the scope isn't active then.
    private static var currentTask: Int? { withUnsafeCurrentTask { $0?.hashValue } }

    private let task = SchemaScope.currentTask
    private(set) var types: Set<ObjectIdentifier> = []
    /// The schemas of types that contain themselves, or `nil` after the outermost getter returned.
    ///
    /// Without them, types that all contain each other would be visited along every path between them.
    private let schemas = Locked<[ObjectIdentifier: GenerationSchema]?>([:])

    private var isActive: Bool { schemas.withLock { $0 != nil } }

    func contains(_ type: any Generable.Type) -> Bool { types.contains(ObjectIdentifier(type)) }

    func schema(of type: any Generable.Type) -> GenerationSchema? {
        schemas.withLock { $0?[ObjectIdentifier(type)] }
    }

    /// Calls `body`, which makes the schema of `type`.
    func entering<Result>(_ type: any Generable.Type, _ body: () -> Result) -> Result {
        var scope = self
        scope.types.insert(ObjectIdentifier(type))
        return Self.$inherited.withValue(scope, operation: body)
    }

    /// Keeps the schema of `type`, and completes those that have an open reference to it.
    func leave(_ type: any Generable.Type, with schema: GenerationSchema) {
        schemas.withLock { schemas in
            schemas = schemas?.mapValues { other in
                var other = other
                other.replaceOpenReference(to: type, with: schema)
                return other
            }
            schemas?[ObjectIdentifier(type)] = schema
        }
    }

    /// Ends the scope, when its outermost getter has returned.
    func end() { schemas.withLock { $0 = nil } }
}

/// A type whose schema is always written in place, so its items are what can contain it.
protocol InlineArraySchema {}

extension Array: InlineArraySchema where Element: Generable {}

// MARK: - Schemas of types

extension GenerationSchema {
    /// Returns the schema of a type that another schema contains.
    ///
    /// Use this and not `type.generationSchema` where the schema of one type asks for the schema of another one.
    /// When types contain each other, such calls of `generationSchema` would go on without an end.
    static func schema(of type: any Generable.Type) -> GenerationSchema {
        if type is any InlineArraySchema.Type { return type.generationSchema }

        let outerScope = SchemaScope.current
        let scope = outerScope ?? SchemaScope()
        defer { if outerScope == nil { scope.end() } }
        if scope.contains(type) {
            let name = openName(of: type)
            var schema = GenerationSchema(root: .ref(name), defs: [:])
            schema.openReferences[name] = type
            return schema
        }
        if let schema = scope.schema(of: type) { return schema }

        var schema = scope.entering(type) {
            var schema = type.generationSchema
            schema.nameDecodedRoot(String(reflecting: type))
            schema.replaceOpenReferences()
            return schema
        }
        let containsItself = !schema.openReferences.isEmpty
        schema.close(type)
        // The schema of any other type is made for each use,
        // because a getter can depend on where it's called.
        if containsItself { scope.leave(type, with: schema) }
        return schema
    }

    /// Marks a temporary name, which no type has.
    private static let temporaryMark: Character = "\0"

    fileprivate static func openName(of type: any Generable.Type) -> String {
        "\(String(reflecting: type))\(temporaryMark)"
    }

    /// The temporary name of an enumeration's case.
    static func temporaryCaseName(_ baseName: String, at index: Int) -> String {
        "\(baseName)\(temporaryMark)\(index)"
    }

    /// Whether `node` has a reference with a temporary name.
    private static func isUnfinished(_ node: Node) -> Bool {
        node.references.contains { $0.contains(temporaryMark) }
    }

    /// Replaces the open references to `type`, whose schema this is.
    ///
    /// A schema with any open reference belongs to a type that contains itself,
    /// because the types that such references name contain this one.
    /// Its root becomes a reference, also when it's an array or a choice that is otherwise written in place.
    /// So the schema of a type is the same, whichever of the types that contain each other comes first.
    private mutating func close(_ type: any Generable.Type) {
        let typeName = String(reflecting: type)
        guard !openReferences.isEmpty else {
            // A schema that a type keeps can already have the definitions of all types that contain each other,
            // and this type's definition is one of them.
            if cyclicNames.contains(typeName), storedDefs[typeName] == storedRoot { storedRoot = .ref(typeName) }
            return
        }
        let openName = Self.openName(of: type)
        if storedRoot == .ref(openName) {
            // The type is nothing but itself.
            storedDefs[typeName] = storedRoot
            storedRoot = .ref(typeName)
        }
        let name = nameRoot(typeName)
        cyclicNames.insert(typeName)
        openReferences[openName] = nil
        rename([openName: name])
        nameCases()
    }

    /// Replaces the open references to types whose schemas aren't being made now.
    ///
    /// They're in a schema that a type made inside the schema of another type and stored,
    /// for example in a `static let`.
    mutating func replaceOpenReferences() {
        while let type = openReferences.values.first(where: { SchemaScope.current?.contains($0) != true }) {
            replaceOpenReference(to: type, with: Self.schema(of: type))
        }
    }

    fileprivate mutating func replaceOpenReference(to type: any Generable.Type, with schema: GenerationSchema) {
        let openName = Self.openName(of: type)
        guard openReferences.removeValue(forKey: openName) != nil else { return }
        var schema = schema
        rename([openName: schema.nameRoot(String(reflecting: type))])
        include(schema)
        nameCases()
    }

    /// Makes the root a reference to a definition, if it isn't one, and returns the name of the definition.
    @discardableResult
    mutating func nameRoot(_ typeName: String) -> String {
        // The definition can have another name than the type,
        // when the type's schema is the schema of another type or a dynamic one.
        if case .ref(let name) = storedRoot { return name }
        storedDefs[typeName] = storedRoot
        storedRoot = .ref(typeName)
        return typeName
    }

    /// Makes the root a definition, if there are references to `#`, the root itself.
    ///
    /// Foundation Models encodes a type that contains itself with such references.
    /// When there's a definition with the name `#`, they refer to that one.
    ///
    /// - Parameter title: The title of the root, which becomes the name.
    ///   A reader of the reference could take some characters for something else,
    ///   such as `/` for another level, so only letters, digits, `_`, `-`, and `.` stay.
    mutating func nameReferencesToRoot(title: String?) {
        let rootName = "#"
        guard storedDefs[rootName] == nil,
            ([storedRoot] + storedDefs.values).contains(where: { $0.references.contains(rootName) })
        else { return }
        let plainTitle = String(
            (title ?? "").map { $0.isLetter || ("0" ... "9").contains($0) || "_-.".contains($0) ? $0 : "_" }
        )
        let baseName = plainTitle.isEmpty ? "Root" : plainTitle
        let name = sequence(first: baseName) { "\($0)_" }.first { storedDefs[$0] == nil }!
        storedDefs[name] = storedRoot
        storedRoot = .ref(name)
        rename([rootName: name])
        decodedRootName = name
    }

    /// Names a root that JSON referred to as `#` after the type that has this schema.
    ///
    /// Other types can have schemas with the same title, or without one.
    private mutating func nameDecodedRoot(_ typeName: String) {
        guard let name = decodedRootName, storedRoot == .ref(name), storedDefs[typeName] == nil else { return }
        rename([name: typeName])
        decodedRootName = typeName
    }

    // MARK: Definitions

    /// Adds the definitions of `schema`, which this schema refers to.
    mutating func include(_ schema: GenerationSchema) {
        do {
            try include(schema, where: { _ in true })
        } catch SchemaError.duplicateType(_, let name, _) {
            fatalError("Duplicate type '\(name)' with different structure")
        } catch {
            fatalError(error.localizedDescription)
        }
    }

    /// Adds the definitions of `schema` whose names satisfy `isIncluded`.
    ///
    /// Keeps an equal definition that is there, with its order of properties.
    ///
    /// - Throws: `SchemaError.duplicateType` when there are different definitions with one name.
    mutating func include(_ schema: GenerationSchema, where isIncluded: (String) -> Bool) throws {
        for (name, node) in schema.storedDefs where isIncluded(name) {
            guard let existing = storedDefs[name] else {
                storedDefs[name] = node
                continue
            }
            if existing == node { continue }
            // Definitions of one type differ while one of them has temporary names. Keep the other one.
            if Self.isUnfinished(existing) {
                storedDefs[name] = node
            } else if !Self.isUnfinished(node) {
                throw SchemaError.duplicateType(
                    schema: nil,
                    type: name,
                    context: SchemaError.Context(debugDescription: "Different definitions with one name")
                )
            }
        }
        cyclicNames.formUnion(schema.cyclicNames)
        openReferences.merge(schema.openReferences) { type, _ in type }
        unnamedCases.merge(schema.unnamedCases) { names, _ in names }
    }

    private mutating func rename(_ names: [String: String]) {
        storedRoot = storedRoot.renamingReferences(names)
        storedDefs = Dictionary(
            uniqueKeysWithValues: storedDefs.map { (names[$0.key] ?? $0.key, $0.value.renamingReferences(names)) }
        )
    }

    /// Names the cases of each enumeration whose definitions are all known.
    ///
    /// The name of a case depends on the other definitions that the enumeration refers to.
    /// Some of them aren't known while there are open references.
    private mutating func nameCases() {
        for (typeName, baseNames) in unnamedCases.sorted(by: { $0.key < $1.key }) {
            let reachable = definitionNames(reachableFrom: typeName)
            guard reachable.isDisjoint(with: openReferences.keys) else { continue }
            unnamedCases[typeName] = nil

            let temporaryNames = baseNames.indices.map { Self.temporaryCaseName(baseNames[$0], at: $0) }
            guard temporaryNames.allSatisfy(reachable.contains) else {
                // Another definition of the enumeration has replaced the one with these cases.
                for name in temporaryNames { storedDefs[name] = nil }
                continue
            }
            let names = Self.caseNames(baseNames, in: typeName, avoiding: reachable)
            for name in names where storedDefs[name] != nil {
                fatalError("Duplicate type '\(name)' with different structure")
            }
            rename(Dictionary(uniqueKeysWithValues: zip(temporaryNames, names)))
        }
    }

    /// Returns the names of the definitions of an enumeration's cases.
    ///
    /// Cases whose names differ only in their first letter, like `foo` and `Foo`,
    /// or a value's type with the same name,
    /// get the first free numeric suffix, starting at 2.
    static func caseNames(_ baseNames: [String], in typeName: String, avoiding others: Set<String>) -> [String] {
        var taken = others.union([typeName])
        return baseNames.map { baseName in
            var name = baseName
            var suffix = 2
            while !taken.insert(name).inserted {
                name = "\(baseName)\(suffix)"
                suffix += 1
            }
            return name
        }
    }

    /// Returns the names of the cases in the definition of an enumeration, if it's one with these cases.
    static func caseNames(_ baseNames: [String], in definition: Node?) -> [String]? {
        guard case .anyOf(let choices)? = definition, choices.count == baseNames.count else { return nil }
        let names = choices.compactMap { if case .ref(let name) = $0 { name } else { nil } }
        guard names.count == baseNames.count, zip(names, baseNames).allSatisfy({ $0.hasPrefix($1) }) else { return nil }
        return names
    }

    private func definitionNames(reachableFrom name: String) -> Set<String> {
        var names: Set<String> = [name]
        var unvisited = [name]
        while let next = unvisited.popLast() {
            for reference in storedDefs[next]?.references ?? [] where names.insert(reference).inserted {
                unvisited.append(reference)
            }
        }
        return names
    }
}

extension GenerationSchema.Node {
    /// The names that this node refers to, without those in the definitions of these names.
    fileprivate var references: [String] {
        switch self {
        case .ref(let name): [name]
        case .object(let object): object.properties.values.flatMap(\.references)
        case .array(let array): array.items.references
        case .anyOf(let nodes): nodes.flatMap(\.references)
        case .string, .number, .boolean, .null: []
        }
    }

    fileprivate func renamingReferences(_ names: [String: String]) -> Self {
        switch self {
        case .ref(let name):
            return .ref(names[name] ?? name)
        case .object(var object):
            object.properties = object.properties.mapValues { $0.renamingReferences(names) }
            return .object(object)
        case .array(var array):
            array.items = array.items.renamingReferences(names)
            return .array(array)
        case .anyOf(let nodes):
            return .anyOf(nodes.map { $0.renamingReferences(names) })
        case .string, .number, .boolean, .null:
            return self
        }
    }
}
