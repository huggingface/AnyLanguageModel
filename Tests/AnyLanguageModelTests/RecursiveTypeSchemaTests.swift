import Foundation
import Testing

@testable import AnyLanguageModel

/// A type whose schema is written by hand.
fileprivate protocol SchemaOnly: Generable {}

extension SchemaOnly {
    init(_ content: GeneratedContent) throws { throw GeneratedContentError.typeMismatch }
    var generatedContent: GeneratedContent { GeneratedContent("") }
}

/// How many times a schema of `RecursiveTypeSchemaTests.Part` was made.
private let partSchemaCount = Locked(0)

@Suite("Schemas of types that contain themselves")
struct RecursiveTypeSchemaTests {
    private func name(_ type: any Generable.Type) -> String { String(reflecting: type) }

    private func json(_ schema: GenerationSchema) throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        return String(decoding: try encoder.encode(schema), as: UTF8.self)
    }

    /// Every name that the encoded schema refers to has a definition, and no name is a temporary one.
    private func expectComplete(
        _ schema: GenerationSchema,
        sourceLocation: SourceLocation = #_sourceLocation
    ) throws {
        let json = try json(schema)
        let names = json.matches(of: /"\$ref":"#\/\$defs\/([^"]*)"/).map { String($0.output.1) }
        #expect(Set(names).isSubset(of: schema.defs.keys), "\(json)", sourceLocation: sourceLocation)
        #expect(!json.contains("\\u0000"), "\(json)", sourceLocation: sourceLocation)
        #expect(try JSONDecoder().decode(GenerationSchema.self, from: Data(json.utf8)) == schema)
    }

    /// Uses each type directly, in an array, a property, a union, and a dynamic schema, and all of them in one schema.
    ///
    /// Creating a schema with two definitions of one type would crash.
    private func expectSameDefinitions(
        _ types: [any Generable.Type],
        sourceLocation: SourceLocation = #_sourceLocation
    ) throws {
        func property<T: Generable>(_ type: T.Type, _ name: String) -> GenerationSchema.Property {
            .init(name: name, type: type)
        }
        func items<T: Generable>(_ type: T.Type) -> any Generable.Type { [T].self }
        func dynamic<T: Generable>(_ type: T.Type) throws -> GenerationSchema {
            try GenerationSchema(root: .init(arrayOf: .init(type: type)), dependencies: [])
        }
        struct Holder: SchemaOnly {
            static var generationSchema: GenerationSchema { fatalError("Not used") }
        }
        func holder(_ types: [any Generable.Type]) -> GenerationSchema {
            GenerationSchema(
                type: Holder.self,
                properties: types.enumerated().map { property($1, "p\($0)") }
            )
        }
        for type in types {
            let own = type.generationSchema
            for schema in try [
                own, items(type).generationSchema, holder([type]), GenerationSchema(type: Holder.self, anyOf: [type]),
                dynamic(type),
            ] {
                try expectComplete(schema, sourceLocation: sourceLocation)
                for (name, node) in own.defs {
                    #expect(schema.defs[name] == node, "\(type): \(name)", sourceLocation: sourceLocation)
                }
            }
        }
        let all = holder(types)
        #expect(all == holder(types), sourceLocation: sourceLocation)
        // The names of the holder's properties depend on the order.
        let definitions = all.defs.filter { $0.key != name(Holder.self) }
        #expect(holder(types.reversed()).defs.filter { $0.key != name(Holder.self) } == definitions)
        for start in types.indices {
            let rotated = types[start...] + types[..<start]
            #expect(GenerationSchema(type: Holder.self, anyOf: Array(rotated)).defs == definitions)
        }
    }

    // MARK: - Generable types

    @Test func aTypeRefersToItself() throws {
        let tree = name(Recursive.Tree.self)
        let expected =
            ##"{"$defs":{"\##(tree)":{"additionalProperties":false,"description":"A part of a tree","properties":"##
            + ##"{"children":{"description":"The parts below this one","items":{"$ref":"#/$defs/\##(tree)"},"##
            + ##""maxItems":3,"type":"array"},"name":{"description":"One word","type":"string"}},"##
            + ##""required":["children","name"],"type":"object"}},"$ref":"#/$defs/\##(tree)"}"##
        #expect(try json(Recursive.Tree.generationSchema) == expected)
        guard case .object(let object)? = Recursive.Tree.generationSchema.defs[tree] else {
            Issue.record("Expected an object")
            return
        }
        #expect(object.propertyOrder == ["name", "children"])
    }

    @Test func anArrayOfTheTypeRefersToIt() {
        let schema = [Recursive.Tree].generationSchema
        #expect(schema.root == .array(.init(items: .ref(name(Recursive.Tree.self)))))
        #expect(schema.defs == Recursive.Tree.generationSchema.defs)
    }

    @Test func typesThatContainEachOtherHaveOneDefinitionEach() throws {
        let person = Recursive.Person.generationSchema
        let team = Recursive.Team.generationSchema
        #expect(Set(person.defs.keys) == [name(Recursive.Person.self), name(Recursive.Team.self)])
        #expect(person.defs == team.defs)
        #expect(person.root == .ref(name(Recursive.Person.self)))
        #expect(team.root == .ref(name(Recursive.Team.self)))
    }

    @Test func casesThatCarryTheEnumerationKeepTheirNames() throws {
        let expression = name(Recursive.Expression.self)
        let schema = Recursive.Expression.generationSchema
        let cases = ["Number", "Negative", "Sum"].map { "\(expression).Discriminated\($0)" }
        #expect(Set(schema.defs.keys) == Set(cases + [expression]))
        #expect(schema.defs[expression] == .anyOf(cases.map(GenerationSchema.Node.ref)))
    }

    @Test func theDefinitionsDoNotDependOnWhereATypeIsUsed() throws {
        try expectSameDefinitions([
            Recursive.Tree.self, Recursive.Person.self, Recursive.Team.self, Recursive.Expression.self,
            Recursive.Folder.self, Recursive.Entry.self,
        ])
    }

    struct PlantTool: Tool {
        @Generable struct Arguments { var tree: Recursive.Tree }
        let name = "plant"
        let description = "Plants a tree"
        func call(arguments: Arguments) async throws -> String { arguments.tree.name }
    }

    @Test func toolArgumentsCanContainTheType() throws {
        let schema = PlantTool().parameters
        try expectComplete(schema)
        #expect(schema.defs[name(Recursive.Tree.self)] == Recursive.Tree.generationSchema.defs.values.first)
    }

    // MARK: - Names of cases

    /// A value's type has the name that the case would have, so the case gets another one.
    @Generable enum Statement {
        case block(DiscriminatedBlock)
        case text(String)

        @Generable struct DiscriminatedBlock { var statements: [Statement] }
    }

    /// Here only the value of a value has such a name.
    @Generable enum Command {
        case run(Script)
        case stop

        @Generable struct Script { var steps: [DiscriminatedRun] }
        @Generable struct DiscriminatedRun { var commands: [Command] }
    }

    @Generable enum Letter {
        case a([Letter])
        case A([Letter])
    }

    @Test func caseNamesAvoidTheOtherDefinitions() throws {
        let statement = name(Statement.self)
        let block = name(Statement.DiscriminatedBlock.self)
        for schema in [Statement.generationSchema, Statement.DiscriminatedBlock.generationSchema] {
            #expect(
                schema.defs[statement]
                    == .anyOf([.ref("\(block)2"), .ref("\(statement).DiscriminatedText")])
            )
        }
        let command = name(Command.self)
        for schema in [
            Command.generationSchema, Command.Script.generationSchema, Command.DiscriminatedRun.generationSchema,
        ] {
            #expect(
                schema.defs[command]
                    == .anyOf([.ref("\(command).DiscriminatedRun2"), .ref("\(command).DiscriminatedStop")])
            )
        }
        #expect(
            Letter.generationSchema.defs[name(Letter.self)]
                == .anyOf(["", "2"].map { .ref("\(name(Letter.self)).DiscriminatedA\($0)") })
        )
        try expectSameDefinitions([
            Statement.self, Statement.DiscriminatedBlock.self, Command.self, Command.Script.self,
            Command.DiscriminatedRun.self, Letter.self,
        ])
    }

    // MARK: - Schemas written by hand

    /// Has the schema of a type that contains it.
    fileprivate struct Alias: SchemaOnly {
        static var generationSchema: GenerationSchema { Original.generationSchema }
    }
    fileprivate struct Original: SchemaOnly {
        static var generationSchema: GenerationSchema {
            GenerationSchema(
                type: Self.self,
                properties: [
                    .init(name: "alias", type: Alias?.self), .init(name: "all", type: [Alias].self),
                    .init(name: "own", type: [Original].self),
                ]
            )
        }
    }

    /// Has a dynamic schema with another name.
    fileprivate struct Renamed: SchemaOnly {
        static var generationSchema: GenerationSchema {
            try! GenerationSchema(
                root: .init(
                    name: "Short",
                    properties: [
                        .init(name: "list", description: "More", schema: .init(type: [Renamed].self)),
                        .init(name: "user", schema: .init(type: UserOfRenamed.self), isOptional: true),
                    ]
                ),
                dependencies: []
            )
        }
    }
    fileprivate struct UserOfRenamed: SchemaOnly {
        static var generationSchema: GenerationSchema {
            GenerationSchema(type: Self.self, properties: [.init(name: "renamed", type: Renamed.self)])
        }
    }

    /// A union that is written in place, like any JSON value.
    fileprivate struct AnyValue: SchemaOnly {
        static var generationSchema: GenerationSchema {
            GenerationSchema(type: Self.self, anyOf: [String.self, [AnyValue].self, Pair.self])
        }
    }
    fileprivate struct Pair: SchemaOnly {
        static var generationSchema: GenerationSchema {
            GenerationSchema(
                type: Self.self,
                properties: [
                    .init(name: "value", description: "One", type: AnyValue.self),
                    .init(name: "values", type: [AnyValue].self),
                ]
            )
        }
    }

    /// An array of itself, and an array of a type that contains it.
    fileprivate struct Nested: SchemaOnly {
        static var generationSchema: GenerationSchema { [Nested].generationSchema }
    }
    fileprivate struct Row: SchemaOnly {
        static var generationSchema: GenerationSchema { [Cell].generationSchema }
    }
    fileprivate struct Cell: SchemaOnly {
        static var generationSchema: GenerationSchema {
            GenerationSchema(type: Self.self, properties: [.init(name: "row", description: "Inner", type: Row.self)])
        }
    }

    /// Reaches a union that is ready while a type in that union isn't.
    fileprivate struct Hub: SchemaOnly {
        static var generationSchema: GenerationSchema {
            GenerationSchema(
                type: Self.self,
                properties: [.init(name: "choice", type: Choice.self), .init(name: "alias", type: ChoiceAlias.self)]
            )
        }
    }
    @Generable fileprivate enum Choice { case hub([Hub]), hubs([[Hub]]), end }
    fileprivate struct ChoiceAlias: SchemaOnly {
        static var generationSchema: GenerationSchema { Choice.generationSchema }
    }

    @Test func referencesNameTheDefinitionThatATypeHas() throws {
        #expect(Alias.generationSchema == Original.generationSchema)
        #expect(Array(Original.generationSchema.defs.keys) == [name(Original.self)])
        #expect(Set(Renamed.generationSchema.defs.keys) == ["Short", name(UserOfRenamed.self)])
        #expect(UserOfRenamed.generationSchema.defs == Renamed.generationSchema.defs)
        try expectSameDefinitions([Alias.self, Original.self])
        try expectSameDefinitions([Renamed.self, UserOfRenamed.self])
    }

    @Test func schemasWrittenInPlaceGetADefinition() throws {
        #expect(AnyValue.generationSchema.defs[name(AnyValue.self)] == AnyValue.generationSchema.root)
        #expect(Nested.generationSchema.root == .array(.init(items: .ref(name(Nested.self)))))
        try expectSameDefinitions([AnyValue.self, Pair.self])
        try expectSameDefinitions([Nested.self])
        try expectSameDefinitions([Row.self, Cell.self])
    }

    @Test func aUnionCanBeReadyBeforeATypeInIt() throws {
        try expectSameDefinitions([Hub.self, Choice.self, ChoiceAlias.self])
        try expectSameDefinitions([Choice.self, ChoiceAlias.self, Hub.self])
    }

    /// The stored schema is made while the schema of `Owner` isn't ready.
    fileprivate struct Owner: SchemaOnly {
        static var generationSchema: GenerationSchema {
            GenerationSchema(type: Self.self, properties: [.init(name: "stored", type: [Stored].self)])
        }
    }
    fileprivate struct Stored: SchemaOnly {
        static let generationSchema = GenerationSchema(
            type: Stored.self,
            properties: [.init(name: "owner", type: [Owner].self)]
        )
    }

    @Test func aStoredSchemaIsCompletedWhenItIsUsed() throws {
        let owner = [Owner].generationSchema
        try expectComplete(owner)
        try expectComplete(Stored.generationSchema)
        #expect(Stored.generationSchema.defs == owner.defs)
        #expect(Owner.generationSchema.defs == owner.defs)
        try expectSameDefinitions([Owner.self, Stored.self])
    }

    /// A union with a type whose stored schema leads back to it.
    fileprivate struct Shelf: SchemaOnly {
        static var generationSchema: GenerationSchema {
            GenerationSchema(type: Self.self, properties: [.init(name: "entries", type: [ShelfEntry].self)])
        }
    }
    fileprivate struct ShelfEntry: SchemaOnly {
        static var generationSchema: GenerationSchema {
            GenerationSchema(type: Self.self, anyOf: [Recursive.Tree.self, ShelfLink.self, ShelfRow.self])
        }
    }
    fileprivate struct ShelfRow: SchemaOnly {
        static var generationSchema: GenerationSchema { [ShelfLink].generationSchema }
    }
    fileprivate struct ShelfLink: SchemaOnly {
        static let generationSchema = GenerationSchema(
            type: ShelfLink.self,
            properties: [.init(name: "target", type: [Shelf].self)]
        )
    }
    fileprivate struct ShelfLinkUser: SchemaOnly {
        static var generationSchema: GenerationSchema {
            GenerationSchema(type: Self.self, properties: [.init(name: "link", type: ShelfLink.self)])
        }
    }

    /// The stored schema has the definitions of the union and the array before their own schemas are made.
    ///
    /// `ShelfLink.generationSchema` must not be the first schema that is read,
    /// because Swift can't initialize a stored property inside its own initialization.
    @Test func aStoredSchemaCanHaveTheDefinitionOfAUnion() throws {
        let user = ShelfLinkUser.generationSchema
        try expectComplete(user)
        let shelf = [Shelf].generationSchema
        #expect(shelf.defs == user.defs.filter { $0.key != name(ShelfLinkUser.self) })
        try expectSameDefinitions([
            ShelfLinkUser.self, Shelf.self, ShelfLink.self, ShelfEntry.self, ShelfRow.self,
        ])
    }

    /// Keeps its schema in a dictionary, where the value that is made last, the outer one, stays.
    fileprivate struct Cached: SchemaOnly {
        static let schemas = Locked<[String: GenerationSchema]>([:])
        static var generationSchema: GenerationSchema {
            if let schema = schemas.withLock({ $0["schema"] }) { return schema }
            let schema = GenerationSchema(type: Self.self, properties: [.init(name: "contents", type: Contents.self)])
            schemas.withLock { $0["schema"] = schema }
            return schema
        }
    }
    fileprivate struct Contents: SchemaOnly {
        static var generationSchema: GenerationSchema {
            GenerationSchema(type: Self.self, properties: [.init(name: "entries", type: [CachedEntry].self)])
        }
    }
    fileprivate struct CachedEntry: SchemaOnly {
        static var generationSchema: GenerationSchema {
            GenerationSchema(type: Self.self, anyOf: [Category.self, Cached.self])
        }
    }

    /// The first read keeps a complete schema, which has no open reference when other schemas use it.
    @Test func aTypeCanKeepItsCompleteSchema() throws {
        try expectComplete(Cached.generationSchema)
        try expectSameDefinitions([Cached.self, Contents.self, CachedEntry.self])
    }

    /// Has a schema that was written as JSON, with the same object as the root and as a definition.
    fileprivate struct Decoded: SchemaOnly {
        static var generationSchema: GenerationSchema {
            let name = String(reflecting: Self.self)
            let node = ##""type":"object","properties":{"next":{"$ref":"#/$defs/\##(name)"}},"required":[]"##
            let json = ##"{\##(node),"$defs":{"\##(name)":{\##(node)}}}"##
            return try! JSONDecoder().decode(GenerationSchema.self, from: Data(json.utf8))
        }
    }

    /// Only the schemas that this package makes finite get a reference at the root.
    @Test func aDecodedSchemaStaysAsItIs() {
        let schema = Decoded.generationSchema
        #expect(schema.root == schema.defs[name(Decoded.self)])
        #expect([Decoded].generationSchema.root == .array(.init(items: schema.root)))
    }

    /// Two types that contain each other, and a type with a decoded schema.
    fileprivate struct Left: SchemaOnly {
        static var generationSchema: GenerationSchema {
            GenerationSchema(
                type: Self.self,
                properties: [.init(name: "right", type: [Right].self), .init(name: "decoded", type: [Decoded].self)]
            )
        }
    }
    fileprivate struct Right: SchemaOnly {
        static var generationSchema: GenerationSchema {
            GenerationSchema(
                type: Self.self,
                properties: [.init(name: "decoded", type: Decoded.self), .init(name: "left", type: [Left].self)]
            )
        }
    }

    /// The decoded schema is the same whether or not another schema brought its definition before.
    @Test func typesThatContainEachOtherCanUseADecodedSchema() throws {
        try expectSameDefinitions([Left.self, Right.self])
        try expectSameDefinitions([Right.self, Left.self])
    }

    /// A type that is nothing but itself has a definition that no value satisfies.
    fileprivate struct Itself: SchemaOnly {
        static var generationSchema: GenerationSchema {
            try! GenerationSchema(root: .init(type: Itself.self), dependencies: [])
        }
    }

    @Test func aTypeThatIsOnlyItselfHasADefinition() throws {
        let schema = Itself.generationSchema
        #expect(schema.defs == [name(Itself.self): .ref(name(Itself.self))])
        #expect(throws: GenerationSchema.InliningError.self) { try schema.inlinedJSONSchema() }
        #expect(schema.schemaPrompt().contains("$defs"))
    }

    // MARK: - Getters that do more than make a schema

    /// Starts work while its schema is being made.
    fileprivate struct Category: SchemaOnly {
        @TaskLocal static var work: (@Sendable () -> Void)?
        static var names: [String] {
            work?()
            return ["a", "b"]
        }
        static var generationSchema: GenerationSchema { GenerationSchema(type: Self.self, anyOf: names) }
    }
    /// The macro's getter evaluates the guide.
    @Generable fileprivate struct Note {
        var title: String
        @Guide(description: "One of the names", .anyOf(RecursiveTypeSchemaTests.Category.names)) var category: String
    }
    @Generable fileprivate struct Notebook { var notes: [Note] }
    fileprivate struct Item: SchemaOnly {
        static var generationSchema: GenerationSchema {
            GenerationSchema(
                type: Self.self,
                properties: [.init(name: "category", type: Category.self), .init(name: "parts", type: [Item].self)]
            )
        }
    }

    private static func itemSchemas() throws -> [GenerationSchema] {
        [
            Category.generationSchema, Item.generationSchema, [Item].generationSchema,
            try GenerationSchema(root: .init(type: Item.self), dependencies: []),
            Note.generationSchema, [Note].generationSchema, Notebook.generationSchema,
        ]
    }

    private func jsonOfItemSchemas() throws -> [String] { try Self.itemSchemas().map(json) }

    /// The task inherits the task-local values of the getter, and goes on after the getter returns.
    @Test(arguments: [2, 6]) func aTaskThatAGetterStartsMakesCompleteSchemas(_ index: Int) async throws {
        let expected = try jsonOfItemSchemas()
        let (gate, opening) = AsyncStream<Void>.makeStream()
        let started = Locked<Task<[String], any Error>?>(nil)
        let schema = Category.$work.withValue(
            {
                started.withLock { task in
                    if task != nil { return }
                    task = Task {
                        for await _ in gate {}
                        return try Category.$work.withValue(nil) { try jsonOfItemSchemas() }
                    }
                }
            },
            operation: { index == 2 ? [Item].generationSchema : Notebook.generationSchema }
        )
        opening.finish()
        let task = try #require(started.withLock { $0 })
        #expect(try await task.value == expected)
        #expect(try json(schema) == expected[index])
    }

    /// The getter waits, so the types are still in progress while the other task and thread make their schemas.
    @available(macOS 15.0, iOS 18.0, macCatalyst 18.0, tvOS 18.0, watchOS 11.0, visionOS 2.0, *)
    @Test func aGetterCanWaitForOtherThreads() throws {
        let expected = try jsonOfItemSchemas()
        let made = Locked<[[String]]>([])
        let executor = BlockingTaskExecutor()
        let schema = Category.$work.withValue(
            {
                let group = DispatchGroup()
                @Sendable func make() {
                    let schemas = Category.$work.withValue(nil) { try? jsonOfItemSchemas() }
                    made.withLock { $0.append(schemas ?? []) }
                    group.leave()
                }
                group.enter()
                Task(executorPreference: executor) { make() }
                group.enter()
                DispatchQueue(label: "RecursiveTypeSchemaTests").async { make() }
                group.wait()
            },
            operation: { [Item].generationSchema }
        )
        let results = made.withLock { $0 }
        #expect(!results.isEmpty && results.allSatisfy { $0 == expected })
        #expect(try json(schema) == expected[2])
    }

    /// The caller decides how long the list can be.
    fileprivate struct SizedList: SchemaOnly {
        @TaskLocal static var limit = 1
        static var generationSchema: GenerationSchema {
            try! GenerationSchema(
                root: .init(arrayOf: .init(type: String.self), maximumElements: limit),
                dependencies: []
            )
        }
    }
    fileprivate struct Table: SchemaOnly {
        static var generationSchema: GenerationSchema {
            GenerationSchema(
                type: Self.self,
                properties: [
                    SizedList.$limit.withValue(3) { .init(name: "columns", type: SizedList.self) },
                    SizedList.$limit.withValue(9) { .init(name: "rows", type: SizedList.self) },
                ]
            )
        }
    }

    @Test func aGetterCanDependOnItsCaller() throws {
        for schema in [Table.generationSchema, [Table].generationSchema] {
            guard case .object(let table)? = schema.defs[name(Table.self)] else {
                Issue.record("Expected an object")
                return
            }
            func limit(_ key: String) -> Int? {
                guard case .array(let array)? = table.properties[key] else { return nil }
                return array.maxItems
            }
            #expect(limit("columns") == 3)
            #expect(limit("rows") == 9)
        }
    }

    /// Tries to encode its schema before the schema is ready.
    fileprivate struct SelfEncoding: SchemaOnly {
        static let errors = Locked<[any Error]>([])
        static var generationSchema: GenerationSchema {
            let schema = GenerationSchema(type: Self.self, properties: [.init(name: "next", type: [Self].self)])
            do { _ = try JSONEncoder().encode(schema) } catch { errors.withLock { $0.append(error) } }
            return schema
        }
    }

    /// The JSON would have a reference to a definition that doesn't exist.
    @Test func aSchemaThatIsNotReadyCannotBeEncoded() throws {
        try expectComplete([SelfEncoding].generationSchema)
        let errors = SelfEncoding.errors.withLock { $0 }
        #expect(!errors.isEmpty && errors.allSatisfy { $0 is EncodingError })
    }

    // MARK: - Dynamic schemas

    @Test func aDynamicSchemaTakesThePlaceOfATypeInACycle() throws {
        let team = name(Recursive.Team.self)
        let schema = try GenerationSchema(
            root: .init(type: Recursive.Person.self),
            dependencies: [.init(name: team, properties: [.init(name: "title", schema: .init(type: String.self))])]
        )
        try expectComplete(schema)
        guard case .object(let object)? = schema.defs[team] else {
            Issue.record("Expected an object")
            return
        }
        #expect(object.propertyOrder == ["title"])
    }

    // MARK: - Reading a schema

    /// Foundation Models encodes a type that contains itself with references to the root.
    @Test func aReferenceToTheRootHasADefinition() throws {
        func decoded(_ json: String) throws -> GenerationSchema {
            try JSONDecoder().decode(GenerationSchema.self, from: Data(json.utf8))
        }
        let properties = ##""properties":{"children":{"type":"array","items":{"$ref":"#"}}},"required":["children"]"##
        let titled = try decoded(#"{"type":"object","title":"Tree",\#(properties)}"#)
        #expect(titled.root == .ref("Tree"))
        let children = GenerationSchema.Node.array(.init(items: .ref("Tree")))
        let object = GenerationSchema.ObjectNode(
            description: nil,
            properties: ["children": children],
            required: ["children"]
        )
        #expect(titled.defs == ["Tree": .object(object)])
        try expectComplete(titled)

        let taken = try decoded(#"{"type":"object",\#(properties),"$defs":{"Root":{"type":"string"}}}"#)
        #expect(taken.root == .ref("Root_"))
        try expectComplete(taken)

        // A JSON Pointer reads `/` as another level, and `~` and `%` start an escape.
        let names = [
            "Tree/Node": "Tree_Node", "A tree": "A_tree", "A~1": "A_1", "50%": "50_", "": "Root", "A.b-c_1": "A.b-c_1",
        ]
        for (title, name) in names {
            let schema = try decoded(#"{"type":"object","title":"\#(title)",\#(properties)}"#)
            #expect(schema.root == .ref(name))
            try expectComplete(schema)
        }
    }

    /// Has a schema that was written as JSON, with references to the root.
    fileprivate struct Titled<Key>: SchemaOnly {
        static var generationSchema: GenerationSchema {
            let titles = ["Int": #""title":"A tree","#, "Int8": #""title":"A thread","#]
            let title = titles["\(Key.self)"] ?? ""
            let next = ##""next":{"$ref":"#"},"\##(Key.self)":{"type":"string"}"##
            let json = #"{\#(title)"type":"object","properties":{\#(next)},"required":[]}"#
            return try! JSONDecoder().decode(GenerationSchema.self, from: Data(json.utf8))
        }
    }

    /// Two of them have other titles, and two have none.
    @Test func typesWithDecodedSchemasStayApart() throws {
        let types: [any Generable.Type] = [
            Titled<Int>.self, Titled<Int8>.self, Titled<Int16>.self, Titled<Int32>.self,
        ]
        let names = types.map { String(reflecting: $0) }
        for order in [types, types.reversed()] {
            let schema = GenerationSchema(type: Recursive.Tree.self, anyOf: order)
            try expectComplete(schema)
            #expect(Set(schema.defs.keys) == Set(names))
        }
        #expect(Titled<Int>.generationSchema.root == .ref("A_tree"))
        #expect(Titled<Int16>.generationSchema.root == .ref("Root"))
    }

    /// Both `#` and `#/$defs/#` then name the definition.
    @Test func aDefinitionCanHaveTheNameOfTheRoot() throws {
        for root in [##""$ref":"#/$defs/#""##, ##""type":"object","properties":{"next":{"$ref":"#"}},"required":[]"##] {
            let json = ##"{\##(root),"$defs":{"#":{"type":"string"}}}"##
            let schema = try JSONDecoder().decode(GenerationSchema.self, from: Data(json.utf8))
            #expect(Array(schema.defs.keys) == ["#"])
            try expectComplete(schema)
        }
    }

    @Test func thePromptHasTheDefinitions() throws {
        let tree = name(Recursive.Tree.self)
        for (schema, header) in [
            (Recursive.Tree.generationSchema, "object schema (A part of a tree)"),
            ([Recursive.Tree].generationSchema, "array schema"),
        ] {
            let prompt = schema.schemaPrompt()
            #expect(prompt.contains(header), "\(prompt)")
            #expect(prompt.contains("$defs"))
            #expect(prompt.contains(tree))
        }
    }

    @Test func aSchemaWithoutReferencesIsNotPossible() {
        let tree = name(Recursive.Tree.self)
        for schema in [Recursive.Tree.generationSchema, [Recursive.Tree].generationSchema] {
            #expect(throws: GenerationSchema.InliningError.recursiveReference(tree)) {
                try schema.inlinedJSONSchema()
            }
        }
        // A team contains people and teams, and the error always names the same one.
        for _ in 0 ..< 20 {
            #expect(throws: GenerationSchema.InliningError.recursiveReference(name(Recursive.Person.self))) {
                try Recursive.Person.generationSchema.inlinedJSONSchema()
            }
        }
        let message = GenerationSchema.InliningError.recursiveReference(tree).localizedDescription
        #expect(message.contains("contains itself"))
    }

    // MARK: - Values

    private let tree = Recursive.Tree(
        name: "root",
        children: [
            .init(name: "left", children: [.init(name: "leaf", children: [])]),
            .init(name: "right", children: []),
        ]
    )

    @Test func contentConvertsToTheTypeAndBack() throws {
        #expect(try Recursive.Tree(tree.generatedContent) == tree)
        #expect(try Recursive.Tree(GeneratedContent(json: tree.generatedContent.jsonString)) == tree)
        let expression = Recursive.Expression.sum(.negative(.number(1)), .number(2))
        #expect(try Recursive.Expression(expression.generatedContent) == expression)

        // The JSON of a reply that isn't complete yet
        let partial = try Recursive.Tree.PartiallyGenerated(
            GeneratedContent(json: #"{"name":"root","children":[{"name":"left","children":[{"name":"le"#)
        )
        #expect(partial.name == "root")
        #expect(partial.children?.first?.children?.first?.name == "le")
        #expect(partial.children?.first?.children?.first?.children == nil)
    }

    @Test func sessionsAnswerWithTheType() async throws {
        let json = tree.generatedContent.jsonString
        let model = MockLanguageModel { _, _ in json }
        let session = LanguageModelSession(model: model)
        let response = try await session.respond(to: "Make a tree", generating: Recursive.Tree.self)
        #expect(response.content == tree)
        let list = try await LanguageModelSession(model: MockLanguageModel { _, _ in "[\(json)]" })
            .respond(to: "Make trees", generating: [Recursive.Tree].self)
        #expect(list.content == [tree])

        let stream = try await LanguageModelSession(model: model)
            .streamResponse(to: "Make a tree", generating: Recursive.Tree.self).collect()
        #expect(stream.content == tree)
    }

    @Test func aTranscriptKeepsTheSchema() throws {
        let transcript = Transcript(entries: [
            .instructions(
                .init(segments: [], toolDefinitions: [Transcript.ToolDefinition(tool: PlantTool())])
            ),
            .prompt(
                .init(
                    segments: [.text(.init(content: "Make a tree"))],
                    responseFormat: .init(type: Recursive.Tree.self)
                )
            ),
        ])
        let decoded = try JSONDecoder().decode(Transcript.self, from: JSONEncoder().encode(transcript))
        #expect(decoded == transcript)
    }

    // MARK: - Many types

    /// Six types that each contain all six. There are about two thousand paths through them.
    fileprivate struct Part<Key>: SchemaOnly {
        static var generationSchema: GenerationSchema {
            partSchemaCount.withLock { $0 += 1 }
            return GenerationSchema(
                type: Self.self,
                properties: [
                    .init(name: "a", type: [Part<Int>].self), .init(name: "b", type: [Part<Int8>].self),
                    .init(name: "c", type: [Part<Int16>].self), .init(name: "d", type: [Part<Int32>].self),
                    .init(name: "e", type: [Part<Int64>].self), .init(name: "f", type: [Part<UInt>].self),
                ]
            )
        }
    }

    @Test func typesThatAllContainEachOtherAreNotVisitedAlongEachPath() throws {
        partSchemaCount.withLock { $0 = 0 }
        let schema = Part<Int>.generationSchema
        #expect(schema.defs.count == 6)
        // Each of the six properties visits the six types once.
        #expect(partSchemaCount.withLock { $0 } <= 40)
        #expect(Part<UInt>.generationSchema.defs == schema.defs)
    }

    @Test func schemasCanBeMadeConcurrently() async throws {
        let expected = Recursive.Person.generationSchema
        await withTaskGroup(of: Bool.self) { group in
            for index in 0 ..< 200 {
                group.addTask {
                    let schema =
                        index.isMultiple(of: 2)
                        ? Recursive.Person.generationSchema : Recursive.Team.generationSchema
                    return schema.defs == expected.defs
                }
            }
            for await isEqual in group { #expect(isEqual) }
        }
    }
}
