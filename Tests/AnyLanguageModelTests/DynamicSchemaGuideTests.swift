import Foundation
import Testing

@testable import AnyLanguageModel

@Generable
private struct Placeholder {
    var value: Int
}

@Generable
private enum Kind {
    case cat, dog
}

@Generable
private enum Shape {
    case circle(radius: Int)
    case named(String)
}

@Generable(description: "A pet")
private struct Pet {
    @Guide(.range(1 ... 5)) var age: Int
    var kind: Kind
}

@Generable
private struct Owner {
    var pet: Pet
    @Guide(.count(2)) var others: [Pet]
}

/// A type whose schema is the one of another type.
private struct Wrapper: Generable {
    var pet: Pet

    static var generationSchema: GenerationSchema { Pet.generationSchema }

    init(_ content: GeneratedContent) throws { pet = try Pet(content) }

    var generatedContent: GeneratedContent { pet.generatedContent }
}

/// A type whose schema is a number.
private struct Celsius: Generable {
    var degrees: Int

    static var generationSchema: GenerationSchema { Int.generationSchema }

    init(_ content: GeneratedContent) throws { degrees = try Int(content) }

    var generatedContent: GeneratedContent { degrees.generatedContent }
}

/// Types that each define "Address", with different properties.
private struct Home: Generable {
    static var generationSchema: GenerationSchema { addressSchema(property: "street") }

    init(_ content: GeneratedContent) throws {}

    var generatedContent: GeneratedContent { GeneratedContent(properties: [:]) }
}

private struct Website: Generable {
    static var generationSchema: GenerationSchema { addressSchema(property: "url") }

    init(_ content: GeneratedContent) throws {}

    var generatedContent: GeneratedContent { GeneratedContent(properties: [:]) }
}

private struct Animal: Generable {
    static var generationSchema: GenerationSchema {
        let animal = DynamicGenerationSchema(
            name: "Animal",
            properties: [
                .init(name: "age", schema: .init(type: Int.self)), .init(name: "kind", schema: .init(type: Kind.self)),
            ]
        )
        return try! GenerationSchema(root: animal, dependencies: [])
    }

    init(_ content: GeneratedContent) throws {}

    var generatedContent: GeneratedContent { GeneratedContent(properties: [:]) }
}

private func address(property: String) -> DynamicGenerationSchema {
    .init(name: "Address", properties: [.init(name: property, schema: .init(type: String.self))])
}

private func addressSchema(property: String) -> GenerationSchema {
    try! GenerationSchema(root: address(property: property), dependencies: [])
}

/// A type whose own schema can't be made, because it never ends.
@Generable
private struct Tree {
    var value: Int
    var children: [Tree]
}

@Suite("Guides in dynamic schemas")
struct DynamicSchemaGuideTests {
    /// Checks that a dynamic schema has the node that `@Generable` gives a property with the same guides.
    private func expectSameNode<Value: Generable>(
        _ type: Value.Type,
        _ guides: [GenerationGuide<Value>],
        sourceLocation: SourceLocation = #_sourceLocation
    ) throws {
        let property = GenerationSchema.Property(name: "value", description: "A value", type: type, guides: guides)
        let expected = GenerationSchema(type: Placeholder.self, properties: [property])
        let schema = try GenerationSchema(
            root: DynamicGenerationSchema(
                name: String(reflecting: Placeholder.self),
                properties: [
                    .init(name: "value", description: "A value", schema: .init(type: type, guides: guides))
                ]
            ),
            dependencies: []
        )
        #expect(schema == expected, sourceLocation: sourceLocation)
        #expect(schema.defs == expected.defs, sourceLocation: sourceLocation)
    }

    private func root<Value: Generable>(
        _ type: Value.Type,
        _ guides: [GenerationGuide<Value>]
    ) throws -> GenerationSchema.Node {
        try GenerationSchema(root: .init(type: type, guides: guides), dependencies: []).root
    }

    @Test func numbersKeepTheirBounds() throws {
        #expect(try root(Int.self, [.minimum(1)]) == .number(.integer(description: nil, bounds: .from(1))))
        #expect(try root(Int.self, [.maximum(5)]) == .number(.integer(description: nil, bounds: .through(5))))
        #expect(try root(Int.self, [.range(1 ... 5)]) == .number(.integer(description: nil, bounds: .closed(1 ... 5))))

        let tenths = GenerationSchema.Node.number(.floatingPoint(description: nil, bounds: .closed(0.1 ... 0.7)))
        #expect(try root(Double.self, [.range(0.1 ... 0.7)]) == tenths)
        #expect(try root(Float.self, [.range(0.1 ... 0.7)]) == tenths)
        let decimals = try #require(Decimal(string: "0.1")) ... #require(Decimal(string: "0.7"))
        #expect(try root(Decimal.self, [.range(decimals)]) == tenths)
    }

    /// As in Foundation Models, a later guide replaces the bounds that it gives.
    @Test func laterBoundReplacesEarlierOne() throws {
        #expect(
            try root(Int.self, [.range(1 ... 5), .range(3 ... 9)])
                == .number(.integer(description: nil, bounds: .closed(3 ... 9)))
        )
        #expect(
            try root(Int.self, [.range(1 ... 5), .maximum(3)])
                == .number(.integer(description: nil, bounds: .closed(1 ... 3)))
        )
        #expect(
            try root(Double.self, [.minimum(3), .minimum(1), .maximum(5)])
                == .number(.floatingPoint(description: nil, bounds: .closed(1 ... 5)))
        )
    }

    /// JSON has no number for an infinite bound, and nothing compares with NaN.
    @Test func boundsThatAreNotFiniteAreIgnored() throws {
        func number(_ bounds: Bounds<Double>) -> GenerationSchema.Node {
            .number(.floatingPoint(description: nil, bounds: bounds))
        }
        #expect(try root(Double.self, [.range(0 ... .infinity)]) == number(.from(0)))
        #expect(try root(Double.self, [.range(-.infinity ... 5)]) == number(.through(5)))
        #expect(try root(Float.self, [.range(0 ... .infinity)]) == number(.from(0)))
        #expect(try root(Double.self, [.minimum(.nan), .maximum(.nan)]) == number(.unbounded))
        #expect(try root(Float.self, [.minimum(.nan)]) == number(.unbounded))
        #expect(try root(Decimal.self, [.minimum(.nan)]) == number(.unbounded))
        #expect(try root(Double.self, [.range(1 ... 5), .maximum(.infinity)]) == number(.closed(1 ... 5)))
        #expect(try root([Double].self, [.element(.minimum(-.infinity))]) == [Double].generationSchema.root)

        let property = GenerationSchema.Property(name: "value", type: Double.self, guides: [.range(0 ... .infinity)])
        #expect(property.node == number(.from(0)))
        _ = try JSONEncoder().encode(GenerationSchema(type: Placeholder.self, properties: [property]))
    }

    @Test func scalarsMatchGenerableProperties() throws {
        try expectSameNode(Bool.self, [])
        try expectSameNode(Int.self, [])
        try expectSameNode(Int.self, [.range(1 ... 5)])
        try expectSameNode(Int.self, [.range(1 ... 5), .minimum(8)])
        try expectSameNode(Float.self, [.minimum(0.1), .maximum(0.7)])
        try expectSameNode(Double.self, [.range(0.1 ... 0.7)])
        try expectSameNode(Decimal.self, [.maximum(5)])
        try expectSameNode(String.self, [])
        try expectSameNode(String.self, [.constant("a")])
        try expectSameNode(String.self, [.anyOf(["a", "b"]), .constant("a")])
        try expectSameNode(String.self, [.pattern(#/a+/#)])
    }

    @Test func arraysMatchGenerableProperties() throws {
        try expectSameNode([Int].self, [])
        try expectSameNode([Int].self, [.count(3)])
        try expectSameNode([Int].self, [.minimumCount(2)])
        try expectSameNode([Int].self, [.maximumCount(4)])
        try expectSameNode([Int].self, [.count(2 ... 4), .minimumCount(3)])
        try expectSameNode([[String]].self, [.count(2)])
        try expectSameNode([Kind].self, [.count(2)])
        try expectSameNode([Pet].self, [.count(2)])

        guard case .array(let array) = try root([Int].self, [.count(2 ... 4), .minimumCount(3)]) else {
            Issue.record("Expected an array")
            return
        }
        #expect(array.items == Int.generationSchema.root)
        #expect(array.minItems == 3)
        #expect(array.maxItems == 4)
    }

    /// As in Foundation Models, guides of the elements combine like guides of a value.
    @Test func elementGuidesReachTheElements() throws {
        let integers: [GenerationGuide<[Int]>] = [.count(3), .element(.range(1 ... 9)), .element(.maximum(5))]
        guard case .array(let array) = try root([Int].self, integers) else {
            Issue.record("Expected an array")
            return
        }
        #expect(array.items == .number(.integer(description: nil, bounds: .closed(1 ... 5))))
        #expect(array.minItems == 3)
        #expect(array.maxItems == 3)

        let strings: [GenerationGuide<[String]>] = [.element(.constant("a")), .element(.anyOf(["b", "c"]))]
        guard case .array(let array) = try root([String].self, strings) else {
            Issue.record("Expected an array")
            return
        }
        #expect(array.items == .string(.init(enumChoices: ["a"], isConstant: true)))

        let nested: [GenerationGuide<[[Double]]>] = [.element(.count(2)), .element(.element(.minimum(0.5)))]
        guard case .array(let outer) = try root([[Double]].self, nested), case .array(let inner) = outer.items else {
            Issue.record("Expected an array of arrays")
            return
        }
        #expect(outer.minItems == nil)
        #expect(inner.minItems == 2)
        #expect(inner.items == .number(.floatingPoint(description: nil, bounds: .from(0.5))))

        try expectSameNode([Int].self, integers)
        try expectSameNode([String].self, strings)
        try expectSameNode([[Double]].self, nested)
    }

    @Test func generableTypesMatchGenerableProperties() throws {
        try expectSameNode(Kind.self, [])
        try expectSameNode(Shape.self, [])
        try expectSameNode(Pet.self, [])
        try expectSameNode(Owner.self, [])
        try expectSameNode(Celsius.self, [])
        try expectSameNode(GeneratedContent.self, [])
    }

    @Test func generableTypeNeedsNoDependencies() throws {
        let owner = String(reflecting: Owner.self)
        let pet = String(reflecting: Pet.self)

        let schema = try GenerationSchema(root: .init(type: Owner.self), dependencies: [])
        #expect(schema == Owner.generationSchema)
        #expect(schema.defs == Owner.generationSchema.defs)

        let choice = try GenerationSchema(
            root: .init(name: "Choice", anyOf: [.init(type: Owner.self), .init(arrayOf: .init(type: Pet.self))]),
            dependencies: []
        )
        #expect(Set(choice.defs.keys) == ["Choice", owner, pet, String(reflecting: Kind.self)])

        // As in Foundation Models, a type that is a dependency can be referred to by its name.
        let reference = try GenerationSchema(root: .init(referenceTo: pet), dependencies: [.init(type: Owner.self)])
        #expect(reference.defs == Owner.generationSchema.defs)
    }

    @Test func typeCanHaveTheSchemaOfAnotherType() throws {
        let pet = GenerationSchema.Node.ref(String(reflecting: Pet.self))
        #expect(try root(Wrapper.self, []) == pet)
        #expect(GenerationSchema.Property(name: "value", type: Wrapper.self).node == pet)
    }

    @Test func unionMembersCanHaveTheSchemaOfAnotherType() throws {
        let schema = GenerationSchema(type: Placeholder.self, anyOf: [Wrapper.self, Int.self])
        #expect(schema.root == .anyOf([.ref(String(reflecting: Pet.self)), .ref(String(reflecting: Int.self))]))
        _ = try schema.inlinedJSONSchema()
    }

    @Test func differentDefinitionsWithOneNameThrow() throws {
        func expectDuplicate(
            _ root: DynamicGenerationSchema,
            _ dependencies: [DynamicGenerationSchema],
            sourceLocation: SourceLocation = #_sourceLocation
        ) {
            #expect(sourceLocation: sourceLocation) {
                try GenerationSchema(root: root, dependencies: dependencies)
            } throws: { error in
                guard case GenerationSchema.SchemaError.duplicateType(_, "Address", _) = error else { return false }
                return true
            }
        }
        let home = DynamicGenerationSchema(type: Home.self)
        let website = DynamicGenerationSchema(type: Website.self)
        expectDuplicate(home, [website])
        expectDuplicate(website, [home])
        expectDuplicate(.init(name: "Either", anyOf: [home, website]), [])
        expectDuplicate(home, [address(property: "url")])
        expectDuplicate(.init(name: "Either", anyOf: [address(property: "url"), home]), [])

        // The same definition can come from several places.
        let same = try GenerationSchema(root: .init(arrayOf: home), dependencies: [home, address(property: "street")])
        #expect(Array(same.defs.keys) == ["Address"])

        // Definitions that differ only in the order of their properties are the same,
        // and the app's own order applies.
        let kind = String(reflecting: Kind.self)
        let pet = DynamicGenerationSchema(
            name: "Animal",
            properties: [
                .init(name: "kind", schema: .init(type: Kind.self)), .init(name: "age", schema: .init(type: Int.self)),
            ]
        )
        let ordered = try GenerationSchema(root: .init(type: Animal.self), dependencies: [pet])
        guard case .object(let object)? = ordered.defs["Animal"] else {
            Issue.record("Expected an object")
            return
        }
        #expect(object.propertyOrder == ["kind", "age"])
        #expect(ordered.defs[kind] != nil)
    }

    /// An app that defines a schema with the name of a type means that schema.
    @Test func schemaWithTheNameOfATypeReplacesItsOwn() throws {
        let pet = String(reflecting: Pet.self)
        let replacement = DynamicGenerationSchema(
            name: pet,
            properties: [.init(name: "nickname", schema: .init(type: String.self))]
        )
        let dependent = try GenerationSchema(
            root: .init(name: "Root", properties: [.init(name: "owner", schema: .init(type: Owner.self))]),
            dependencies: [replacement]
        )
        let inline = try GenerationSchema(
            root: .init(
                name: "Root",
                properties: [
                    .init(name: "first", schema: replacement),
                    .init(name: "second", schema: .init(type: Pet.self)),
                ]
            ),
            dependencies: []
        )
        for schema in [dependent, inline] {
            guard case .object(let object)? = schema.defs[pet] else {
                Issue.record("Expected an object")
                continue
            }
            #expect(object.propertyOrder == ["nickname"])
        }
    }

    @Test func recursiveTypeCanHaveADynamicSchema() throws {
        let name = String(reflecting: Tree.self)
        let tree = DynamicGenerationSchema(
            name: name,
            properties: [
                .init(name: "value", schema: .init(type: Int.self)),
                .init(name: "children", schema: .init(arrayOf: .init(type: Tree.self))),
            ]
        )
        let asRoot = try GenerationSchema(root: tree, dependencies: [])
        let asDependency = try GenerationSchema(root: .init(type: Tree.self), dependencies: [tree])
        let inArray = try GenerationSchema(root: .init(arrayOf: tree), dependencies: [])
        for schema in [asRoot, asDependency, inArray] {
            #expect(Array(schema.defs.keys) == [name])
        }
        #expect(asDependency.root == .ref(name))
    }

    /// The model prefers 9, then 7, then 3.
    @Test func generatedNumbersAreInRange() async throws {
        func generate(_ schema: DynamicGenerationSchema) async throws -> String {
            let backend = MockTokenBackend(
                tokenToText: [
                    0: "9", 1: "7", 2: "3", 3: "[", 4: "]", 5: ",", 6: "</s>", 7: "\"", 8: "{", 9: "}", 10: ":",
                ],
                specialTokens: [6],
                eosToken: 6,
                endTokens: [6],
                maximumTokens: 64
            )
            var generator = try ConstrainedJSONGenerator(
                backend: backend,
                schema: GenerationSchema(root: schema, dependencies: [])
            )
            return try await generator.generate()
        }

        #expect(try await generate(.init(type: Int.self, guides: [.range(1 ... 5)])) == "3")
        #expect(try await generate(.init(type: Int.self, guides: [.range(1 ... 5), .range(3 ... 7)])) == "7")
        let numbers = DynamicGenerationSchema(
            arrayOf: .init(type: Int.self, guides: [.range(1 ... 5)]),
            minimumElements: 2,
            maximumElements: 2
        )
        #expect(try await generate(numbers) == "[3,3]")
        let two = try await generate(.init(type: [Int].self, guides: [.count(2)]))
        #expect(try JSONDecoder().decode([Int].self, from: Data(two.utf8)).count == 2)
        #expect(
            try await generate(.init(type: [Int].self, guides: [.count(2), .element(.range(1 ... 5))])) == "[3,3]"
        )
        #expect(try await generate(.init(type: Double.self, guides: [.range(1 ... 5)])).hasPrefix("3"))
    }
}
