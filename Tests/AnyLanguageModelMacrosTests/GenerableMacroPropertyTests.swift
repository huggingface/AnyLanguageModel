import SwiftParser
import SwiftSyntax
import SwiftSyntaxMacroExpansion
import SwiftSyntaxMacros
import Testing

@testable import AnyLanguageModelMacros

@Suite("Generable macro properties")
struct GenerableMacroPropertyTests {
    @Test(arguments: [
        "var isPaid: Bool { total > 0 }",
        "var isPaid: Bool { get { total > 0 } }",
        "var isPaid: Bool { get { total > 0 } set { total = newValue ? 1 : 0 } }",
        "static let currency: String = \"USD\"",
    ])
    func computedAndStaticPropertiesAreOmitted(property: String) throws {
        let expected = try expand("var total: Double")
        let actual = try expand("var total: Double\n\(property)")
        #expect(actual == expected)
    }

    @Test(arguments: ["willSet {}", "didSet {}", "willSet {} didSet {}"])
    func propertiesWithObserversAreIncluded(observers: String) throws {
        let expected = try expand("var total: Double")
        let actual = try expand("var total: Double { \(observers) }")
        #expect(actual == expected)
    }

    @Test(arguments: [
        "let version: Int = 1", "let version = 1", "@Guide(description: \"Version\") let version: Int = 1",
    ])
    func initializedConstantsAreOmitted(property: String) throws {
        let expected = try expand("var total: Double")
        let actual = try expand("var total: Double\n\(property)")
        #expect(actual == expected)
    }

    @Test(arguments: [
        ("var a, b: Int", "var a: Int\nvar b: Int"),
        ("var a: Int, b: String", "var a: Int\nvar b: String"),
        ("var a, b: Int, c, d: String", "var a: Int\nvar b: Int\nvar c: String\nvar d: String"),
        ("var a, b: String?", "var a: String?\nvar b: String?"),
        ("var a = 1, b: Int", "var a: String\nvar b: Int"),
        (#"var a = "one", b: Int = 2"#, "var a: String\nvar b: Int"),
        (#"var a = "one", b = "two""#, "var a: String\nvar b: String"),
        ("let a = 1, b: Int", "let b: Int"),
        ("var a: Int { 1 }, b: Int", "var b: Int"),
        ("var a: Int, b: Int { 1 }", "var a: Int"),
        (
            "@Guide(description: \"Count\", .range(1...10)) var a, b: Int",
            "@Guide(description: \"Count\", .range(1...10)) var a: Int\n"
                + "@Guide(description: \"Count\", .range(1...10)) var b: Int"
        ),
    ])
    func propertyListsExpandLikeSeparateDeclarations(list: String, separate: String) throws {
        let expected = try expand(separate)
        let actual = try expand(list)
        #expect(actual == expected)
    }

    @Test(arguments: [("var total: Double = 1", "Double"), (#"var total = "0""#, "String")])
    func mutablePropertiesWithDefaultsAreIncluded(property: String, type: String) throws {
        let expected = try expand("var total: \(type)")
        let actual = try expand(property)
        #expect(actual == expected)
    }

    private func expand(_ properties: String) throws -> [String] {
        let source = """
            @Generable
            struct Receipt {
                \(properties)
            }
            """
        let file = Parser.parse(source: source)
        let declaration = try #require(file.statements.first?.item.as(StructDeclSyntax.self))
        let attribute = try #require(declaration.attributes.first?.as(AttributeSyntax.self))
        return try GenerableMacro.expansion(
            of: attribute,
            providingMembersOf: declaration,
            conformingTo: [],
            in: BasicMacroExpansionContext()
        ).map(\.description)
    }
}
