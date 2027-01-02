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
