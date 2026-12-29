import Foundation
import SwiftParser
import SwiftSyntax
import SwiftSyntaxMacroExpansion
import SwiftSyntaxMacros
import Testing

@testable import AnyLanguageModelMacros

@Suite("Generable macro guides")
struct GenerableMacroGuideTests {
    /// The schema property that the `@Generable` expansion of a structure gives `property`.
    private func expandedProperty(_ property: String, line: String) throws -> String {
        let source = """
            @Generable
            struct Sample {
                \(property)
            }
            """
        let file = Parser.parse(source: source)
        let structDecl = try #require(file.statements.first?.item.as(StructDeclSyntax.self))
        let attribute = try #require(structDecl.attributes.first?.as(AttributeSyntax.self))
        let members = try GenerableMacro.expansion(
            of: attribute,
            providingMembersOf: structDecl,
            conformingTo: [],
            in: BasicMacroExpansionContext()
        )
        let schema = try #require(members.map(\.description).first { $0.contains("generationSchema") })
        let lines = schema.split(separator: "\n").map { $0.trimmingCharacters(in: .whitespaces) }
        let start = try #require(lines.firstIndex { $0.hasPrefix("GenerationSchema.Property(") })
        return try #require(lines[start...].first { $0.hasPrefix("\(line):") })
    }

    /// As in Foundation Models, guides reach the schema as written, in order.
    /// The schema decides what contradicting bounds mean.
    @Test(arguments: [
        ".minimum(10), .maximum(5)",
        ".range(1...9), .minimum(10)",
        ".minimum(-3)",
        ".range(0...Limits.top)",
        ".maximum(1_000)",
        ".count(Limits.top)",
        ".count(2), .element(.range(0...5))",
        "GenerationGuide<Int>.range(1...9)",
        "Limits.guide",
        #".anyOf(["a", "b"])"#,
        "#/a+/#",
    ])
    func guidesAreWrittenAsGiven(guides: String) throws {
        let property = "@Guide(description: \"A value\", \(guides)) var value: Value"
        #expect(try expandedProperty(property, line: "guides") == "guides: [\(guides)]")
    }

    /// The macro sees only the spelling of a type, so no spelling loses the guides.
    @Test(arguments: [
        "Float", "Decimal", "Float?", "Optional<Float>", "Swift.Float", "Foundation.Decimal", "(Float)", "Alias",
    ])
    func guidesDoNotDependOnTheTypeSpelling(type: String) throws {
        let property = "@Guide(.range(1...9)) var value: \(type)"
        #expect(try expandedProperty(property, line: "guides") == "guides: [.range(1...9)]")
        #expect(try expandedProperty(property, line: "type") == "type: \(type).self,")
    }

    @Test(arguments: ["Float ", "Float /* unit */ ", "Float // unit", "Float = 3", "Float/* unit */= 3"])
    func triviaAfterTheTypeIsLeftOut(typeAndTrivia: String) throws {
        let property = "@Guide(.range(1...9)) var value: \(typeAndTrivia)"
        #expect(try expandedProperty(property, line: "guides") == "guides: [.range(1...9)]")
        #expect(try expandedProperty(property, line: "type") == "type: Float.self,")
    }

    @Test(arguments: [
        #""plain""#,
        #""say \"hi\"""#,
        ##"#"a "raw" \d"#"##,
        "Texts.value",
        #""one " + "two""#,
        "nil",
    ])
    func descriptionsAreWrittenAsGiven(description: String) throws {
        let property = "@Guide(description: \(description), .minimum(1)) var value: Int"
        #expect(try expandedProperty(property, line: "description") == "description: \(description),")
    }

    @Test func repeatedGuidesAreCombined() throws {
        let property = """
            @Guide(description: "one") @Guide(.minimum(1)) @Guide(.maximum(9)) var value: Int
            """
        #expect(try expandedProperty(property, line: "description") == #"description: "one","#)
        #expect(try expandedProperty(property, line: "guides") == "guides: [.minimum(1), .maximum(9)]")
    }

    @Test func explicitGenericArgumentKeepsTheGuide() throws {
        let property = "@Guide<Int>(description: \"A value\", .minimum(1)) var value: Int"
        #expect(try expandedProperty(property, line: "description") == #"description: "A value","#)
        #expect(try expandedProperty(property, line: "guides") == "guides: [.minimum(1)]")
    }

    @Test func propertyWithoutAGuide() throws {
        #expect(try expandedProperty("var value: Int", line: "description") == "description: nil,")
        #expect(try expandedProperty("var value: Int", line: "guides") == "guides: []")
    }
}
