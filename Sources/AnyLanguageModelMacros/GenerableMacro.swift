import SwiftCompilerPlugin
import SwiftSyntax
import SwiftSyntaxBuilder
import SwiftSyntaxMacros

/// Conforms a type to ``Generable`` protocol.
public struct GenerableMacro: MemberMacro, ExtensionMacro {
    public static func expansion(
        of node: AttributeSyntax,
        providingMembersOf declaration: some DeclGroupSyntax,
        conformingTo protocols: [TypeSyntax],
        in context: some MacroExpansionContext
    ) throws -> [DeclSyntax] {
        if let structDecl = declaration.as(StructDeclSyntax.self) {
            let structName = structDecl.name.text

            let description = extractDescription(from: node)
            let explicitNil = try extractRepresentNilExplicitly(from: node)
            let properties = extractGuidedProperties(from: structDecl)

            return [
                generateMemberwiseInit(properties: properties, explicitNil: explicitNil),
                generateInitFromGeneratedContent(structName: structName, properties: properties),
                generateGeneratedContentProperty(
                    structName: structName,
                    description: description,
                    properties: properties,
                    explicitNil: explicitNil
                ),
                generateGenerationSchemaProperty(
                    structName: structName,
                    description: description,
                    properties: properties,
                    explicitNil: explicitNil
                ),
                generatePartiallyGeneratedStruct(structName: structName, properties: properties),
                generateAsPartiallyGeneratedMethod(structName: structName),
                generateInstructionsRepresentationProperty(),
                generatePromptRepresentationProperty(),
            ]
        } else if let enumDecl = declaration.as(EnumDeclSyntax.self) {
            let enumName = enumDecl.name.text

            let description = extractDescription(from: node)
            let cases = extractEnumCases(from: enumDecl)

            return [
                generateEnumInitFromGeneratedContent(enumName: enumName, cases: cases),
                generateEnumGeneratedContentProperty(
                    enumName: enumName,
                    description: description,
                    cases: cases
                ),
                generateEnumGenerationSchemaProperty(
                    enumName: enumName,
                    description: description,
                    cases: cases
                ),
                generateAsPartiallyGeneratedMethodForEnum(enumName: enumName),
                generateInstructionsRepresentationProperty(),
                generatePromptRepresentationProperty(),
            ]
        } else {
            throw GenerableMacroError.notApplicableToType
        }
    }

    public static func expansion(
        of node: AttributeSyntax,
        attachedTo declaration: some DeclGroupSyntax,
        providingExtensionsOf type: some TypeSyntaxProtocol,
        conformingTo protocols: [TypeSyntax],
        in context: some MacroExpansionContext
    ) throws -> [ExtensionDeclSyntax] {
        let nonisolatedModifier = DeclModifierSyntax(name: .keyword(.nonisolated))

        let extensionDecl = ExtensionDeclSyntax(
            modifiers: DeclModifierListSyntax([nonisolatedModifier]),
            extendedType: type,
            inheritanceClause: InheritanceClauseSyntax(
                inheritedTypes: InheritedTypeListSyntax([
                    InheritedTypeSyntax(type: TypeSyntax(stringLiteral: "Generable"))
                ])
            ),
            memberBlock: MemberBlockSyntax(members: [])
        )
        return [extensionDecl]
    }

    // MARK: - Helpers

    /// Returns whether the attribute passes `representNilExplicitlyInGeneratedContent: true`.
    ///
    /// The macro reads the value when it expands the type,
    /// so the argument must be a Boolean literal.
    private static func extractRepresentNilExplicitly(from node: AttributeSyntax) throws -> Bool {
        guard let arguments = node.arguments?.as(LabeledExprListSyntax.self),
            let argument = arguments.first(where: { $0.label?.text == "representNilExplicitlyInGeneratedContent" })
        else {
            return false
        }
        guard let literal = argument.expression.as(BooleanLiteralExprSyntax.self) else {
            throw GenerableMacroError.nonLiteralRepresentNilExplicitly
        }
        return literal.literal.tokenKind == .keyword(.true)
    }

    /// Returns a statement that adds an optional property to `properties`.
    ///
    /// When `explicitNil` is `true`, a `nil` value becomes `null`;
    /// otherwise, the property is left out.
    private static func optionalPropertyConversion(
        propertyName propName: String,
        baseType: String,
        explicitNil: Bool
    ) -> String {
        let conversion: String
        if baseType == "String" {
            conversion = "GeneratedContent(value)"
        } else if baseType.hasPrefix("[") && baseType.hasSuffix("]") && !isDictionaryType(baseType) {
            conversion = "GeneratedContent(elements: value)"
        } else {
            conversion = "value.generatedContent"
        }
        if explicitNil {
            return """
                if let value = \(propName) {
                            properties["\(propName)"] = \(conversion)
                        } else {
                            properties["\(propName)"] = GeneratedContent(kind: .null)
                        }
                """
        }
        return """
            if let value = \(propName) {
                        properties["\(propName)"] = \(conversion)
                    }
            """
    }

    /// Returns the expression that the attribute passes for `description`, as written,
    /// or `nil` if there's none or it's a `nil` literal.
    private static func extractDescription(from node: AttributeSyntax) -> String? {
        guard let arguments = node.arguments?.as(LabeledExprListSyntax.self),
            let argument = arguments.first(where: { $0.label?.text == "description" }),
            !argument.expression.is(NilLiteralExprSyntax.self)
        else {
            return nil
        }
        return argument.expression.trimmedDescription
    }

    private static func extractGuidedProperties(from structDecl: StructDeclSyntax) -> [PropertyInfo] {
        var properties: [PropertyInfo] = []

        for member in structDecl.memberBlock.members {
            guard let varDecl = member.decl.as(VariableDeclSyntax.self),
                !varDecl.modifiers.contains(where: { $0.name.tokenKind == .keyword(.static) })
            else { continue }

            let isConstant = varDecl.bindingSpecifier.tokenKind == .keyword(.let)
            let guideInfo = extractGuideInfo(from: varDecl.attributes)
            var declarationProperties: [PropertyInfo] = []
            var nextType = "String"

            // Only bindings without a type annotation or an initializer use the next annotation.
            for binding in varDecl.bindings.reversed() {
                let annotatedType = binding.typeAnnotation?.type.trimmedDescription
                if let annotatedType {
                    nextType = annotatedType
                }
                guard let identifier = binding.pattern.as(IdentifierPatternSyntax.self),
                    !isConstant || binding.initializer == nil
                else { continue }

                if let accessorBlock = binding.accessorBlock {
                    guard case .accessors(let accessors) = accessorBlock.accessors,
                        accessors.allSatisfy({
                            $0.accessorSpecifier.tokenKind == .keyword(.willSet)
                                || $0.accessorSpecifier.tokenKind == .keyword(.didSet)
                        })
                    else { continue }
                }

                let propertyType = annotatedType ?? (binding.initializer == nil ? nextType : "String")
                declarationProperties.append(
                    PropertyInfo(
                        name: identifier.identifier.text,
                        type: propertyType,
                        guide: guideInfo
                    )
                )
            }
            properties.append(contentsOf: declarationProperties.reversed())
        }

        return properties
    }

    /// Collects the arguments of a property's `@Guide` attributes as written.
    ///
    /// As in Foundation Models, the macro doesn't interpret them:
    /// it can't resolve a type alias or a constant,
    /// so the compiler checks the guides against the property's type,
    /// and the schema gives them their meaning.
    private static func extractGuideInfo(from attributes: AttributeListSyntax) -> GuideInfo {
        var description: String?
        var guides: [String] = []

        for attribute in attributes {
            guard let attribute = attribute.as(AttributeSyntax.self),
                attribute.attributeName.as(IdentifierTypeSyntax.self)?.name.text == "Guide",
                let arguments = attribute.arguments?.as(LabeledExprListSyntax.self)
            else { continue }

            description = extractDescription(from: attribute) ?? description
            guides += arguments.filter { $0.label == nil }.map(\.expression.trimmedDescription)
        }

        return GuideInfo(description: description, guides: guides)
    }

    private static func topLevelColonIndex(in text: String) -> String.Index? {
        var totalDepth = 0

        for index in text.indices {
            switch text[index] {
            case "[":
                totalDepth += 1
            case "]":
                totalDepth -= 1
            case "<":
                totalDepth += 1
            case ">":
                totalDepth -= 1
            case "(":
                totalDepth += 1
            case ")":
                totalDepth -= 1
            case ":" where totalDepth == 0:
                return index
            default:
                break
            }

            if totalDepth < 0 {
                return nil
            }
        }

        return nil
    }

    private static func extractDictionaryTypes(_ type: String) -> (key: String, value: String)? {
        let trimmed = type.trimmingCharacters(in: .whitespacesAndNewlines)

        guard trimmed.hasPrefix("[") && trimmed.hasSuffix("]") else {
            return nil
        }

        let inner = String(trimmed.dropFirst().dropLast())
        guard let colonIndex = topLevelColonIndex(in: inner) else {
            return nil
        }

        let key = inner[..<colonIndex].trimmingCharacters(in: .whitespacesAndNewlines)
        let value = inner[inner.index(after: colonIndex)...]
            .trimmingCharacters(in: .whitespacesAndNewlines)

        guard !key.isEmpty && !value.isEmpty else {
            return nil
        }

        return (key: key, value: value)
    }

    private static func isDictionaryType(_ type: String) -> Bool {
        extractDictionaryTypes(type) != nil
    }

    private static func baseTypeName(_ type: String) -> String {
        let trimmed = type.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.hasSuffix("?") {
            return String(trimmed.dropLast()).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return trimmed
    }

    private static func arrayElementType(from type: String) -> String? {
        let trimmed = type.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.hasPrefix("[") && trimmed.hasSuffix("]") {
            let inner = String(trimmed.dropFirst().dropLast())
            guard topLevelColonIndex(in: inner) == nil else {
                return nil
            }
            return inner.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        if trimmed.hasPrefix("Array<") && trimmed.hasSuffix(">") {
            return String(trimmed.dropFirst("Array<".count).dropLast())
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return nil
    }

    private static let primitiveTypes: Set<String> = [
        "String",
        "Int",
        "Double",
        "Float",
        "Bool",
        "Decimal",
    ]

    private static func partiallyGeneratedTypeName(for type: String) -> String {
        partiallyGeneratedTypeName(for: type, preserveOptional: false)
    }

    private static func partiallyGeneratedTypeName(for type: String, preserveOptional: Bool) -> String {
        let trimmed = type.trimmingCharacters(in: .whitespacesAndNewlines)
        if preserveOptional {
            var normalized = trimmed
            var optionalCount = 0
            while normalized.hasSuffix("?") {
                normalized = String(normalized.dropLast())
                optionalCount += 1
            }
            if optionalCount > 1 {
                return "\(partiallyGeneratedTypeName(for: normalized, preserveOptional: false))?"
            }
            if optionalCount == 1 {
                return "\(partiallyGeneratedTypeName(for: normalized, preserveOptional: true))?"
            }
        }

        let baseType = baseTypeName(trimmed)
        if primitiveTypes.contains(baseType) || isDictionaryType(baseType) {
            return baseType
        }
        if let elementType = arrayElementType(from: baseType) {
            let elementPartial = partiallyGeneratedTypeName(for: elementType, preserveOptional: true)
            return "[\(elementPartial)]"
        }
        return "\(baseType).PartiallyGenerated"
    }

    private static func generateMemberwiseInit(properties: [PropertyInfo], explicitNil: Bool) -> DeclSyntax {
        if properties.isEmpty {
            return DeclSyntax(
                stringLiteral: """
                    nonisolated public init() {}
                    """
            )
        }

        let parameters = properties.map { prop in
            "\(prop.name): \(prop.type)"
        }.joined(separator: ", ")

        let assignments = properties.map { prop in
            "self.\(prop.name) = \(prop.name)"
        }.joined(separator: "\n        ")

        return DeclSyntax(
            stringLiteral: """
                nonisolated public init(\(parameters)) {
                    \(assignments)
                }
                """
        )
    }

    private static func generateInitFromGeneratedContent(
        structName: String,
        properties: [PropertyInfo]
    ) -> DeclSyntax {
        let propertyExtractions = properties.map { prop in
            generatePropertyExtraction(propertyName: prop.name, propertyType: prop.type)
        }.joined(separator: "\n            ")

        if properties.isEmpty {
            return DeclSyntax(
                stringLiteral: """
                    nonisolated public init(_ generatedContent: GeneratedContent) throws {
                        guard case .structure = generatedContent.kind else {
                            throw DecodingError.typeMismatch(
                                \(structName).self,
                                DecodingError.Context(codingPath: [], debugDescription: "Expected structure for \(structName)")
                            )
                        }
                    }
                    """
            )
        } else {
            return DeclSyntax(
                stringLiteral: """
                    nonisolated public init(_ generatedContent: GeneratedContent) throws {
                        guard case .structure = generatedContent.kind else {
                            throw DecodingError.typeMismatch(
                                \(structName).self,
                                DecodingError.Context(codingPath: [], debugDescription: "Expected structure for \(structName)")
                            )
                        }

                        \(propertyExtractions)
                    }
                    """
            )
        }
    }

    private static func generatePartialPropertyExtraction(
        propertyName: String,
        propertyType: String
    ) -> String {
        let baseType = baseTypeName(propertyType)

        switch baseType {
        case "String":
            return "self.\(propertyName) = try? properties[\"\(propertyName)\"]?.value(String.self)"
        case "Int":
            return "self.\(propertyName) = try? properties[\"\(propertyName)\"]?.value(Int.self)"
        case "Double":
            return "self.\(propertyName) = try? properties[\"\(propertyName)\"]?.value(Double.self)"
        case "Float":
            return "self.\(propertyName) = try? properties[\"\(propertyName)\"]?.value(Float.self)"
        case "Bool":
            return "self.\(propertyName) = try? properties[\"\(propertyName)\"]?.value(Bool.self)"
        default:
            if isDictionaryType(baseType) {
                return """
                    if let value = properties[\"\(propertyName)\"] {
                        self.\(propertyName) = try? \(baseType)(value)
                    } else {
                        self.\(propertyName) = nil
                    }
                    """
            } else if let elementType = arrayElementType(from: baseType) {
                let elementPartial = partiallyGeneratedTypeName(for: elementType, preserveOptional: true)
                let arrayPartial = "[\(elementPartial)]"
                return """
                    if let value = properties[\"\(propertyName)\"] {
                        self.\(propertyName) = try? \(arrayPartial)(value)
                    } else {
                        self.\(propertyName) = nil
                    }
                    """
            } else {
                let partialType = partiallyGeneratedTypeName(for: baseType)
                return """
                    if let value = properties[\"\(propertyName)\"] {
                        self.\(propertyName) = try? \(partialType)(value)
                    } else {
                        self.\(propertyName) = nil
                    }
                    """
            }
        }
    }

    /// Reads a property as Foundation Models does: a required property that's missing throws,
    /// and an optional one that's missing or `null` is `nil`.
    private static func generatePropertyExtraction(propertyName: String, propertyType: String)
        -> String
    {
        if propertyType.hasSuffix("?") {
            let baseType = String(propertyType.dropLast())
            return """
                self.\(propertyName) = try generatedContent.value(\(baseType)?.self, forProperty: "\(propertyName)")
                """
        }
        return """
            self.\(propertyName) = try generatedContent.value(\(propertyType).self, forProperty: "\(propertyName)")
            """
    }

    private static func generateGeneratedContentProperty(
        structName: String,
        description: String?,
        properties: [PropertyInfo],
        explicitNil: Bool
    ) -> DeclSyntax {
        let propertyConversions = properties.map { prop in
            let propName = prop.name
            let propType = prop.type

            if propType.hasSuffix("?") {
                return optionalPropertyConversion(
                    propertyName: propName,
                    baseType: String(propType.dropLast()),
                    explicitNil: explicitNil
                )
            } else if isDictionaryType(propType) {
                return "properties[\"\(propName)\"] = \(propName).generatedContent"
            } else if propType.hasPrefix("[") && propType.hasSuffix("]") {
                return "properties[\"\(propName)\"] = GeneratedContent(elements: \(propName))"
            } else {
                switch propType {
                case "String":
                    return "properties[\"\(propName)\"] = GeneratedContent(\(propName))"
                case "Int", "Double", "Float", "Bool", "Decimal":
                    return "properties[\"\(propName)\"] = \(propName).generatedContent"
                default:
                    return "properties[\"\(propName)\"] = \(propName).generatedContent"
                }
            }
        }.joined(separator: "\n            ")

        let orderedKeys = properties.map { "\"\($0.name)\"" }.joined(separator: ", ")

        if properties.isEmpty {
            return DeclSyntax(
                stringLiteral: """
                    nonisolated public var generatedContent: GeneratedContent {
                        let properties: [String: GeneratedContent] = [:]

                        return GeneratedContent(
                            kind: .structure(
                                properties: properties,
                                orderedKeys: []
                            )
                        )
                    }
                    """
            )
        } else {
            return DeclSyntax(
                stringLiteral: """
                    nonisolated public var generatedContent: GeneratedContent {
                        var properties: [String: GeneratedContent] = [:]
                        \(propertyConversions)

                        return GeneratedContent(
                            kind: .structure(
                                properties: properties,
                                orderedKeys: [\(orderedKeys)].filter { properties[$0] != nil }
                            )
                        )
                    }
                    """
            )
        }
    }

    private static func generateGenerationSchemaProperty(
        structName: String,
        description: String?,
        properties: [PropertyInfo],
        explicitNil: Bool
    ) -> DeclSyntax {
        let propertySchemas = properties.map { prop in
            """
            GenerationSchema.Property(
                            name: "\(prop.name)",
                            description: \(prop.guide.description ?? "nil"),
                            type: \(prop.type).self,
                            guides: [\(prop.guide.guides.joined(separator: ", "))]
                        )
            """
        }.joined(separator: ",\n            ")

        return DeclSyntax(
            stringLiteral: """
                nonisolated public static var generationSchema: GenerationSchema {
                    return GenerationSchema(
                        type: Self.self,
                        description: \(description ?? "\"Generated \(structName)\""),\(explicitNil ? "\n            representNilExplicitlyInGeneratedContent: true," : "")
                        properties: [\(properties.isEmpty ? "" : "\n            \(propertySchemas)\n        ")]
                    )
                }
                """
        )
    }

    private static func generateAsPartiallyGeneratedMethod(structName: String) -> DeclSyntax {
        return DeclSyntax(
            stringLiteral: """
                nonisolated public func asPartiallyGenerated() -> PartiallyGenerated {
                    return try! PartiallyGenerated(generatedContent)
                }
                """
        )
    }

    private static func generateAsPartiallyGeneratedMethodForEnum(enumName: String) -> DeclSyntax {
        return DeclSyntax(
            stringLiteral: """
                nonisolated public func asPartiallyGenerated() -> \(enumName) {
                    return self
                }
                """
        )
    }

    private static func generatePartiallyGeneratedStruct(
        structName: String,
        properties: [PropertyInfo]
    ) -> DeclSyntax {
        let optionalProperties = properties.map { prop in
            let partialType = partiallyGeneratedTypeName(for: prop.type)
            return "public let \(prop.name): \(partialType)?"
        }.joined(separator: "\n        ")

        let propertyExtractions = properties.map { prop in
            generatePartialPropertyExtraction(propertyName: prop.name, propertyType: prop.type)
        }.joined(separator: "\n            ")

        return DeclSyntax(
            stringLiteral: """
                public struct PartiallyGenerated: Identifiable, Sendable, ConvertibleFromGeneratedContent {
                    public var id: GenerationID

                    \(optionalProperties)

                    private let rawContent: GeneratedContent

                    public init(_ generatedContent: GeneratedContent) throws {
                        self.id = generatedContent.id ?? GenerationID()
                        self.rawContent = generatedContent

                        if \(properties.isEmpty ? "case .structure = generatedContent.kind" : "case .structure(let properties, _) = generatedContent.kind") {
                            \(propertyExtractions)
                        } else {
                            \(properties.map { "self.\($0.name) = nil" }.joined(separator: "\n                    "))
                        }
                    }

                    public var generatedContent: GeneratedContent {
                        return rawContent
                    }
                }
                """
        )
    }

    private static func generateInstructionsRepresentationProperty() -> DeclSyntax {
        return DeclSyntax(
            stringLiteral: """
                nonisolated public var instructionsRepresentation: Instructions {
                    return Instructions(self.generatedContent.jsonString)
                }
                """
        )
    }

    private static func generatePromptRepresentationProperty() -> DeclSyntax {
        return DeclSyntax(
            stringLiteral: """
                nonisolated public var promptRepresentation: Prompt {
                    return Prompt(self.generatedContent.jsonString)
                }
                """
        )
    }

    private static func extractEnumCases(from enumDecl: EnumDeclSyntax) -> [EnumCaseInfo] {
        var cases: [EnumCaseInfo] = []

        for member in enumDecl.memberBlock.members {
            if let caseDecl = member.decl.as(EnumCaseDeclSyntax.self) {
                for element in caseDecl.elements {
                    let caseName = element.name.text
                    var associatedValues: [(label: String?, type: String)] = []

                    if let parameterClause = element.parameterClause {
                        for parameter in parameterClause.parameters {
                            let label = parameter.firstName?.text
                            let type = parameter.type.trimmedDescription
                            associatedValues.append((label: label, type: type))
                        }
                    }

                    let guideDescription: String? = nil

                    cases.append(
                        EnumCaseInfo(
                            name: caseName,
                            associatedValues: associatedValues,
                            guideDescription: guideDescription
                        )
                    )
                }
            }
        }

        return cases
    }

    private static func generateEnumInitFromGeneratedContent(
        enumName: String,
        cases: [EnumCaseInfo]
    ) -> DeclSyntax {
        let hasAnyAssociatedValues = cases.contains { $0.hasAssociatedValues }

        if hasAnyAssociatedValues {
            // Each case is an object whose `type` names it, with a property for each value,
            // as Foundation Models generates it.
            let switchCases = cases.map { enumCase in
                let arguments = enumCase.payload.map { value in
                    let read = "try generatedContent.value(\(value.type).self, forProperty: \"\(value.property)\")"
                    return value.label.map { "\($0): \(read)" } ?? read
                }
                let construction =
                    arguments.isEmpty ? ".\(enumCase.name)" : ".\(enumCase.name)(\(arguments.joined(separator: ", ")))"
                return """
                    case "\(enumCase.name)":
                        self = \(construction)
                    """
            }.joined(separator: "\n                ")

            return DeclSyntax(
                stringLiteral: """
                    nonisolated public init(_ generatedContent: GeneratedContent) throws {
                        let type = try generatedContent.value(String.self, forProperty: "type")
                        switch type {
                        \(switchCases)
                        default:
                            throw DecodingError.dataCorrupted(
                                DecodingError.Context(codingPath: [], debugDescription: "Invalid enum case '\\(type)' for \(enumName). Valid cases: [\(cases.map { $0.name }.joined(separator: ", "))]")
                            )
                        }
                    }
                    """
            )
        } else {
            let switchCases = cases.map { enumCase in
                "case \"\(enumCase.name)\": self = .\(enumCase.name)"
            }.joined(separator: "\n            ")

            return DeclSyntax(
                stringLiteral: """
                    nonisolated public init(_ generatedContent: GeneratedContent) throws {
                        guard case .string(let value) = generatedContent.kind else {
                            throw DecodingError.typeMismatch(
                                \(enumName).self,
                                DecodingError.Context(codingPath: [], debugDescription: "Expected string for enum \(enumName)")
                            )
                        }
                        let trimmedValue = value.trimmingCharacters(in: .whitespacesAndNewlines)

                        switch trimmedValue {
                        \(switchCases)
                        default:
                            throw DecodingError.dataCorrupted(
                                DecodingError.Context(codingPath: [], debugDescription: "Invalid enum case '\\(trimmedValue)' for \(enumName). Valid cases: [\(cases.map { $0.name }.joined(separator: ", "))]")
                            )
                        }
                    }
                    """
            )
        }
    }

    private static func generateEnumGeneratedContentProperty(
        enumName: String,
        description: String?,
        cases: [EnumCaseInfo]
    ) -> DeclSyntax {
        let hasAnyAssociatedValues = cases.contains { $0.hasAssociatedValues }

        if hasAnyAssociatedValues {
            let switchCases = cases.map { enumCase in
                let payload = enumCase.payload
                let bindings = payload.indices.map { "let value\($0)" }.joined(separator: ", ")
                let pattern = payload.isEmpty ? ".\(enumCase.name)" : ".\(enumCase.name)(\(bindings))"
                // Like Foundation Models, write an optional value that's nil as null,
                // whatever the spelling of its type.
                let assignments = payload.enumerated().map { index, value in
                    "properties[\"\(value.property)\"] = value\(index).generatedContent"
                }.joined(separator: "\n            ")
                let keys = (["type"] + payload.map(\.property)).map { "\"\($0)\"" }.joined(separator: ", ")
                return """
                    case \(pattern):
                        \(payload.isEmpty ? "let" : "var") properties: [String: GeneratedContent] = ["type": GeneratedContent("\(enumCase.name)")]
                        \(assignments)
                        return GeneratedContent(kind: .structure(properties: properties, orderedKeys: [\(keys)]))
                    """
            }.joined(separator: "\n            ")

            return DeclSyntax(
                stringLiteral: """
                    nonisolated public var generatedContent: GeneratedContent {
                        switch self {
                        \(switchCases)
                        }
                    }
                    """
            )
        } else {
            let switchCases = cases.map { enumCase in
                "case .\(enumCase.name): return GeneratedContent(\"\(enumCase.name)\")"
            }.joined(separator: "\n            ")

            return DeclSyntax(
                stringLiteral: """
                    nonisolated public var generatedContent: GeneratedContent {
                        switch self {
                        \(switchCases)
                        }
                    }
                    """
            )
        }
    }

    private static func generateEnumFromGeneratedContentMethod(enumName: String) -> DeclSyntax {
        return DeclSyntax(
            stringLiteral: """
                public static func from(generatedContent: GeneratedContent) throws -> \(enumName) {
                    return try \(enumName)(generatedContent)
                }
                """
        )
    }

    private static func generateEnumGenerationSchemaProperty(
        enumName: String,
        description: String?,
        cases: [EnumCaseInfo]
    ) -> DeclSyntax {
        let hasAnyAssociatedValues = cases.contains { $0.hasAssociatedValues }

        if hasAnyAssociatedValues {
            let caseSchemas = cases.map { enumCase in
                let properties = enumCase.payload.map { value in
                    "GenerationSchema.Property(name: \"\(value.property)\", type: \(value.type).self)"
                }.joined(separator: ", ")
                return "(name: \"\(enumCase.name)\", properties: [\(properties)])"
            }.joined(separator: ",\n                    ")

            return DeclSyntax(
                stringLiteral: """
                    nonisolated public static var generationSchema: GenerationSchema {
                        return GenerationSchema(
                            type: Self.self,
                            description: \(description ?? "\"Generated \(enumName)\""),
                            cases: [
                                \(caseSchemas)
                            ]
                        )
                    }
                    """
            )
        } else {
            let caseNames = cases.map { "\"\($0.name)\"" }.joined(separator: ", ")

            return DeclSyntax(
                stringLiteral: """
                    nonisolated public static var generationSchema: GenerationSchema {
                        return GenerationSchema(
                            type: Self.self,
                            description: \(description ?? "\"Generated \(enumName)\""),
                            anyOf: [\(caseNames)]
                        )
                    }
                    """
            )
        }
    }
}

// MARK: - Error

public enum GenerableMacroError: Error, CustomStringConvertible {
    case notApplicableToType
    case invalidSyntax
    case missingRequiredParameter
    case nonLiteralRepresentNilExplicitly

    public var description: String {
        switch self {
        case .notApplicableToType:
            return "@Generable can only be applied to structs, actors, or enumerations"
        case .invalidSyntax:
            return "Invalid macro syntax"
        case .missingRequiredParameter:
            return "Missing required parameter"
        case .nonLiteralRepresentNilExplicitly:
            return "representNilExplicitlyInGeneratedContent must be a Boolean literal (true or false)"
        }
    }
}

// MARK: -

private struct EnumCaseInfo {
    let name: String
    let associatedValues: [(label: String?, type: String)]
    let guideDescription: String?

    var hasAssociatedValues: Bool {
        !associatedValues.isEmpty
    }

    /// Each value with the property it's generated as: its label, or `value`, `value1` and so on
    /// for an unlabeled one, as Foundation Models names them.
    ///
    /// The generated code doesn't depend on whether a value's type is optional:
    /// overload resolution makes an optional value's property optional in the schema,
    /// and reads a missing or `null` property as `nil`.
    /// That covers a spelling the macro can't resolve, like a type alias.
    var payload: [(label: String?, property: String, type: String)] {
        associatedValues.enumerated().map { index, value in
            (value.label, value.label ?? (index == 0 ? "value" : "value\(index)"), value.type)
        }
    }
}

/// The arguments of a property's `@Guide` attributes, as source text.
private struct GuideInfo {
    let description: String?
    let guides: [String]
}

private struct PropertyInfo {
    let name: String
    let type: String
    let guide: GuideInfo
}
