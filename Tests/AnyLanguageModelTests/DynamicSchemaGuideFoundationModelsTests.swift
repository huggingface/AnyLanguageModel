import Foundation
import Testing

@testable import AnyLanguageModel

#if canImport(FoundationModels) && (!os(tvOS) || compiler(<6.4))
    import FoundationModels

    private let isFoundationModelsAvailable: Bool = {
        if #available(macOS 26.0, iOS 26.0, watchOS 27.0, tvOS 26.0, visionOS 26.0, *) {
            return true
        }
        return false
    }()

    @Suite("Guides in dynamic schemas in Foundation Models", .enabled(if: isFoundationModelsAvailable))
    struct DynamicSchemaGuideFoundationModelsTests {
        /// Checks that a dynamic schema, converted for the system model,
        /// encodes as Foundation Models' own schema with the same guides does.
        @available(macOS 26.0, iOS 26.0, watchOS 27.0, tvOS 26.0, visionOS 26.0, *)
        private func expectSameEncoding(
            _ schema: AnyLanguageModel.DynamicGenerationSchema,
            _ native: FoundationModels.DynamicGenerationSchema,
            sourceLocation: SourceLocation = #_sourceLocation
        ) throws {
            func encode(_ schema: FoundationModels.GenerationSchema) throws -> NSDictionary {
                let object = try JSONSerialization.jsonObject(with: JSONEncoder().encode(schema))
                return try #require(object as? NSDictionary)
            }
            let converted = try FoundationModels.GenerationSchema(
                AnyLanguageModel.GenerationSchema(root: schema, dependencies: [])
            )
            let expected = try FoundationModels.GenerationSchema(root: native, dependencies: [])
            #expect(try encode(converted) == encode(expected), sourceLocation: sourceLocation)
        }

        @available(macOS 26.0, iOS 26.0, watchOS 27.0, tvOS 26.0, visionOS 26.0, *)
        @Test func numberGuidesMatch() throws {
            try expectSameEncoding(
                .init(type: Int.self, guides: [.range(1 ... 5)]),
                .init(type: Int.self, guides: [.range(1 ... 5)])
            )
            try expectSameEncoding(
                .init(type: Int.self, guides: [.range(1 ... 5), .range(3 ... 9), .maximum(7)]),
                .init(type: Int.self, guides: [.range(1 ... 5), .range(3 ... 9), .maximum(7)])
            )
            try expectSameEncoding(
                .init(type: Double.self, guides: [.minimum(3), .minimum(1)]),
                .init(type: Double.self, guides: [.minimum(3), .minimum(1)])
            )
            try expectSameEncoding(
                .init(type: Float.self, guides: [.range(0.5 ... 2)]),
                .init(type: Float.self, guides: [.range(0.5 ... 2)])
            )
            try expectSameEncoding(
                .init(type: Decimal.self, guides: [.maximum(5)]),
                .init(type: Decimal.self, guides: [.maximum(5)])
            )
        }

        @available(macOS 26.0, iOS 26.0, watchOS 27.0, tvOS 26.0, visionOS 26.0, *)
        @Test func arrayGuidesMatch() throws {
            try expectSameEncoding(
                .init(type: [Int].self, guides: [.count(2 ... 4), .minimumCount(3)]),
                .init(type: [Int].self, guides: [.count(2 ... 4), .minimumCount(3)])
            )
            try expectSameEncoding(
                .init(type: [Int].self, guides: [.element(.range(1 ... 9)), .element(.maximum(5))]),
                .init(type: [Int].self, guides: [.element(.range(1 ... 9)), .element(.maximum(5))])
            )
            try expectSameEncoding(
                .init(type: [String].self, guides: [.count(2), .element(.constant("a")), .element(.anyOf(["b"]))]),
                .init(type: [String].self, guides: [.count(2), .element(.constant("a")), .element(.anyOf(["b"]))])
            )
            try expectSameEncoding(
                .init(type: [[Int]].self, guides: [.element(.count(2)), .element(.element(.minimum(1)))]),
                .init(type: [[Int]].self, guides: [.element(.count(2)), .element(.element(.minimum(1)))])
            )
        }

        @available(macOS 26.0, iOS 26.0, watchOS 27.0, tvOS 26.0, visionOS 26.0, *)
        @Test func boundsThatAreNotFiniteAreConverted() throws {
            try expectSameEncoding(
                .init(type: Double.self, guides: [.range(0 ... .infinity)]),
                .init(type: Double.self, guides: [.minimum(0)])
            )
        }
    }
#endif
