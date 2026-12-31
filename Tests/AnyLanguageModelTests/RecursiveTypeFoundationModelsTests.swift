import Foundation
import Testing

@testable import AnyLanguageModel

#if canImport(FoundationModels) && !os(tvOS)
    import FoundationModels

    private let isFoundationModels27Available: Bool = {
        if #available(macOS 27.0, iOS 27.0, watchOS 27.0, visionOS 27.0, *) { return true }
        return false
    }()

    private let isFoundationModelsAvailable: Bool = {
        if #available(macOS 26.0, iOS 26.0, watchOS 27.0, visionOS 26.0, *) { return true }
        return false
    }()

    @Suite("Schemas of types that contain themselves in Foundation Models")
    struct RecursiveTypeFoundationModelsTests {
        /// The part of a JSON Schema that says which values are valid, with each reference to the root written as `#`.
        private struct Outline: Equatable {
            var root: NSDictionary
            var definitions: [String: NSDictionary]
        }

        private func encoded(_ schema: some Encodable) throws -> [String: Any] {
            try #require(JSONSerialization.jsonObject(with: JSONEncoder().encode(schema)) as? [String: Any])
        }

        /// Foundation Models writes the root in place and refers to it as `#`,
        /// names a definition without the enclosing types,
        /// and adds titles, an order, and descriptions of unions.
        private func outline(_ schema: [String: Any]) throws -> Outline {
            var schema = schema
            var definitions = schema.removeValue(forKey: "$defs") as? [String: [String: Any]] ?? [:]
            var rootName: String?
            if let reference = schema["$ref"] as? String {
                let name = String(reference.dropFirst("#/$defs/".count))
                rootName = name
                schema = try #require(definitions[name])
                definitions[name] = nil
            }

            func simplified(_ value: Any) -> Any {
                if let array = value as? [Any] { return array.map(simplified) }
                guard var object = value as? [String: Any] else { return value }
                if let reference = object["$ref"] as? String {
                    let name = String(reference.dropFirst("#/$defs/".count))
                    return ["$ref": reference == "#" || name == rootName ? "#" : shortName(name)]
                }
                for key in ["title", "x-order"] where !(object[key] is [String: Any]) { object[key] = nil }
                if object["anyOf"] != nil { object["description"] = nil }
                if let constant = object.removeValue(forKey: "const") { object["enum"] = [constant] }
                if object["enum"] != nil { object["type"] = nil }
                if let required = object["required"] as? [String] { object["required"] = required.sorted() }
                return object.mapValues(simplified)
            }
            func shortName(_ name: String) -> String { String(name.split(separator: ".").last ?? "") }
            func dictionary(_ value: [String: Any]) throws -> NSDictionary {
                try #require(simplified(value) as? NSDictionary)
            }

            return Outline(
                root: try dictionary(schema),
                definitions: try Dictionary(
                    uniqueKeysWithValues: definitions.map { (shortName($0.key), try dictionary($0.value)) }
                )
            )
        }

        @available(macOS 27.0, iOS 27.0, watchOS 27.0, visionOS 27.0, *)
        @Test(.enabled(if: isFoundationModels27Available)) func theSchemasHaveTheSameStructure() throws {
            typealias Native = FoundationModelsRecursive
            var pairs: [(AnyLanguageModel.GenerationSchema, FoundationModels.GenerationSchema)] = [
                (Recursive.Tree.generationSchema, Native.Tree.generationSchema),
                ([Recursive.Tree].generationSchema, [Native.Tree].generationSchema),
                (Recursive.Person.generationSchema, Native.Person.generationSchema),
                (Recursive.Team.generationSchema, Native.Team.generationSchema),
            ]
            #if compiler(>=6.4)
                pairs.append((Recursive.Expression.generationSchema, Native.Expression.generationSchema))
            #endif
            for (schema, native) in pairs {
                #expect(try outline(encoded(schema)) == outline(encoded(native)))
            }
        }

        /// This package reads the schema that Foundation Models encodes.
        @available(macOS 27.0, iOS 27.0, watchOS 27.0, visionOS 27.0, *)
        @Test(.enabled(if: isFoundationModels27Available)) func theNativeSchemaCanBeDecoded() throws {
            let data = try JSONEncoder().encode(FoundationModelsRecursive.Tree.generationSchema)
            let decoded = try JSONDecoder().decode(AnyLanguageModel.GenerationSchema.self, from: data)
            #expect(try outline(encoded(decoded)) == outline(encoded(Recursive.Tree.generationSchema)))
        }

        @available(macOS 26.0, iOS 26.0, watchOS 27.0, visionOS 26.0, *)
        @Test(.enabled(if: isFoundationModelsAvailable)) func theSchemasConvert() throws {
            for schema in [
                Recursive.Tree.generationSchema, [Recursive.Tree].generationSchema, Recursive.Person.generationSchema,
                Recursive.Team.generationSchema, Recursive.Expression.generationSchema,
                Recursive.Folder.generationSchema,
            ] {
                let converted = try encoded(FoundationModels.GenerationSchema(schema))
                #expect(converted["$defs"] != nil)
            }
        }
    }
#endif
