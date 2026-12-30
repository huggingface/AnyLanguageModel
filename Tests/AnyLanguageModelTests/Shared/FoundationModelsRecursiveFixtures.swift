// Foundation Models' own generable types that contain themselves,
// declared like the types in `RecursiveFixtures.swift`.
// This file doesn't import AnyLanguageModel,
// whose macro expansions would make names like `GeneratedContent` ambiguous.

#if canImport(FoundationModels) && !os(tvOS)
    import FoundationModels

    /// A type whose schema is written by hand, as `@Generable` writes it.
    ///
    /// The macro's code for a property that's an array is ambiguous in a module
    /// that also has the extensions of `Array` in AnyLanguageModel.
    @available(macOS 26.0, iOS 26.0, watchOS 27.0, visionOS 26.0, *)
    protocol FoundationModelsSchemaOnly: FoundationModels.Generable {}

    @available(macOS 26.0, iOS 26.0, watchOS 27.0, visionOS 26.0, *)
    extension FoundationModelsSchemaOnly {
        init(_ content: FoundationModels.GeneratedContent) throws { fatalError("Only the schema is used") }
        var generatedContent: FoundationModels.GeneratedContent { fatalError("Only the schema is used") }
    }

    @available(macOS 26.0, iOS 26.0, watchOS 27.0, visionOS 26.0, *)
    enum FoundationModelsRecursive {
        struct Tree: FoundationModelsSchemaOnly {
            static var generationSchema: FoundationModels.GenerationSchema {
                .init(
                    type: Self.self,
                    description: "A part of a tree",
                    properties: [
                        .init(name: "name", description: "One word", type: String.self),
                        .init(
                            name: "children",
                            description: "The parts below this one",
                            type: [Tree].self,
                            guides: [.maximumCount(3)]
                        ),
                    ]
                )
            }
        }

        struct Person: FoundationModelsSchemaOnly {
            static var generationSchema: FoundationModels.GenerationSchema {
                .init(
                    type: Self.self,
                    description: "A person",
                    properties: [
                        .init(name: "name", type: String.self),
                        .init(name: "teams", type: [Team]?.self),
                    ]
                )
            }
        }

        struct Team: FoundationModelsSchemaOnly {
            static var generationSchema: FoundationModels.GenerationSchema {
                .init(
                    type: Self.self,
                    description: "A team",
                    properties: [
                        .init(name: "members", type: [Person].self),
                        .init(name: "partners", type: [Team].self),
                    ]
                )
            }
        }

        // Like the enumerations in `FoundationModelsEnums`, this one needs the macro of Swift 6.4.
        #if compiler(>=6.4)
            @Generable(description: "A calculation")
            indirect enum Expression {
                case number(Int)
                case negative(Expression)
                case sum(Expression, Expression)
            }
        #endif
    }
#endif
