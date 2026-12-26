#if canImport(FoundationModels) && compiler(>=6.4) && !os(tvOS)
    import Foundation
    import FoundationModels

    @testable import AnyLanguageModel

    /// A Foundation Models model that answers each request with its next step.
    @available(macOS 27.0, iOS 27.0, visionOS 27.0, watchOS 27.0, *)
    final class ScriptedFoundationModel: FoundationModels.LanguageModel {
        enum Step: Sendable {
            case text(String)
            case toolCall(name: String, arguments: String)
            case failure(any Error)
        }

        private let steps: [Step]
        private let count = Locked(0)
        private let id = UUID()

        init(_ steps: [Step]) { self.steps = steps }

        /// The number of requests that the model received.
        var requestCount: Int { count.withLock { $0 } }

        var capabilities: LanguageModelCapabilities { .init([.toolCalling, .guidedGeneration]) }
        var executorConfiguration: UUID { id }

        private func nextStep() -> Step {
            steps[
                min(
                    count.withLock { count in
                        defer { count += 1 }; return count
                    },
                    steps.count - 1
                )
            ]
        }

        struct Executor: LanguageModelExecutor {
            init(configuration: UUID) {}

            nonisolated(nonsending) func respond(
                to request: LanguageModelExecutorGenerationRequest,
                model: ScriptedFoundationModel,
                streamingInto channel: LanguageModelExecutorGenerationChannel
            ) async throws {
                switch model.nextStep() {
                case .text(let text):
                    await channel.send(.response(action: .appendText(text, tokenCount: 1)))
                case .toolCall(let name, let arguments):
                    await channel.send(
                        .toolCalls(
                            action: .toolCall(
                                id: UUID().uuidString,
                                name: name,
                                action: .appendArguments(arguments, tokenCount: 1)
                            )
                        )
                    )
                case .failure(let error):
                    throw error
                }
            }
        }
    }
#endif
