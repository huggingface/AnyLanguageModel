import Foundation
import Testing

@testable import AnyLanguageModel

/// Requests that are too long for the model.
@Suite("Context size errors")
struct ContextSizeErrorTests {
    // MARK: - Local models

    @Test func localModelsGiveTheTokenCounts() throws {
        try requireRoomForResponse(promptTokenCount: 127, contextSize: 128)
        for count in [128, 130] {
            let error = try #require(throws: LanguageModelSession.GenerationError.self) {
                try requireRoomForResponse(promptTokenCount: count, contextSize: 128)
            }
            guard case .exceededContextWindowSize(let context) = error else {
                Issue.record("Unexpected error: \(error)")
                return
            }
            #expect(context.debugDescription == "The prompt has \(count) tokens, and the model's context holds 128.")
        }
    }
}
