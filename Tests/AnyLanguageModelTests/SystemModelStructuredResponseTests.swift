import Foundation
import Testing

@testable import AnyLanguageModel

#if canImport(FoundationModels) && compiler(>=6.4) && !os(tvOS)
    /// Structured responses through Foundation Models, from a scripted model.
    @Suite("Foundation Models structured responses")
    struct SystemModelStructuredResponseTests {
        @Generable
        struct Item: Equatable {
            var name: String
            var count: Int
        }

        private struct FirstFailure: Error {}
        private struct ToolFailure: Error {}

        struct FailingTool: Tool {
            let calls = Locked(0)
            let name = "charge"
            let description = "Charges a card"

            @Generable
            struct Arguments {
                var amount: Int
            }

            func call(arguments: Arguments) async throws -> String {
                calls.withLock { $0 += 1 }
                throw ToolFailure()
            }
        }

        @available(macOS 27.0, iOS 27.0, visionOS 27.0, watchOS 27.0, *)
        private static func session(
            _ steps: [ScriptedFoundationModel.Step],
            tools: [any Tool] = []
        ) -> (session: LanguageModelSession, model: ScriptedFoundationModel) {
            let model = ScriptedFoundationModel(steps)
            return (.init(model: FoundationLanguageModel(model), tools: tools), model)
        }

        @Test(arguments: [false, true])
        func anEmptyArrayStaysEmpty(streaming: Bool) async throws {
            guard #available(macOS 27.0, iOS 27.0, visionOS 27.0, watchOS 27.0, *) else { return }
            let (session, _) = Self.session([.text("[]")])
            let content =
                try await streaming
                ? session.streamResponse(to: "Items?", generating: [Item].self).collect().content
                : session.respond(to: "Items?", generating: [Item].self).content
            #expect(content == [])
        }

        @Test(arguments: [false, true])
        func contentThatDoesntDecodeThrows(streaming: Bool) async throws {
            guard #available(macOS 27.0, iOS 27.0, visionOS 27.0, watchOS 27.0, *) else { return }
            let (session, _) = Self.session([.text(#""not a list""#)])
            await #expect(throws: (any Error).self) {
                let content =
                    try await streaming
                    ? session.streamResponse(to: "Items?", generating: [Item].self).collect().content
                    : session.respond(to: "Items?", generating: [Item].self).content
                Issue.record("Returned \(content)")
            }
        }

        @Test func aStreamDoesntRunAToolAgainAfterItThrows() async throws {
            guard #available(macOS 27.0, iOS 27.0, visionOS 27.0, watchOS 27.0, *) else { return }
            let call = ScriptedFoundationModel.Step.toolCall(name: "charge", arguments: #"{"amount": 5}"#)
            let tool = FailingTool()
            let (session, model) = Self.session([call, call], tools: [tool])
            let error = await #expect(throws: (any Error).self) {
                try await session.streamResponse(to: "Charge", generating: Item.self).collect()
            }
            #expect(tool.calls.withLock { $0 } == 1)
            #expect(model.requestCount == 1)
            #expect(String(describing: error).contains("ToolFailure"))
        }

        @Test func aStreamThrowsItsFirstErrorWhenTheRetryHasNoAnswer() async throws {
            guard #available(macOS 27.0, iOS 27.0, visionOS 27.0, watchOS 27.0, *) else { return }
            let (session, model) = Self.session([.failure(FirstFailure()), .text("I can't answer that.")])
            let error = await #expect(throws: (any Error).self) {
                let content = try await session.streamResponse(to: "Item?", generating: Item.self).collect().content
                Issue.record("Returned \(content)")
            }
            #expect(model.requestCount == 2)
            #expect(String(describing: error).contains("FirstFailure"))
        }

        /// With an explicit schema, the content's type accepts any value.
        @Test(arguments: [
            "I can't answer that.", #""I can't answer that.""#, "[1]", "3", "null", #"{"name": "nail", "#,
        ])
        func aStreamWithASchemaThrowsItsFirstErrorWhenTheRetryHasNoAnswer(text: String) async throws {
            guard #available(macOS 27.0, iOS 27.0, visionOS 27.0, watchOS 27.0, *) else { return }
            let (session, model) = Self.session([.failure(FirstFailure()), .text(text)])
            let error = await #expect(throws: (any Error).self) {
                let stream = session.streamResponse(to: "Item?", schema: Item.generationSchema)
                for try await snapshot in stream {
                    guard case .structure = snapshot.content.kind else {
                        Issue.record("Yielded \(snapshot.content)")
                        continue
                    }
                }
            }
            #expect(model.requestCount == 2)
            #expect(String(describing: error).contains("FirstFailure"))
        }

        @Test func aStreamWithASchemaStillRetriesAsText() async throws {
            guard #available(macOS 27.0, iOS 27.0, visionOS 27.0, watchOS 27.0, *) else { return }
            let answer = #"{"name": "nail", "count": 3}"#
            let (session, _) = Self.session([.failure(FirstFailure()), .text(answer)])
            let response = try await session.streamResponse(to: "Item?", schema: Item.generationSchema).collect()
            #expect(try Item(response.content) == Item(name: "nail", count: 3))
        }

        @Test func aStreamStillRetriesAsTextWhenNoToolRan() async throws {
            guard #available(macOS 27.0, iOS 27.0, visionOS 27.0, watchOS 27.0, *) else { return }
            let (session, _) = Self.session([.failure(FirstFailure()), .text(#"{"name": "nail", "count": 3}"#)])
            let response = try await session.streamResponse(to: "Item?", generating: Item.self).collect()
            #expect(response.content == Item(name: "nail", count: 3))
        }
    }
#endif
