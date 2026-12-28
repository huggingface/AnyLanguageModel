import Foundation
import Testing

@_spi(Compatibility) @testable import AnyLanguageModel

/// How a session counts the requests of a response it doesn't stream: each as the model reports it,
/// and what the model didn't report from the response.
@Suite("Counting a response's requests")
struct RequestUsageCountingTests {
    private static let request = LanguageModelSession.Usage(
        input: .init(totalTokenCount: 100, cachedTokenCount: 0),
        output: .init(totalTokenCount: 20, reasoningTokenCount: 0)
    )

    private enum Failure: Error { case failed }

    /// A model that reports a request with `usage` as it completes, then does `then`, and answers
    /// with the same usage, as a provider does.
    private static func reporting(
        then: @escaping @Sendable () async throws -> Void = {}
    ) -> MockLanguageModel {
        var model = MockLanguageModel { _, _ in
            var requests = RequestsUsage()
            requests.add(request)
            try await then()
            return "Done"
        }
        model.usage = request
        return model
    }

    @Test func aModelThatDoesntReportIsCountedFromItsResponse() async throws {
        var model = MockLanguageModel.fixed("Done")
        model.usage = Self.request
        let session = LanguageModelSession(model: model)
        _ = try await session.respond(to: "Hi")
        #expect(session.usage == Self.request)
    }

    @Test func aModelThatReportsIsCountedOnce() async throws {
        let session = LanguageModelSession(model: Self.reporting())
        let response = try await session.respond(to: "Hi")
        #expect(response.usage == Self.request)
        #expect(session.usage == Self.request)
    }

    @Test func aResponseThatThrowsKeepsWhatItsRequestsReported() async throws {
        let session = LanguageModelSession(model: Self.reporting(then: { throw Failure.failed }))
        await #expect(throws: Failure.self) { try await session.respond(to: "Hi") }
        #expect(session.usage == Self.request)
        #expect(!session.isResponding)
    }

    @Test func aCancelledResponseKeepsWhatItsRequestsReported() async throws {
        let reported = Signal()
        let session = LanguageModelSession(
            model: Self.reporting(then: {
                reported.send()
                try await Task.sleep(for: .seconds(3600))
            })
        )
        let task = Task { try await session.respond(to: "Hi") }
        await reported.wait()
        // The session counts the request while the response is still running.
        #expect(session.usage == Self.request)
        task.cancel()
        await #expect(throws: CancellationError.self) { try await task.value }
        #expect(session.usage == Self.request)
    }

    /// A model of another library that wraps a built-in one and calls it through `respond`: what
    /// the built-in model's requests used is counted for the response, once, and kept when the
    /// wrapper then throws.
    @Test func aWrappedModelsRequestsAreCountedForTheResponse() async throws {
        let answered = LanguageModelSession(model: Wrapping(inner: Self.reporting(), thenThrows: false))
        _ = try await answered.respond(to: "Hi")
        #expect(answered.usage == Self.request)

        let failed = LanguageModelSession(model: Wrapping(inner: Self.reporting(), thenThrows: true))
        await #expect(throws: Wrapping.Failure.self) { try await failed.respond(to: "Hi") }
        #expect(failed.usage == Self.request)
    }

    /// What a tool asks of a model is its own, even when it reaches a provider directly.
    @Test func whatAToolUsesIsntCountedForTheResponseThatCalledIt() async throws {
        let session = LanguageModelSession(
            model: Self.reporting(then: {
                _ = try await Lookup().makeOutputSegments(from: GeneratedContent(properties: ["term": "tea"]))
            })
        )
        _ = try await session.respond(to: "Hi")
        #expect(session.usage == Self.request)
    }

    /// A stream counts its own usage from its snapshots, so one made within a response, such as by
    /// a tool, isn't counted for that response too.
    @Test func aStreamMadeWithinAResponseIsntCountedForIt() async throws {
        let streamed = LanguageModelSession(model: Self.reporting())
        let session = LanguageModelSession(
            model: Self.reporting(then: {
                _ = try await streamed.streamResponse(to: "Inner").collect()
            })
        )
        _ = try await session.respond(to: "Hi")
        #expect(session.usage == Self.request)
    }

    /// A model of another library can collect a built-in model's stream in its `respond`.
    /// Each snapshot of the stream has the usage so far, which is still counted once.
    /// So is the usage of a stream that throws because its last reply was cut off.
    @Test(arguments: [false, true], ["end_turn", "refusal"])
    func aCollectedStreamsRequestsAreCountedOnce(thenThrows: Bool, stopReason: String) async throws {
        func reply(_ events: [String]) -> FakeTransport.Reply {
            .init(chunks: events.map { "data: \($0)\n\n" })
        }
        let start =
            #"{"type":"message_start","message":{"id":"1","type":"message","role":"assistant","model":"m","content":[],"usage":{"input_tokens":100,"output_tokens":1}}}"#
        let deltas = (0 ..< 5).map { _ in
            #"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"tea "}}"#
        }
        let toolUse =
            #"{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"t","name":"getWeather","input":{"city":"Oslo"}}}"#
        func end(_ stopReason: String) -> String {
            #"{"type":"message_delta","delta":{"stop_reason":"\#(stopReason)"},"usage":{"output_tokens":20}}"#
        }
        let transport = FakeTransport(replies: [
            reply([start] + deltas + [toolUse, end("tool_use")]),
            reply([start] + (stopReason == "refusal" ? [] : deltas) + [end(stopReason)]),
        ])
        let inner = AnthropicLanguageModel(apiKey: "test", model: "test", transport: transport)
        let session = LanguageModelSession(
            model: Collecting(inner: inner, thenThrows: thenThrows),
            tools: [WeatherTool()]
        )
        if stopReason == "refusal" {
            await #expect(throws: LanguageModelSession.GenerationError.self) { try await session.respond(to: "Hi") }
        } else if thenThrows {
            await #expect(throws: Collecting.Failure.self) { try await session.respond(to: "Hi") }
        } else {
            _ = try await session.respond(to: "Hi")
        }
        #expect(session.usage.input.totalTokenCount == 200)
        #expect(session.usage.output.totalTokenCount == 40)
    }
}

/// A model that collects a built-in model's stream in `respond`,
/// then, when `thenThrows`, fails after it.
private struct Collecting: LanguageModel {
    enum Failure: Error { case afterTheStream }

    let inner: AnthropicLanguageModel
    let thenThrows: Bool

    var availability: Availability<AnthropicLanguageModel.UnavailableReason> { inner.availability }

    func respond<Content>(
        within session: LanguageModelSession,
        to prompt: Prompt,
        generating type: Content.Type,
        includeSchemaInPrompt: Bool,
        options: GenerationOptions
    ) async throws -> LanguageModelSession.Response<Content> where Content: Generable {
        let response = try await streamResponse(
            within: session,
            to: prompt,
            generating: type,
            includeSchemaInPrompt: includeSchemaInPrompt,
            options: options
        ).collect()
        if thenThrows { throw Failure.afterTheStream }
        return response
    }

    func streamResponse<Content>(
        within session: LanguageModelSession,
        to prompt: Prompt,
        generating type: Content.Type,
        includeSchemaInPrompt: Bool,
        options: GenerationOptions
    ) -> sending LanguageModelSession.ResponseStream<Content> where Content: Generable {
        inner.streamResponse(
            within: session,
            to: prompt,
            generating: type,
            includeSchemaInPrompt: includeSchemaInPrompt,
            options: options
        )
    }
}

/// A tool that reaches a provider itself, reporting what its request used.
private struct Lookup: Tool {
    let name = "lookup"
    let description = "Looks something up."
    @Generable struct Arguments { var term: String }
    func call(arguments: Arguments) async throws -> String {
        var requests = RequestsUsage()
        requests.add(
            LanguageModelSession.Usage(
                input: .init(totalTokenCount: 7, cachedTokenCount: 0),
                output: .init(totalTokenCount: 3, reasoningTokenCount: 0)
            )
        )
        return "Found"
    }
}

/// A model as another library would write one: it wraps a built-in model and calls it through
/// `respond`, then, when `thenThrows`, fails after it.
private struct Wrapping: LanguageModel {
    enum Failure: Error { case afterTheWrappedModel }

    let inner: MockLanguageModel
    let thenThrows: Bool

    var availability: Availability<MockLanguageModel.UnavailableReason> { inner.availability }

    func respond<Content>(
        within session: LanguageModelSession,
        to prompt: Prompt,
        generating type: Content.Type,
        includeSchemaInPrompt: Bool,
        options: GenerationOptions
    ) async throws -> LanguageModelSession.Response<Content> where Content: Generable {
        let response = try await inner.respond(
            within: session,
            to: prompt,
            generating: type,
            includeSchemaInPrompt: includeSchemaInPrompt,
            options: options
        )
        if thenThrows { throw Failure.afterTheWrappedModel }
        return response
    }

    func streamResponse<Content>(
        within session: LanguageModelSession,
        to prompt: Prompt,
        generating type: Content.Type,
        includeSchemaInPrompt: Bool,
        options: GenerationOptions
    ) -> sending LanguageModelSession.ResponseStream<Content> where Content: Generable {
        inner.streamResponse(
            within: session,
            to: prompt,
            generating: type,
            includeSchemaInPrompt: includeSchemaInPrompt,
            options: options
        )
    }
}
