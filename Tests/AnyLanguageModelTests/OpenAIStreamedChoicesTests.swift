import Foundation
import Testing

@testable import AnyLanguageModel

/// Streamed Chat Completions replies with a choice whose index isn't 0.
@Suite("OpenAI streamed choices")
struct OpenAIStreamedChoicesTests {
    private typealias CustomOptions = OpenAILanguageModel.CustomGenerationOptions

    /// Options that ask for two completions, in the ways that a caller can.
    private static let twoCompletions = [
        CustomOptions(numberOfCompletions: 2), CustomOptions(extraBody: ["n": 2]),
    ].map { custom in
        var options = GenerationOptions()
        options[custom: OpenAILanguageModel.self] = custom
        return options
    }

    private static func session(_ choices: [String], tools: [any Tool] = []) -> LanguageModelSession {
        let replies = [choices, [#"{"index":0,"delta":{"content":"Done"}}"#]].map { choices in
            FakeTransport.Reply(chunks: choices.map { "data: {\"id\":\"1\",\"choices\":[\($0)]}\n\n" })
        }
        let transport = FakeTransport(replies: replies)
        let model = OpenAILanguageModel(
            apiKey: "test",
            model: "test",
            apiVariant: .chatCompletions,
            transport: transport
        )
        return LanguageModelSession(model: model, tools: tools)
    }

    @Test(arguments: twoCompletions)
    func usesTheTextOfTheFirstCompletion(options: GenerationOptions) async throws {
        let session = Self.session([
            #"{"index":1,"delta":{"content":"Good "}}"#,
            #"{"index":0,"delta":{"content":"Hello, "}}"#,
            #"{"index":1,"delta":{"content":"day"}}"#,
            #"{"index":0,"delta":{"content":"world"}}"#,
        ])
        #expect(try await session.streamResponse(to: "Hi", options: options).collect().content == "Hello, world")
    }

    @Test(arguments: twoCompletions)
    func usesTheToolCallsOfTheFirstCompletion(options: GenerationOptions) async throws {
        let tool = spy(on: WeatherTool())
        let session = Self.session(
            [
                #"{"index":0,"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"getWeather","arguments":"{\"city\":"}}]}}"#,
                #"{"index":1,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"city\":\"Oslo\"}"}}]}}"#,
                #"{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"Paris\"}"}}]}}"#,
                #"{"index":1,"delta":{},"finish_reason":"length"}"#,
                #"{"index":0,"delta":{},"finish_reason":"tool_calls"}"#,
            ],
            tools: [tool]
        )
        #expect(try await session.streamResponse(to: "Hi", options: options).collect().content == "Done")
        #expect(await tool.calls.map(\.arguments.city) == ["Paris"])
    }

    /// LiteLLM before March 2026 numbered the choice of a Bedrock stream by its content block.
    @Test func usesEveryChunkOfASingleCompletionWhoseIndexChanges() async throws {
        let tool = spy(on: WeatherTool())
        let session = Self.session(
            [
                #"{"index":0,"delta":{"content":"Let me look. "}}"#,
                #"{"index":1,"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"getWeather","arguments":"{\"city\":"}}]}}"#,
                #"{"index":1,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"Paris\"}"}}]}}"#,
                #"{"index":0,"delta":{},"finish_reason":"tool_calls"}"#,
            ],
            tools: [tool]
        )
        #expect(try await session.streamResponse(to: "Hi").collect().content == "Let me look. Done")
        #expect(await tool.calls.map(\.arguments.city) == ["Paris"])
    }

    @Test func usesASingleCompletionWithAnotherIndex() async throws {
        let session = Self.session([
            #"{"index":1,"delta":{"content":"Hello, "}}"#,
            #"{"index":1,"delta":{"content":"world"},"finish_reason":"stop"}"#,
        ])
        #expect(try await session.streamResponse(to: "Hi").collect().content == "Hello, world")
    }

    @Test func acceptsChoicesWithoutAnIndex() async throws {
        let session = Self.session([#"{"delta":{"content":"Hello"}}"#])
        #expect(try await session.streamResponse(to: "Hi").collect().content == "Hello")
    }
}
