import Foundation
import Testing

@testable import AnyLanguageModel

/// Streamed Chat Completions replies with more than one choice, which `numberOfCompletions` asks for.
@Suite("OpenAI streamed choices")
struct OpenAIStreamedChoicesTests {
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

    @Test func usesTheTextOfTheFirstChoice() async throws {
        let session = Self.session([
            #"{"index":1,"delta":{"content":"Good "}}"#,
            #"{"index":0,"delta":{"content":"Hello, "}}"#,
            #"{"index":1,"delta":{"content":"day"}}"#,
            #"{"index":0,"delta":{"content":"world"}}"#,
        ])
        #expect(try await session.streamResponse(to: "Hi").collect().content == "Hello, world")
    }

    @Test func usesTheToolCallsOfTheFirstChoice() async throws {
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
        #expect(try await session.streamResponse(to: "Hi").collect().content == "Done")
        #expect(await tool.calls.map(\.arguments.city) == ["Paris"])
    }

    @Test func acceptsChoicesWithoutAnIndex() async throws {
        let session = Self.session([#"{"delta":{"content":"Hello"}}"#])
        #expect(try await session.streamResponse(to: "Hi").collect().content == "Hello")
    }
}
