import Foundation
import Testing

@_spi(Compatibility) @testable import AnyLanguageModel

#if canImport(Darwin) && !canImport(AsyncHTTPClient)
    @Suite("OpenAI tool call history", .serialized)
    struct OpenAIToolCallHistoryTests {
        private let chatCompletion = """
            {"id": "chatcmpl-1", "object": "chat.completion", "created": 0, "model": "test",
             "choices": [{"index": 0, "finish_reason": "stop",
                          "message": {"role": "assistant", "content": "Done."}}]}
            """

        private let responsesResponse = """
            {"id": "resp-1", "object": "response", "created_at": 0, "model": "test", "status": "completed",
             "output": [{"type": "message", "id": "msg-1", "role": "assistant", "status": "completed",
                         "content": [{"type": "output_text", "text": "Done.", "annotations": []}]}]}
            """

        private func transcript() throws -> Transcript {
            let call = Transcript.ToolCall(
                id: "call-1",
                toolName: "getWeather",
                arguments: try GeneratedContent(json: #"{"city":"Paris"}"#)
            )
            return Transcript(entries: [
                .prompt(Transcript.Prompt(segments: [.text(.init(content: "Weather in Paris?"))])),
                .toolCalls(Transcript.ToolCalls([call])),
                .toolOutput(
                    Transcript.ToolOutput(
                        id: "call-1",
                        toolName: "getWeather",
                        segments: [.text(.init(content: "Sunny"))]
                    )
                ),
                .response(Transcript.Response(assetIDs: [], segments: [.text(.init(content: "It's sunny."))])),
            ])
        }

        /// The arguments a replayed tool call carries, parsed back from the request body.
        private func replayedArguments(in body: Data) throws -> [String] {
            let json = try #require(try JSONSerialization.jsonObject(with: body) as? [String: Any])
            if let messages = json["messages"] as? [[String: Any]] {
                return messages.flatMap { message in
                    (message["tool_calls"] as? [[String: Any]] ?? []).compactMap {
                        ($0["function"] as? [String: Any])?["arguments"] as? String
                    }
                }
            }
            let input = try #require(json["input"] as? [[String: Any]])
            return input.filter { $0["type"] as? String == "function_call" }.compactMap { $0["arguments"] as? String }
        }

        /// A reply that is a `Greeting`, as each API variant sends it.
        private func greetingReply(_ variant: OpenAILanguageModel.APIVariant) -> String {
            variant == .chatCompletions
                ? #"{"id": "chatcmpl-1", "object": "chat.completion", "created": 0, "model": "test", "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "{\"text\": \"Hi\"}"}}]}"#
                : #"{"id": "resp-1", "object": "response", "created_at": 0, "model": "test", "status": "completed", "output": [{"type": "message", "id": "msg-1", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": "{\"text\": \"Hi\"}", "annotations": []}]}]}"#
        }

        /// The system text a request sends: its system message, or the Responses API's instructions.
        private func systemText(in body: Data) throws -> String? {
            let json = try #require(try JSONSerialization.jsonObject(with: body) as? [String: Any])
            if let instructions = json["instructions"] as? String { return instructions }
            guard let messages = json["messages"] as? [[String: Any]],
                let system = messages.first(where: { $0["role"] as? String == "system" })
            else { return nil }
            if let text = system["content"] as? String { return text }
            let blocks = system["content"] as? [[String: Any]] ?? []
            return blocks.compactMap { $0["text"] as? String }.joined(separator: "\n")
        }

        /// The schema is said after what's asked, in the prompt's own message.
        private func expectSchemaAfterPrompt(in body: Data) throws {
            let message = try #require(userMessage(saying: "Hello", in: try JSONSerialization.jsonObject(with: body)))
            let schema = try #require(message.range(of: "Respond with valid JSON matching this object schema"))
            #expect(message.range(of: "Hello")!.upperBound <= schema.lowerBound)
        }

        @Test(arguments: [OpenAILanguageModel.APIVariant.chatCompletions, .responses])
        func aStructuredRequestSaysItsSchema(variant: OpenAILanguageModel.APIVariant) async throws {
            ToolCallHistoryURLProtocol.reset(responses: [greetingReply(variant)])
            let model = OpenAILanguageModel(
                apiKey: "test",
                model: "test",
                apiVariant: variant,
                transport: ToolCallHistoryURLProtocol.makeSession()
            )
            let session = LanguageModelSession(model: model, instructions: "Be brief.")
            let reply = try await session.respond(to: "Hello", generating: Greeting.self)

            #expect(reply.content.text == "Hi")
            let body = try #require(ToolCallHistoryURLProtocol.recordedBodies.last)
            #expect(try systemText(in: body) == "Be brief.")
            try expectSchemaAfterPrompt(in: body)
        }

        @Test(arguments: [OpenAILanguageModel.APIVariant.chatCompletions, .responses])
        func aStructuredRequestWithoutInstructionsSaysItsSchemaAfterThePrompt(
            variant: OpenAILanguageModel.APIVariant
        ) async throws {
            ToolCallHistoryURLProtocol.reset(responses: [greetingReply(variant)])
            let model = OpenAILanguageModel(
                apiKey: "test",
                model: "test",
                apiVariant: variant,
                transport: ToolCallHistoryURLProtocol.makeSession()
            )
            _ = try await LanguageModelSession(model: model).respond(to: "Hello", generating: Greeting.self)

            let body = try #require(ToolCallHistoryURLProtocol.recordedBodies.last)
            #expect(try systemText(in: body) == nil)
            try expectSchemaAfterPrompt(in: body)
        }

        @Test(arguments: [OpenAILanguageModel.APIVariant.chatCompletions, .responses])
        func aStructuredRequestLeavesTheSchemaOutWhenAskedTo(variant: OpenAILanguageModel.APIVariant) async throws {
            ToolCallHistoryURLProtocol.reset(responses: [greetingReply(variant)])
            let model = OpenAILanguageModel(
                apiKey: "test",
                model: "test",
                apiVariant: variant,
                transport: ToolCallHistoryURLProtocol.makeSession()
            )
            let session = LanguageModelSession(model: model, instructions: "Be brief.")
            _ = try await session.respond(to: "Hello", generating: Greeting.self, includeSchemaInPrompt: false)

            let body = try #require(ToolCallHistoryURLProtocol.recordedBodies.last)
            #expect(try systemText(in: body) == "Be brief.")
            let json = try JSONSerialization.jsonObject(with: body)
            #expect(userMessage(saying: "Hello", in: json)?.contains("Respond with valid JSON") == false)
        }

        @Test(arguments: [OpenAILanguageModel.APIVariant.chatCompletions, .responses])
        func aTextRequestHasNoSchemaInItsPrompt(variant: OpenAILanguageModel.APIVariant) async throws {
            ToolCallHistoryURLProtocol.reset(
                responses: [variant == .chatCompletions ? chatCompletion : responsesResponse])
            let model = OpenAILanguageModel(
                apiKey: "test",
                model: "test",
                apiVariant: variant,
                transport: ToolCallHistoryURLProtocol.makeSession()
            )
            _ = try await LanguageModelSession(model: model, instructions: "Be brief.").respond(to: "Hello")

            let body = try #require(ToolCallHistoryURLProtocol.recordedBodies.last)
            #expect(try systemText(in: body) == "Be brief.")
            let json = try JSONSerialization.jsonObject(with: body)
            #expect(userMessage(saying: "Hello", in: json)?.contains("Respond with valid JSON") == false)
        }

        @Test func aStructuredStreamSaysItsSchema() async throws {
            ToolCallHistoryURLProtocol.reset(responses: [textStream(#"{\"text\": \"Hi\"}"#)])
            let model = OpenAILanguageModel(
                apiKey: "test",
                model: "test",
                apiVariant: .chatCompletions,
                transport: ToolCallHistoryURLProtocol.makeSession()
            )
            let session = LanguageModelSession(model: model, instructions: "Be brief.")
            let reply = try await session.streamResponse(to: "Hello", generating: Greeting.self).collect()

            #expect(reply.content.text == "Hi")
            let body = try #require(ToolCallHistoryURLProtocol.recordedBodies.last)
            #expect(try systemText(in: body) == "Be brief.")
            try expectSchemaAfterPrompt(in: body)
        }

        @Test(arguments: [OpenAILanguageModel.APIVariant.chatCompletions, .responses])
        func replayedToolCallArgumentsArePlainJSON(variant: OpenAILanguageModel.APIVariant) async throws {
            ToolCallHistoryURLProtocol.reset(
                responses: [variant == .chatCompletions ? chatCompletion : responsesResponse]
            )
            let model = OpenAILanguageModel(
                apiKey: "test",
                model: "test",
                apiVariant: variant,
                transport: ToolCallHistoryURLProtocol.makeSession()
            )
            let session = LanguageModelSession(model: model, transcript: try transcript())
            _ = try await session.respond(to: "And tomorrow?")

            let body = try #require(ToolCallHistoryURLProtocol.recordedBodies.last)
            let arguments = try replayedArguments(in: body)
            #expect(arguments.count == 1)
            let decoded = try #require(
                arguments.first.flatMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: String] }
            )
            #expect(decoded == ["city": "Paris"])
        }

        private let toolCallArguments = #"{\"unit\": \"celsius\", \"city\": \"Paris\"}"#

        private func completion(_ text: String) -> String {
            """
            {"id": "c", "object": "chat.completion", "created": 0, "model": "test",
             "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "\(text)"}}]}
            """
        }

        private func toolCallCompletion(content: String) -> String {
            let contentJSON = content.isEmpty ? "null" : "\"\(content)\""
            return """
                {"id": "c", "object": "chat.completion", "created": 0, "model": "test",
                 "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {"role": "assistant", "content": \(contentJSON),
                   "tool_calls": [{"id": "call-1", "type": "function",
                                   "function": {"name": "getWeather", "arguments": "\(toolCallArguments)"}}]}}]}
                """
        }

        private func chunk(_ delta: String, finish: String = "null") -> String {
            #"data: {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "test", "choices": [{"index": 0, "delta": \#(delta), "finish_reason": \#(finish)}]}"#
                + "\n\n"
        }

        private func toolCallStream(content: String) -> String {
            let contentJSON = content.isEmpty ? "" : #", "content": "\#(content)""#
            return chunk(
                #"{"role": "assistant"\#(contentJSON), "tool_calls": [{"index": 0, "id": "call-1", "type": "function", "function": {"name": "getWeather", "arguments": "\#(toolCallArguments)"}}]}"#
            ) + chunk("{}", finish: #""tool_calls""#) + "data: [DONE]\n\n"
        }

        private func textStream(_ text: String) -> String {
            chunk(#"{"role": "assistant", "content": "\#(text)"}"#) + chunk("{}", finish: #""stop""#)
                + "data: [DONE]\n\n"
        }

        /// Hands over its messages once, after the first round: someone steering the response
        /// while a tool runs.
        private final class SteeringDelegate: ToolExecutionDelegate, @unchecked Sendable {
            private let lock = NSLock()
            private var pending: [AnyLanguageModel.Prompt]
            private(set) var asked = 0

            init(_ pending: [AnyLanguageModel.Prompt]) {
                self.pending = pending
            }

            func pendingMessages(in session: LanguageModelSession) async -> [AnyLanguageModel.Prompt] {
                lock.withLock {
                    asked += 1
                    defer { pending = [] }
                    return pending
                }
            }
        }

        /// The messages of a request body, as dictionaries.
        private func messages(in body: Data) throws -> [[String: Any]] {
            let json = try #require(try JSONSerialization.jsonObject(with: body) as? [String: Any])
            return try #require(json["messages"] as? [[String: Any]])
        }

        @Test(arguments: [false, true])
        func pendingMessagesJoinTheResponseAfterTheToolRound(streaming: Bool) async throws {
            ToolCallHistoryURLProtocol.reset(
                responses: streaming
                    ? [toolCallStream(content: ""), textStream("Sunny."), textStream("Done.")]
                    : [toolCallCompletion(content: ""), completion("Sunny."), completion("Done.")]
            )
            let model = OpenAILanguageModel(
                apiKey: "test",
                model: "test",
                transport: ToolCallHistoryURLProtocol.makeSession()
            )
            let session = LanguageModelSession(model: model, tools: [ReorderedWeatherTool()])
            session.toolExecutionDelegate = SteeringDelegate([AnyLanguageModel.Prompt("Skip the umbrella advice.")])
            if streaming {
                for try await _ in session.streamResponse(to: "Weather in Paris?") {}
                for try await _ in session.streamResponse(to: "And tomorrow?") {}
            } else {
                _ = try await session.respond(to: "Weather in Paris?")
                _ = try await session.respond(to: "And tomorrow?")
            }

            let bodies = ToolCallHistoryURLProtocol.recordedBodies
            try #require(bodies.count == 3)
            // Request 2 continues the response: the message follows the tool's output.
            let inFlight = try messages(in: bodies[1])
            #expect(inFlight.suffix(3).map { $0["role"] as? String } == ["assistant", "tool", "user"])
            let note = try #require(inFlight.last)
            #expect(String(describing: note["content"] ?? "").contains("Skip the umbrella advice."))
            // It's in the transcript as a prompt, after the round's tool output.
            let entries = Array(session.transcript)
            let outputIndex = try #require(entries.firstIndex { if case .toolOutput = $0 { true } else { false } })
            guard case .prompt(let steered) = entries[outputIndex + 1] else {
                Issue.record("Expected the message after the tool output")
                return
            }
            #expect(
                steered.segments.contains {
                    if case .text(let t) = $0 { t.content == "Skip the umbrella advice." } else { false }
                }
            )
            // Request 3 starts the next turn from the transcript, which replays the response in
            // the same order and form, so a prompt cache still matches it.
            let replayed = try messages(in: bodies[2])
            try #require(replayed.count > inFlight.count)
            for (sent, again) in zip(inFlight, replayed) {
                #expect(NSDictionary(dictionary: sent).isEqual(to: again))
            }
        }

        @Test func aPendingMessageCanCarryAnImage() async throws {
            ToolCallHistoryURLProtocol.reset(responses: [toolCallCompletion(content: ""), completion("Sunny.")])
            let model = OpenAILanguageModel(
                apiKey: "test",
                model: "test",
                transport: ToolCallHistoryURLProtocol.makeSession()
            )
            let session = LanguageModelSession(model: model, tools: [ReorderedWeatherTool()])
            let photo = URL(string: "https://example.com/sky.png")!
            session.toolExecutionDelegate = SteeringDelegate([
                AnyLanguageModel.Prompt {
                    "Here's the sky right now."
                    AnyLanguageModel.Attachment(imageURL: photo)
                }
            ])
            _ = try await session.respond(to: "Weather in Paris?")

            let inFlight = try messages(in: ToolCallHistoryURLProtocol.recordedBodies[1])
            let note = try #require(inFlight.last)
            #expect(note["role"] as? String == "user")
            let blocks = try #require(note["content"] as? [[String: Any]])
            #expect(blocks.contains { $0["type"] as? String == "image_url" })
            #expect(String(describing: blocks).contains(photo.absoluteString))
        }

        @Test func steeringDoesntResetTheToolRoundLimit() async throws {
            ToolCallHistoryURLProtocol.reset(
                responses: [toolCallCompletion(content: ""), toolCallCompletion(content: ""), completion("Sunny.")]
            )
            let model = OpenAILanguageModel(
                apiKey: "test",
                model: "test",
                transport: ToolCallHistoryURLProtocol.makeSession()
            )
            let session = LanguageModelSession(model: model, tools: [ReorderedWeatherTool()])
            let delegate = SteeringDelegate([AnyLanguageModel.Prompt("Keep going.")])
            session.toolExecutionDelegate = delegate
            var options = GenerationOptions()
            options.maximumToolRounds = 1

            let error = await #expect(throws: LanguageModelSession.ToolRoundLimitExceeded.self) {
                _ = try await session.respond(to: "Weather in Paris?", options: options)
            }
            // The first round ran and was steered; the second was past the limit.
            #expect(delegate.asked == 1)
            // The rounds that ran include the message, after the first round's output.
            let entries = Array(try #require(error).transcriptEntries)
            guard case .toolOutput = entries.dropLast().last, case .prompt(let steered) = entries.last else {
                Issue.record("Expected the message after the first round's output, got \(entries)")
                return
            }
            #expect(
                steered.segments.contains {
                    if case .text(let t) = $0 { t.content == "Keep going." } else { false }
                }
            )
        }

        /// The assistant message carrying the tool call, as sent in a request body.
        private func toolCallMessage(in body: Data) throws -> [String: Any] {
            let json = try #require(try JSONSerialization.jsonObject(with: body) as? [String: Any])
            let messages = try #require(json["messages"] as? [[String: Any]])
            return try #require(messages.first { $0["tool_calls"] != nil })
        }

        /// After its tools have answered, a model still reads the schema next to what was asked.
        @Test(arguments: [false, true])
        func theSchemaIsStillSaidAfterAToolRound(streaming: Bool) async throws {
            let reply = #"{\"text\": \"Sunny\"}"#
            ToolCallHistoryURLProtocol.reset(
                responses: streaming
                    ? [toolCallStream(content: ""), textStream(reply)]
                    : [toolCallCompletion(content: ""), completion(reply)]
            )
            let model = OpenAILanguageModel(
                apiKey: "test",
                model: "test",
                transport: ToolCallHistoryURLProtocol.makeSession()
            )
            let session = LanguageModelSession(model: model, tools: [ReorderedWeatherTool()])
            let greeting =
                try await streaming
                ? session.streamResponse(to: "Hello", generating: Greeting.self).collect().content
                : session.respond(to: "Hello", generating: Greeting.self).content

            #expect(greeting.text == "Sunny")
            let bodies = ToolCallHistoryURLProtocol.recordedBodies
            try #require(bodies.count == 2)
            try expectSchemaAfterPrompt(in: bodies[1])
        }

        @Test(arguments: [false, true], ["", "Let me check."])
        func toolCallMessageIsTheSameInFlightAndInHistory(streaming: Bool, content: String) async throws {
            ToolCallHistoryURLProtocol.reset(
                responses: streaming
                    ? [toolCallStream(content: content), textStream("Sunny."), textStream("Done.")]
                    : [toolCallCompletion(content: content), completion("Sunny."), completion("Done.")]
            )
            let model = OpenAILanguageModel(
                apiKey: "test",
                model: "test",
                transport: ToolCallHistoryURLProtocol.makeSession()
            )
            let session = LanguageModelSession(model: model, tools: [ReorderedWeatherTool()])
            if streaming {
                for try await _ in session.streamResponse(to: "Weather in Paris?") {}
                for try await _ in session.streamResponse(to: "And tomorrow?") {}
            } else {
                _ = try await session.respond(to: "Weather in Paris?")
                _ = try await session.respond(to: "And tomorrow?")
            }

            // Request 2 continues the first turn after the tool ran; request 3 starts the next
            // turn from the transcript. A provider's prompt cache only matches an identical
            // prefix, so the tool call must be sent the same way both times, including the
            // assistant's text when the model wrote some alongside its calls.
            let bodies = ToolCallHistoryURLProtocol.recordedBodies
            try #require(bodies.count == 3)
            let inFlight = try toolCallMessage(in: bodies[1])
            let replayed = try toolCallMessage(in: bodies[2])
            if content.isEmpty {
                #expect(inFlight["content"] is NSNull)
            } else {
                #expect(inFlight["content"] as? String == content)
            }
            #expect(NSDictionary(dictionary: inFlight).isEqual(to: replayed))
        }

        /// The text of each assistant message without tool calls, as sent in a request body.
        private func assistantTexts(in body: Data) throws -> [String] {
            let json = try #require(try JSONSerialization.jsonObject(with: body) as? [String: Any])
            let messages = try #require(json["messages"] as? [[String: Any]])
            return messages.filter { $0["role"] as? String == "assistant" && $0["tool_calls"] == nil }.map {
                if let text = $0["content"] as? String { return text }
                let blocks = $0["content"] as? [[String: Any]] ?? []
                return blocks.compactMap { $0["text"] as? String }.joined()
            }
        }

        @Test(arguments: [false, true])
        func replayedTurnSendsEachRoundsTextOnce(streaming: Bool) async throws {
            ToolCallHistoryURLProtocol.reset(
                responses: streaming
                    ? [toolCallStream(content: "Let me check."), textStream("Sunny."), textStream("Done.")]
                    : [toolCallCompletion(content: "Let me check."), completion("Sunny."), completion("Done.")]
            )
            let model = OpenAILanguageModel(
                apiKey: "test",
                model: "test",
                transport: ToolCallHistoryURLProtocol.makeSession()
            )
            let session = LanguageModelSession(model: model, tools: [ReorderedWeatherTool()])
            let first: String
            if streaming {
                first = try await session.streamResponse(to: "Weather in Paris?").collect().content
                for try await _ in session.streamResponse(to: "And tomorrow?") {}
            } else {
                first = try await session.respond(to: "Weather in Paris?").content
                _ = try await session.respond(to: "And tomorrow?")
            }

            // The caller gets the text of every round,
            // but the next turn sends the tool round's text only with its calls.
            #expect(first == "Let me check.Sunny.")
            let bodies = ToolCallHistoryURLProtocol.recordedBodies
            try #require(bodies.count == 3)
            #expect(try toolCallMessage(in: bodies[2])["content"] as? String == "Let me check.")
            #expect(try assistantTexts(in: bodies[2]) == ["Sunny."])
        }

        // MARK: Reasoning

        /// DeepSeek's field, and OpenRouter's and Vercel AI Gateway's.
        private let reasoningFields =
            #""reasoning_content": "Check the weather first.", "reasoning": "Check the weather first.", "#
            + #""reasoning_details": [{"type": "reasoning.text", "text": "Check the weather first.", "index": 0}]"#

        private func reasoningToolCallCompletion() -> String {
            """
            {"id": "c", "object": "chat.completion", "created": 0, "model": "test",
             "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {"role": "assistant", "content": null,
               \(reasoningFields),
               "tool_calls": [{"id": "call-1", "type": "function",
                               "function": {"name": "getWeather", "arguments": "\(toolCallArguments)"}}]}}]}
            """
        }

        private func reasoningCompletion(_ text: String, reasoning: String) -> String {
            """
            {"id": "c", "object": "chat.completion", "created": 0, "model": "test",
             "choices": [{"index": 0, "finish_reason": "stop",
               "message": {"role": "assistant", "content": "\(text)", "reasoning_content": "\(reasoning)"}}]}
            """
        }

        /// The reasoning streamed in pieces, as providers send it, before the tool call.
        private func reasoningToolCallStream() -> String {
            chunk(
                #"{"role": "assistant", "reasoning_content": "Check the ", "reasoning": "Check the ", "#
                    + #""reasoning_details": [{"type": "reasoning.text", "text": "Check the weather first.", "index": 0}]}"#
            )
                + chunk(#"{"reasoning_content": "weather first.", "reasoning": "weather first."}"#)
                + toolCallStream(content: "")
        }

        private func reasoningTextStream(_ text: String, reasoning: String) -> String {
            chunk(#"{"role": "assistant", "reasoning_content": "\#(reasoning)"}"#) + textStream(text)
        }

        private func expectReasoning(_ message: [String: Any]) {
            #expect(message["reasoning_content"] as? String == "Check the weather first.")
            #expect(message["reasoning"] as? String == "Check the weather first.")
            let details = message["reasoning_details"] as? [[String: Any]]
            #expect(details?.count == 1)
            #expect(details?.first?["text"] as? String == "Check the weather first.")
        }

        @Test(arguments: [false, true], [false, true])
        func reasoningGoesBackWithItsToolRoundInFlightAndInHistory(streaming: Bool, profile: Bool) async throws {
            ToolCallHistoryURLProtocol.reset(
                responses: streaming
                    ? [reasoningToolCallStream(), textStream("Sunny."), textStream("Done.")]
                    : [reasoningToolCallCompletion(), completion("Sunny."), completion("Done.")]
            )
            let model = OpenAILanguageModel(
                apiKey: "test",
                model: "test",
                transport: ToolCallHistoryURLProtocol.makeSession()
            )
            let completed = Locked(false)
            let callbacks = Locked<[Bool]>([])
            let session =
                profile
                ? LanguageModelSession(
                    profile: OpenAIReasoningProfile(model: model, completed: completed, callbacks: callbacks)
                ) : LanguageModelSession(model: model, tools: [ReorderedWeatherTool()])
            if streaming {
                for try await _ in session.streamResponse(to: "Weather in Paris?") {}
                for try await _ in session.streamResponse(to: "And tomorrow?") {}
            } else {
                _ = try await session.respond(to: "Weather in Paris?")
                _ = try await session.respond(to: "And tomorrow?")
            }

            let bodies = ToolCallHistoryURLProtocol.recordedBodies
            try #require(bodies.count == 3)
            let inFlight = try toolCallMessage(in: bodies[1])
            expectReasoning(inFlight)
            // Built from the transcript both times, so the prompt cache keeps matching.
            #expect(NSDictionary(dictionary: inFlight).isEqual(to: try toolCallMessage(in: bodies[2])))

            // And kept in the transcript, for display, just before the calls it led to.
            let entries = Array(session.transcript)
            let calls = try #require(entries.firstIndex { if case .toolCalls = $0 { true } else { false } })
            guard case .reasoning(let reasoning) = entries[calls - 1] else {
                Issue.record("Expected a reasoning entry before the tool calls")
                return
            }
            let text = Transcript.TextSegment(id: reasoning.id + ":text", content: "Check the weather first.")
            #expect(reasoning.segments == [.text(text)])
            #expect(reasoning.origin == .chatCompletions)
            if profile { #expect(callbacks.withLock { $0 } == [true]) }
        }

        /// A transcript stores the origin in the entry's metadata, so it survives being saved.
        @Test func reasoningIsReplayedFromADecodedTranscript() async throws {
            ToolCallHistoryURLProtocol.reset(responses: [
                reasoningToolCallCompletion(), completion("Sunny."), completion("Done."),
            ])
            let model = OpenAILanguageModel(
                apiKey: "test",
                model: "test",
                transport: ToolCallHistoryURLProtocol.makeSession()
            )
            let session = LanguageModelSession(model: model, tools: [ReorderedWeatherTool()])
            _ = try await session.respond(to: "Weather in Paris?")

            let data = try JSONEncoder().encode(session.transcript)
            #expect(String(decoding: data, as: UTF8.self).contains(#""openai.chatCompletions""#))
            let decoded = try JSONDecoder().decode(Transcript.self, from: data)
            let reasoning = decoded.compactMap { if case .reasoning(let reasoning) = $0 { reasoning } else { nil } }
            #expect(reasoning.map(\.origin) == [.chatCompletions])

            let restored = LanguageModelSession(model: model, tools: [ReorderedWeatherTool()], transcript: decoded)
            _ = try await restored.respond(to: "And tomorrow?")

            let body = try #require(ToolCallHistoryURLProtocol.recordedBodies.last)
            expectReasoning(try toolCallMessage(in: body))
        }

        /// DeepSeek: with tools in the request, every earlier assistant message needs its
        /// `reasoning_content`, including ones without tool calls.
        @Test(arguments: [false, true])
        func responseReasoningIsReplayedOnTheNextTurn(streaming: Bool) async throws {
            ToolCallHistoryURLProtocol.reset(
                responses: streaming
                    ? [reasoningTextStream("Hello.", reasoning: "Greet them."), textStream("Done.")]
                    : [reasoningCompletion("Hello.", reasoning: "Greet them."), completion("Done.")]
            )
            let model = OpenAILanguageModel(
                apiKey: "test",
                model: "test",
                transport: ToolCallHistoryURLProtocol.makeSession()
            )
            let session = LanguageModelSession(model: model, tools: [ReorderedWeatherTool()])
            if streaming {
                for try await _ in session.streamResponse(to: "Hi") {}
                for try await _ in session.streamResponse(to: "Weather in Paris?") {}
            } else {
                _ = try await session.respond(to: "Hi")
                _ = try await session.respond(to: "Weather in Paris?")
            }

            let body = try #require(ToolCallHistoryURLProtocol.recordedBodies.last)
            let json = try #require(try JSONSerialization.jsonObject(with: body) as? [String: Any])
            let messages = try #require(json["messages"] as? [[String: Any]])
            let assistant = try #require(messages.first { $0["role"] as? String == "assistant" })
            #expect(assistant["reasoning_content"] as? String == "Greet them.")
        }

        /// Reasoning that no assistant message followed, as a turn that failed or was cancelled
        /// leaves it with `.preserveTranscript`, isn't sent with the next turn's answer:
        /// a prompt or instructions start anew.
        @Test(arguments: [
            Transcript.Entry.prompt(.init(segments: [.text(.init(content: "Again"))])),
            .instructions(.init(segments: [.text(.init(content: "Be brief."))], toolDefinitions: [])),
        ])
        func reasoningAFailedTurnLeftIsntSent(startingAnew: Transcript.Entry) async throws {
            ToolCallHistoryURLProtocol.reset(responses: [chatCompletion])
            let model = OpenAILanguageModel(
                apiKey: "test",
                model: "test",
                transport: ToolCallHistoryURLProtocol.makeSession()
            )
            let transcript = Transcript(entries: [
                .prompt(.init(segments: [.text(.init(content: "Hi"))])),
                .reasoning(
                    .init(
                        origin: .chatCompletions,
                        metadata: [
                            "reasoning_content": GeneratedContent("Left over."),
                            "host": GeneratedContent(try #require(model.baseURL.host)),
                        ],
                        segments: [.text(.init(content: "Left over."))]
                    )
                ),
                startingAnew,
                .response(.init(assetIDs: [], segments: [.text(.init(content: "Hello."))])),
            ])
            let session = LanguageModelSession(model: model, transcript: transcript)
            _ = try await session.respond(to: "How are you?")

            let body = try #require(ToolCallHistoryURLProtocol.recordedBodies.last)
            let json = try #require(try JSONSerialization.jsonObject(with: body) as? [String: Any])
            let messages = try #require(json["messages"] as? [[String: Any]])
            #expect(messages.contains { $0["role"] as? String == "assistant" })
            #expect(!messages.contains { $0["reasoning_content"] != nil }, "\(messages)")
        }

        /// Hosts disagree on the fields (Groq rejects `reasoning`, Mistral `reasoning_content`),
        /// so a transcript carried to another host replays its messages without them.
        @Test(arguments: [false, true])
        func reasoningGoesBackOnlyToTheHostThatWroteIt(sameHost: Bool) async throws {
            ToolCallHistoryURLProtocol.reset(responses: [
                reasoningToolCallCompletion(), completion("Sunny."), completion("Done."),
            ])
            let deepSeek = URL(string: "https://api.deepseek.com/v1/")!
            let first = OpenAILanguageModel(
                baseURL: deepSeek,
                apiKey: "test",
                model: "test",
                transport: ToolCallHistoryURLProtocol.makeSession()
            )
            let session = LanguageModelSession(model: first, tools: [ReorderedWeatherTool()])
            _ = try await session.respond(to: "Weather in Paris?")

            let next = OpenAILanguageModel(
                baseURL: sameHost ? deepSeek : URL(string: "https://api.groq.com/openai/v1/")!,
                apiKey: "test",
                model: "test",
                transport: ToolCallHistoryURLProtocol.makeSession()
            )
            let continued = LanguageModelSession(
                model: next,
                tools: [ReorderedWeatherTool()],
                transcript: session.transcript
            )
            _ = try await continued.respond(to: "And tomorrow?")

            let body = try #require(ToolCallHistoryURLProtocol.recordedBodies.last)
            let message = try toolCallMessage(in: body)
            if sameHost {
                expectReasoning(message)
            } else {
                #expect(message["reasoning"] == nil)
                #expect(message["reasoning_content"] == nil)
                #expect(message["reasoning_details"] == nil)
            }
        }

        @Test(arguments: [OpenAILanguageModel.APIVariant.chatCompletions, .responses], [false, true])
        func requestBodyKeysAreSortedAtEveryLevel(
            variant: OpenAILanguageModel.APIVariant,
            streaming: Bool
        ) async throws {
            let completed = responsesResponse.replacingOccurrences(of: "\n", with: " ")
            let responsesStream =
                #"data: {"type": "response.output_text.delta", "delta": "Done."}"# + "\n\n"
                + #"data: {"type": "response.completed", "response": \#(completed)}"# + "\n\n"
            let reply =
                switch (variant, streaming) {
                case (.chatCompletions, false): chatCompletion
                case (.chatCompletions, true): textStream("Done.")
                case (.responses, false): responsesResponse
                case (.responses, true): responsesStream
                }
            ToolCallHistoryURLProtocol.reset(responses: [reply])
            let model = OpenAILanguageModel(
                apiKey: "test",
                model: "test",
                apiVariant: variant,
                transport: ToolCallHistoryURLProtocol.makeSession()
            )
            var options = GenerationOptions()
            options[custom: OpenAILanguageModel.self] = .init(
                extraBody: [
                    "vendor_options": .object([
                        "zeta": .int(1),
                        "alpha": .object(["omega": .bool(true), "beta": .string("b")]),
                        "mu": .array([.object(["y": .null, "b": .double(0.5)])]),
                    ])
                ]
            )
            let session = LanguageModelSession(model: model, tools: [ReorderedWeatherTool()])
            if streaming {
                _ = try await session.streamResponse(to: "Weather in Paris?", options: options).collect()
            } else {
                _ = try await session.respond(to: "Weather in Paris?", options: options)
            }

            let body = try #require(ToolCallHistoryURLProtocol.recordedBodies.last)
            // The body has the nested objects whose key order the check covers.
            let json = try #require(try JSONSerialization.jsonObject(with: body) as? [String: Any])
            #expect(json["vendor_options"] is [String: Any])
            let tools = try #require(json["tools"] as? [[String: Any]])
            #expect(tools.count == 1)
            // Re-encoding the body with sorted keys changes no byte only if every object,
            // at every level, already has its keys sorted.
            let encoder = JSONEncoder()
            encoder.outputFormatting = .sortedKeys
            let sorted = try encoder.encode(try JSONDecoder().decode(JSONValue.self, from: body))
            #expect(String(decoding: body, as: UTF8.self) == String(decoding: sorted, as: UTF8.self))
        }

        @Test(arguments: Transcript.Reasoning.Origin.allCases.filter { $0 != .chatCompletions })
        func otherProvidersReasoningIsNotSent(origin: Transcript.Reasoning.Origin) async throws {
            ToolCallHistoryURLProtocol.reset(responses: [chatCompletion])
            let model = OpenAILanguageModel(
                apiKey: "test",
                model: "test",
                transport: ToolCallHistoryURLProtocol.makeSession()
            )
            var entries = Array(try transcript())
            entries.insert(
                .reasoning(
                    Transcript.Reasoning(
                        origin: origin,
                        segments: [.text(.init(content: "Thinking."))],
                        signature: Data("signature".utf8)
                    )
                ),
                at: 1
            )
            let session = LanguageModelSession(model: model, transcript: Transcript(entries: entries))
            _ = try await session.respond(to: "And tomorrow?")

            let body = try #require(ToolCallHistoryURLProtocol.recordedBodies.last)
            let message = try toolCallMessage(in: body)
            #expect(message["reasoning"] == nil)
            #expect(message["reasoning_content"] == nil)
            #expect(message["reasoning_details"] == nil)
        }

        // MARK: Streamed tool call deltas

        private func recordedToolCallIDs(in body: Data) throws -> (assistant: [String], tool: [String]) {
            let messages = try messages(in: body)
            let assistant = try toolCallMessage(in: body)
            let calls = try #require(assistant["tool_calls"] as? [[String: Any]])
            let assistantIDs = calls.compactMap { $0["id"] as? String }
            let toolIDs =
                messages
                .filter { $0["role"] as? String == "tool" }
                .compactMap { $0["tool_call_id"] as? String }
            return (assistantIDs, toolIDs)
        }

        private func transcriptToolCalls(in session: LanguageModelSession) -> [Transcript.ToolCall] {
            session.transcript.flatMap { entry -> [Transcript.ToolCall] in
                if case .toolCalls(let calls) = entry { Array(calls) } else { [] }
            }
        }

        @Test func streamedToolCallPreservesIDWhenContinuationDeltaSendsEmptyID() async throws {
            let stream =
                chunk(
                    #"{"role": "assistant", "tool_calls": [{"index": 0, "id": "call-1", "type": "function", "function": {"name": "getWeather", "arguments": "{\"unit\": \"celsius\","}}]}"#
                )
                + chunk(
                    #"{"tool_calls": [{"index": 0, "id": "", "type": "function", "function": {"name": "", "arguments": " \"city\": \"Paris\"}"}}]}"#
                )
                + chunk("{}", finish: #""tool_calls""#) + "data: [DONE]\n\n"
            ToolCallHistoryURLProtocol.reset(responses: [stream, textStream("Sunny."), textStream("Done.")])
            let model = OpenAILanguageModel(
                apiKey: "test",
                model: "test",
                transport: ToolCallHistoryURLProtocol.makeSession()
            )
            let session = LanguageModelSession(model: model, tools: [ReorderedWeatherTool()])
            for try await _ in session.streamResponse(to: "Weather in Paris?") {}
            for try await _ in session.streamResponse(to: "And tomorrow?") {}

            let bodies = ToolCallHistoryURLProtocol.recordedBodies
            try #require(bodies.count == 3)
            let inFlightIDs = try recordedToolCallIDs(in: bodies[1])
            let replayedIDs = try recordedToolCallIDs(in: bodies[2])
            #expect(inFlightIDs.assistant == ["call-1"])
            #expect(inFlightIDs.tool == ["call-1"])
            #expect(replayedIDs.assistant == ["call-1"])
            #expect(replayedIDs.tool == ["call-1"])
            #expect(transcriptToolCalls(in: session).map(\.id) == ["call-1"])
        }

        @Test func streamedToolCallDeltasWithoutIndexAreDecodedInOrder() async throws {
            let stream =
                chunk(
                    #"{"role": "assistant", "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "getWeather", "arguments": "{\"unit\": \"celsius\","}}]}"#
                )
                + chunk(
                    #"{"tool_calls": [{"function": {"arguments": " \"city\": \"Paris\"}"}}]}"#
                )
                + chunk(
                    #"{"tool_calls": [{"id": "call-2", "type": "function", "function": {"name": "getWeather", "arguments": "{\"unit\": \"celsius\","}}]}"#
                )
                + chunk(
                    #"{"tool_calls": [{"id": "", "function": {"arguments": " \"city\": \"London\"}"}}]}"#
                )
                + chunk("{}", finish: #""tool_calls""#) + "data: [DONE]\n\n"
            ToolCallHistoryURLProtocol.reset(responses: [stream, textStream("Sunny in both.")])
            let model = OpenAILanguageModel(
                apiKey: "test",
                model: "test",
                transport: ToolCallHistoryURLProtocol.makeSession()
            )
            let session = LanguageModelSession(model: model, tools: [ReorderedWeatherTool()])
            for try await _ in session.streamResponse(to: "Weather in Paris and London?") {}

            let bodies = ToolCallHistoryURLProtocol.recordedBodies
            try #require(bodies.count == 2)
            let ids = try recordedToolCallIDs(in: bodies[1])
            #expect(ids.assistant == ["call-1", "call-2"])
            #expect(ids.tool == ["call-1", "call-2"])
            let calls = transcriptToolCalls(in: session)
            #expect(calls.map(\.id) == ["call-1", "call-2"])
            #expect(try calls.map { try $0.arguments.value(String.self, forProperty: "city") } == ["Paris", "London"])
        }

        @Test func streamedIndexlessToolCallWithLateIDStaysOneCall() async throws {
            let stream =
                chunk(
                    #"{"role": "assistant", "tool_calls": [{"function": {"name": "getWeather", "arguments": "{\"unit\": \"celsius\", \"city\": \""}}]}"#
                )
                + chunk(#"{"tool_calls": [{"id": "A", "function": {"arguments": "Paris\"}"}}]}"#)
                + chunk("{}", finish: #""tool_calls""#) + "data: [DONE]\n\n"
            ToolCallHistoryURLProtocol.reset(responses: [stream, textStream("Sunny.")])
            let model = OpenAILanguageModel(
                apiKey: "test",
                model: "test",
                transport: ToolCallHistoryURLProtocol.makeSession()
            )
            let session = LanguageModelSession(model: model, tools: [ReorderedWeatherTool()])
            for try await _ in session.streamResponse(to: "Weather in Paris?") {}

            let bodies = ToolCallHistoryURLProtocol.recordedBodies
            try #require(bodies.count == 2)
            let ids = try recordedToolCallIDs(in: bodies[1])
            #expect(ids.assistant == ["A"])
            #expect(ids.tool == ["A"])
            let calls = transcriptToolCalls(in: session)
            #expect(calls.map(\.id) == ["A"])
            #expect(calls.map(\.toolName) == ["getWeather"])
            #expect(try calls.map { try $0.arguments.value(String.self, forProperty: "city") } == ["Paris"])
            let outputs = session.transcript.compactMap { entry -> Transcript.ToolOutput? in
                if case .toolOutput(let output) = entry { output } else { nil }
            }
            #expect(outputs.map(\.id) == ["A"])
        }

        @Test func streamedLateIDMatchingSeveralOpenCallsFailsBeforeAnyCallRuns() async throws {
            let stream =
                chunk(
                    #"{"role": "assistant", "tool_calls": [{"index": 0, "function": {"name": "getWeather", "arguments": "{\"unit\": \"celsius\", \"city\": \""}}]}"#
                )
                + chunk(
                    #"{"tool_calls": [{"index": 1, "function": {"name": "getWeather", "arguments": "{\"unit\": \"celsius\", \"city\": \""}}]}"#
                )
                + chunk(#"{"tool_calls": [{"id": "A", "function": {"arguments": "Paris\"}"}}]}"#)
                + chunk("{}", finish: #""tool_calls""#) + "data: [DONE]\n\n"
            ToolCallHistoryURLProtocol.reset(responses: [stream, textStream("Sunny.")])
            let model = OpenAILanguageModel(
                apiKey: "test",
                model: "test",
                transport: ToolCallHistoryURLProtocol.makeSession()
            )
            let session = LanguageModelSession(model: model, tools: [ReorderedWeatherTool()])
            await #expect(throws: LanguageModelSession.GenerationError.self) {
                for try await _ in session.streamResponse(to: "Weather in Paris?") {}
            }

            #expect(ToolCallHistoryURLProtocol.recordedBodies.count == 1)
            #expect(transcriptToolCalls(in: session).isEmpty)
        }

        @Test func streamedParallelToolCallsReusingTheSameIndexStaySeparate() async throws {
            let stream =
                chunk(
                    #"{"role": "assistant", "tool_calls": [{"index": 0, "id": "call-1", "type": "function", "function": {"name": "getWeather", "arguments": "{\"unit\": \"celsius\","}}]}"#
                )
                + chunk(
                    #"{"tool_calls": [{"index": 0, "function": {"arguments": " \"city\": \"Paris\"}"}}]}"#
                )
                + chunk(
                    #"{"tool_calls": [{"index": 0, "id": "call-2", "type": "function", "function": {"name": "getWeather", "arguments": "{\"unit\": \"celsius\","}}]}"#
                )
                + chunk(
                    #"{"tool_calls": [{"index": 0, "id": "", "function": {"arguments": " \"city\": \"London\"}"}}]}"#
                )
                + chunk("{}", finish: #""tool_calls""#) + "data: [DONE]\n\n"
            ToolCallHistoryURLProtocol.reset(responses: [stream, textStream("Sunny in both.")])
            let model = OpenAILanguageModel(
                apiKey: "test",
                model: "test",
                transport: ToolCallHistoryURLProtocol.makeSession()
            )
            let session = LanguageModelSession(model: model, tools: [ReorderedWeatherTool()])
            for try await _ in session.streamResponse(to: "Weather in Paris and London?") {}

            let bodies = ToolCallHistoryURLProtocol.recordedBodies
            try #require(bodies.count == 2)
            let ids = try recordedToolCallIDs(in: bodies[1])
            #expect(ids.assistant == ["call-1", "call-2"])
            #expect(ids.tool == ["call-1", "call-2"])
            let calls = transcriptToolCalls(in: session)
            #expect(calls.map(\.id) == ["call-1", "call-2"])
            #expect(try calls.map { try $0.arguments.value(String.self, forProperty: "city") } == ["Paris", "London"])
        }

        @Test func streamedToolCallsWithOneIDAtTwoIndexesStaySeparate() async throws {
            let stream =
                chunk(
                    #"{"role": "assistant", "tool_calls": [{"index": 0, "id": "getWeather", "type": "function", "function": {"name": "getWeather", "arguments": "{\"unit\": \"celsius\","}}]}"#
                )
                + chunk(
                    #"{"tool_calls": [{"index": 1, "id": "getWeather", "type": "function", "function": {"name": "getWeather", "arguments": "{\"unit\": \"celsius\","}}]}"#
                )
                + chunk(
                    #"{"tool_calls": [{"index": 0, "id": "getWeather", "function": {"arguments": " \"city\": \"Paris\"}"}}]}"#
                )
                + chunk(
                    #"{"tool_calls": [{"index": 1, "id": "getWeather", "function": {"arguments": " \"city\": \"London\"}"}}]}"#
                )
                + chunk("{}", finish: #""tool_calls""#) + "data: [DONE]\n\n"
            ToolCallHistoryURLProtocol.reset(responses: [stream, textStream("Sunny in both.")])
            let model = OpenAILanguageModel(
                apiKey: "test",
                model: "test",
                transport: ToolCallHistoryURLProtocol.makeSession()
            )
            let session = LanguageModelSession(model: model, tools: [ReorderedWeatherTool()])
            for try await _ in session.streamResponse(to: "Weather in Paris and London?") {}

            let calls = transcriptToolCalls(in: session)
            #expect(calls.map(\.toolName) == ["getWeather", "getWeather"])
            #expect(try calls.map { try $0.arguments.value(String.self, forProperty: "city") } == ["Paris", "London"])
        }

        // An index that differs decides, even if the name or the ID of the second call comes later.
        @Test(arguments: [
            [
                #"{"index": 0, "id": "X", "function": {"name": "getWeather", "arguments": "<Paris>"}}"#,
                #"{"index": 1, "id": "X", "function": {"arguments": ""}}"#,
                #"{"index": 1, "function": {"name": "getWeather", "arguments": "<London>"}}"#,
            ],
            [
                #"{"index": 0, "function": {"name": "getWeather", "arguments": ""}}"#,
                #"{"index": 1, "function": {"name": "getWeather", "arguments": ""}}"#,
                #"{"index": 0, "id": "X", "function": {"arguments": "<Paris>"}}"#,
                #"{"index": 1, "id": "X", "function": {"arguments": "<London>"}}"#,
            ],
        ])
        func streamedToolCallsWithOneIDStaySeparateWhenAPartComesLater(deltas: [String]) async throws {
            let calls = try await streamedWeatherCalls(deltas)
            #expect(calls.map(\.toolName) == ["getWeather", "getWeather"])
            #expect(try calls.map { try $0.arguments.value(String.self, forProperty: "city") } == ["Paris", "London"])
        }

        // Some servers send every call at index 0, so there the ID decides.
        @Test func streamedPartsOfCallsAtOneIndexFollowTheirIDs() async throws {
            let calls = try await streamedWeatherCalls([
                #"{"index": 0, "id": "X", "function": {"arguments": ""}}"#,
                #"{"index": 0, "function": {"name": "getWeather", "arguments": ""}}"#,
                #"{"index": 0, "id": "Y", "function": {"name": "getWeather", "arguments": ""}}"#,
                #"{"index": 0, "id": "X", "function": {"arguments": "<Paris>"}}"#,
                #"{"index": 0, "id": "Y", "function": {"arguments": "<London>"}}"#,
            ])
            #expect(calls.map(\.id) == ["X", "Y"])
            #expect(try calls.map { try $0.arguments.value(String.self, forProperty: "city") } == ["Paris", "London"])
        }

        /// Returns the calls that a session records from streamed parts,
        /// where `<City>` stands for the arguments for that city.
        private func streamedWeatherCalls(_ deltas: [String]) async throws -> [Transcript.ToolCall] {
            let stream = deltas.map { delta in
                let delta = ["Paris", "London"].reduce(delta) { delta, city in
                    delta.replacingOccurrences(of: "<\(city)>", with: weatherArguments(city))
                }
                return chunk(#"{"tool_calls": [\#(delta)]}"#)
            }
            ToolCallHistoryURLProtocol.reset(responses: [
                stream.joined() + chunk("{}", finish: #""tool_calls""#) + "data: [DONE]\n\n",
                textStream("Sunny in both."),
            ])
            let model = OpenAILanguageModel(
                apiKey: "test",
                model: "test",
                transport: ToolCallHistoryURLProtocol.makeSession()
            )
            let session = LanguageModelSession(model: model, tools: [ReorderedWeatherTool()])
            for try await _ in session.streamResponse(to: "Weather in Paris and London?") {}
            return transcriptToolCalls(in: session)
        }

        private func weatherArguments(_ city: String) -> String {
            #"{\"unit\": \"celsius\", \"city\": \"\#(city)\"}"#
        }

        @Test(arguments: [false, true], [false, true])
        func aProfileKeepsTheOutputsOfCallsThatShareAnID(streaming: Bool, edits: Bool) async throws {
            let calls = ["Paris", "London"].enumerated().map { index, city in
                #"{"index": \#(index), "id": "X", "type": "function", "function": {"name": "getCityWeather", "arguments": "\#(weatherArguments(city))"}}"#
            }.joined(separator: ", ")
            let round =
                streaming
                ? chunk(#"{"tool_calls": [\#(calls)]}"#) + chunk("{}", finish: #""tool_calls""#) + "data: [DONE]\n\n"
                : """
                {"id": "c", "object": "chat.completion", "created": 0, "model": "test",
                 "choices": [{"index": 0, "finish_reason": "tool_calls",
                   "message": {"role": "assistant", "content": null, "tool_calls": [\(calls)]}}]}
                """
            ToolCallHistoryURLProtocol.reset(
                responses: streaming
                    ? [round, textStream("Done."), textStream("Bye.")]
                    : [round, completion("Done."), completion("Bye.")]
            )
            let model = OpenAILanguageModel(
                apiKey: "test",
                model: "test",
                transport: ToolCallHistoryURLProtocol.makeSession()
            )
            let session = LanguageModelSession(
                profile: LanguageModelSession.Profile { CityWeatherTool() }
                    .model(model)
                    .onPrompt { _ in
                        guard edits, let properties = SessionPropertyBinding.values else { return }
                        properties.history = Transcript.HistoryView(
                            properties.history.map { entry in
                                guard case .toolOutput(var output) = entry,
                                    case .text(let text)? = output.segments.first, text.content == "London: sunny"
                                else { return entry }
                                output.segments = [.text(.init(content: "London: edited"))]
                                return .toolOutput(output)
                            }
                        )
                    }
            )
            if streaming {
                for try await _ in session.streamResponse(to: "Weather in Paris and London?") {}
                for try await _ in session.streamResponse(to: "Thanks") {}
            } else {
                _ = try await session.respond(to: "Weather in Paris and London?")
                _ = try await session.respond(to: "Thanks")
            }

            let bodies = ToolCallHistoryURLProtocol.recordedBodies
            try #require(bodies.count == 3)
            let outputs = try bodies.dropFirst().map { body in
                try messages(in: body).filter { $0["role"] as? String == "tool" }.compactMap {
                    $0["content"] as? String
                }
            }
            #expect(outputs[0] == ["Paris: sunny", "London: sunny"])
            #expect(outputs[1] == ["Paris: sunny", edits ? "London: edited" : "London: sunny"])
        }

        @Test func streamedIndexedToolCallsAreOrderedByIndex() async throws {
            let stream =
                chunk(
                    #"{"role": "assistant", "tool_calls": [{"index": 1, "id": "call-2", "type": "function", "function": {"name": "getWeather", "arguments": "{\"unit\": \"celsius\", \"city\": \"London\"}"}}]}"#
                )
                + chunk(
                    #"{"tool_calls": [{"index": 0, "id": "call-1", "type": "function", "function": {"name": "getWeather", "arguments": "{\"unit\": \"celsius\", \"city\": \"Paris\"}"}}]}"#
                )
                + chunk("{}", finish: #""tool_calls""#) + "data: [DONE]\n\n"
            ToolCallHistoryURLProtocol.reset(responses: [stream, textStream("Sunny in both.")])
            let model = OpenAILanguageModel(
                apiKey: "test",
                model: "test",
                transport: ToolCallHistoryURLProtocol.makeSession()
            )
            let session = LanguageModelSession(model: model, tools: [ReorderedWeatherTool()])
            for try await _ in session.streamResponse(to: "Weather in Paris and London?") {}

            let bodies = ToolCallHistoryURLProtocol.recordedBodies
            try #require(bodies.count == 2)
            let ids = try recordedToolCallIDs(in: bodies[1])
            #expect(ids.assistant == ["call-1", "call-2"])
            #expect(ids.tool == ["call-1", "call-2"])
        }

        @Test(arguments: [false, true])
        func emptyToolCallIDReceivesGeneratedFallbackID(streaming: Bool) async throws {
            let emptyIDCompletion = """
                {"id": "c", "object": "chat.completion", "created": 0, "model": "test",
                 "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {"role": "assistant", "content": null,
                   "tool_calls": [{"id": "", "type": "function",
                                   "function": {"name": "getWeather", "arguments": "\(toolCallArguments)"}}]}}]}
                """
            let emptyIDStream =
                chunk(
                    #"{"role": "assistant", "tool_calls": [{"index": 0, "id": "", "type": "function", "function": {"name": "getWeather", "arguments": "\#(toolCallArguments)"}}]}"#
                )
                + chunk("{}", finish: #""tool_calls""#) + "data: [DONE]\n\n"
            ToolCallHistoryURLProtocol.reset(
                responses: streaming
                    ? [emptyIDStream, textStream("Sunny.")]
                    : [emptyIDCompletion, completion("Sunny.")]
            )
            let model = OpenAILanguageModel(
                apiKey: "test",
                model: "test",
                transport: ToolCallHistoryURLProtocol.makeSession()
            )
            let session = LanguageModelSession(model: model, tools: [ReorderedWeatherTool()])
            if streaming {
                for try await _ in session.streamResponse(to: "Weather in Paris?") {}
            } else {
                _ = try await session.respond(to: "Weather in Paris?")
            }

            let bodies = ToolCallHistoryURLProtocol.recordedBodies
            try #require(bodies.count == 2)
            let ids = try recordedToolCallIDs(in: bodies[1])
            try #require(ids.assistant.count == 1)
            let generatedID = ids.assistant[0]
            #expect(!generatedID.isEmpty)
            #expect(ids.tool == [generatedID])
            #expect(transcriptToolCalls(in: session).map(\.id) == [generatedID])
        }
    }

    private struct OpenAIReasoningProfile: LanguageModelSession.DynamicProfile {
        let model: OpenAILanguageModel
        let completed: Locked<Bool>
        let callbacks: Locked<[Bool]>

        var body: some LanguageModelSession.DynamicProfile {
            let beforeTool = completed.withLock { !$0 }
            return LanguageModelSession.Profile { ReorderedWeatherTool() }
                .model(model)
                .onReasoning { _ in callbacks.withLock { $0.append(beforeTool) } }
                .onToolOutput { _, _ in completed.withLock { $0 = true } }
        }
    }

    /// Writes its arguments in the opposite order from its schema, like models often do, so
    /// the raw arguments and the decoded-and-re-encoded ones differ.
    private struct ReorderedWeatherTool: Tool {
        let name = "getWeather"
        let description = "Weather for a city"

        @Generable
        struct Arguments {
            var city: String
            var unit: String
        }

        func call(arguments: Arguments) async throws -> String { "Sunny" }
    }

    /// Returns an output that names the city, so the outputs of two calls differ.
    private struct CityWeatherTool: Tool {
        let name = "getCityWeather"
        let description = "Weather for a city"

        func call(arguments: ReorderedWeatherTool.Arguments) async throws -> String { "\(arguments.city): sunny" }
    }

    /// A `URLProtocol` with its own queue of JSON responses,
    /// so this suite doesn't share state with suites that run in parallel.
    @Generable
    private struct Greeting {
        let text: String
    }

    private final class ToolCallHistoryURLProtocol: URLProtocol {
        private struct State: Sendable {
            var pending: [String] = []
            var recordedBodies: [Data] = []
        }

        private static let state = Locked(State())

        static func reset(responses: [String]) {
            state.withLock { $0 = State(pending: responses) }
        }

        static var recordedBodies: [Data] {
            state.withLock { $0.recordedBodies }
        }

        static func makeSession() -> URLSession {
            let configuration = URLSessionConfiguration.ephemeral
            configuration.protocolClasses = [ToolCallHistoryURLProtocol.self]
            return URLSession(configuration: configuration)
        }

        override class func canInit(with request: URLRequest) -> Bool { true }

        override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

        override func startLoading() {
            // URLSession moves `httpBody` to `httpBodyStream` before the protocol sees the request.
            let body = request.httpBody ?? request.httpBodyStream.map(Self.readAll) ?? Data()
            let next = Self.state.withLock { state -> String? in
                state.recordedBodies.append(body)
                return state.pending.isEmpty ? nil : state.pending.removeFirst()
            }
            guard let next, let url = request.url else {
                client?.urlProtocol(self, didFailWithError: URLError(.resourceUnavailable))
                return
            }
            let response = HTTPURLResponse(
                url: url,
                statusCode: 200,
                httpVersion: "HTTP/1.1",
                headerFields: ["Content-Type": next.hasPrefix("data:") ? "text/event-stream" : "application/json"]
            )!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: Data(next.utf8))
            client?.urlProtocolDidFinishLoading(self)
        }

        override func stopLoading() {}

        private static func readAll(_ stream: InputStream) -> Data {
            stream.open()
            defer { stream.close() }
            var data = Data()
            var buffer = [UInt8](repeating: 0, count: 4096)
            while true {
                let read = stream.read(&buffer, maxLength: buffer.count)
                guard read > 0 else { break }
                data.append(buffer, count: read)
            }
            return data
        }
    }
#endif
