import Foundation
import Testing

@_spi(Compatibility) @testable import AnyLanguageModel

#if MLX
    import CoreImage
    import ImageIO
    import class MLX.MLXArray
    import enum MLXLMCommon.Chat
    import struct MLXLMCommon.DefaultMessageGenerator
    import struct MLXLMCommon.LMInput
    import enum MLXLMCommon.OnyxReasoningProtocol
    import struct MLXLMCommon.ReasoningConfig
    import struct MLXLMCommon.ToolCall

    let shouldRunMLXTests = {
        // Enable when explicitly requested via environment variable
        if ProcessInfo.processInfo.environment["ENABLE_MLX_TESTS"] != nil {
            return true
        }

        // Skip in CI environments
        if ProcessInfo.processInfo.environment["CI"] != nil {
            return false
        }

        // Skip unless Hugging Face API token is provided
        if ProcessInfo.processInfo.environment["HF_TOKEN"] == nil {
            return false
        }

        // Enable when running with Xcode/xcodebuild
        if ProcessInfo.processInfo.environment["XCTestConfigurationFilePath"] != nil {
            return true
        }

        // Skip by default when running with swift test
        return false
    }()

    @Suite("MLXLanguageModel", .enabled(if: shouldRunMLXTests), .serialized)
    struct MLXLanguageModelTests {
        // Qwen3-0.6B is a small model that supports tool calling
        let model = MLXLanguageModel(
            modelId: "mlx-community/Qwen3-0.6B-4bit",
            directory: ProcessInfo.processInfo.environment["MLX_MODEL_DIRECTORY"].map { URL(fileURLWithPath: $0) }
        )
        let visionModel = MLXLanguageModel(modelId: "mlx-community/Qwen2-VL-2B-Instruct-4bit")
        // Text generation has no default token limit, and a model that never emits an end token
        // would keep generating. Bound every response so that one can't stall the suite.
        let boundedOptions = GenerationOptions(maximumResponseTokens: 512)

        /// Turns off Qwen3's thinking through its chat template.
        /// A thought goes to a reasoning entry and not to the response content,
        /// so a small token limit can end before the model writes an answer.
        private func withoutThinking(_ options: GenerationOptions) -> GenerationOptions {
            var options = options
            var custom = MLXLanguageModel.CustomGenerationOptions.default
            custom.additionalContext = ["enable_thinking": .bool(false)]
            options[custom: MLXLanguageModel.self] = custom
            return options
        }

        @Test func availabilityBecomesAvailableAfterSuccessfulLoad() async throws {
            await model.removeFromCache()

            #expect(model.availability == .unavailable(.notLoaded))
            #expect(model.isAvailable == false)

            let session = LanguageModelSession(model: model)
            let response = try await session.respond(to: "Say hello", options: boundedOptions)
            attachResponse(response)
            #expect(!response.content.isEmpty)

            #expect(model.availability == .available)
            #expect(model.isAvailable == true)
        }

        /// A cancelled request throws, and no response goes into the transcript.
        @Test func cancellationBeforeGenerationThrows() async throws {
            let session = LanguageModelSession(model: model)
            let task = Task {
                try await session.respond(to: "Say hello", options: boundedOptions)
            }
            task.cancel()
            await #expect(throws: CancellationError.self) { try await task.value }
            #expect(
                !session.transcript.contains { entry in
                    if case .response = entry { true } else { false }
                }
            )
        }

        @Test func cancellationDuringGenerationThrows() async throws {
            let session = LanguageModelSession(model: model)
            // Load the model first, so that the cancellation comes during generation.
            _ = try await LanguageModelSession(model: model).respond(to: "Say hello", options: boundedOptions)
            let task = Task {
                try await session.respond(
                    to: "Count from 1 to 1000, one number per line.",
                    options: GenerationOptions(maximumResponseTokens: 4000)
                )
            }
            try await Task.sleep(for: .milliseconds(500))
            task.cancel()
            await #expect(throws: CancellationError.self) { try await task.value }
            #expect(
                !session.transcript.contains { entry in
                    if case .response = entry { true } else { false }
                }
            )
        }

        @Test func basicResponse() async throws {
            let session = LanguageModelSession(model: model)

            let response = try await session.respond(to: "Say hello", options: boundedOptions)
            attachResponse(response)
            #expect(!response.content.isEmpty)
        }

        @Test func streamingResponse() async throws {
            let session = LanguageModelSession(model: model)

            let stream = session.streamResponse(to: "Count to 5", options: boundedOptions)
            var chunks: [String] = []

            for try await response in stream {
                chunks.append(response.content)
            }

            #expect(!chunks.isEmpty)
        }

        // Text-only processors return rank-1 tokens; some VLM processors return `[1, L]`.
        // This test needs no model, but it stays in this gated suite:
        // creating an `MLXArray` loads the Metal library, which `swift build` doesn't produce.
        @Test(arguments: [[6], [1, 6]])
        func droppingCachedPrefixKeepsLeadingAxes(shape: [Int]) {
            let text = LMInput.Text(
                tokens: MLXArray([Int32](0 ..< 6), shape),
                mask: MLXArray([Int32](repeating: 1, count: 6), shape)
            )
            let remaining = MLXLanguageModel.droppingCachedPrefix(of: text, count: 4)
            #expect(remaining.tokens.shape == shape.dropLast() + [2])
            #expect(remaining.tokens.asArray(Int32.self) == [4, 5])
            #expect(remaining.mask?.shape == shape.dropLast() + [2])
        }

        @Test func prewarmedCacheIsReused() async throws {
            let options = withoutThinking(GenerationOptions(sampling: .greedy, maximumResponseTokens: 16))
            let session = LanguageModelSession(
                model: model,
                instructions: "You are a terse assistant. Answer in one short sentence."
            )
            await model.prewarmSessionCache(for: session)

            // Output isn't compared with a fresh session's:
            // evaluating the prompt in two chunks changes logits slightly,
            // which can change greedy output after several tokens.
            let response = try await session.respond(to: "Name three primary colors.", options: options)
            attachResponse(response)
            #expect(response.usage.input.cachedTokenCount > 0)
            #expect(!response.content.isEmpty)
        }

        @Test func continuationStateIsKeptWithTheSessionCache() async throws {
            // Qwen3-VL needs the model state from the request that filled the cache to continue it.
            let model = MLXLanguageModel(modelId: "mlx-community/Qwen3-VL-2B-Instruct-4bit")
            let options = GenerationOptions(sampling: .greedy, maximumResponseTokens: 8)
            let session = LanguageModelSession(model: model)
            let first = try await session.respond(to: "Name three primary colors.", options: options)
            attachResponse(first, "first")
            let response = try await session.respond(to: "Which of those is your favorite?", options: options)
            attachResponse(response)
            #expect(response.usage.input.cachedTokenCount > 0)
            #expect(!response.content.isEmpty)
        }

        @Test func continuationStateIsKeptWithAPrewarmedCache() async throws {
            let model = MLXLanguageModel(modelId: "mlx-community/Qwen3-VL-2B-Instruct-4bit")
            let options = GenerationOptions(sampling: .greedy, maximumResponseTokens: 8)
            let session = LanguageModelSession(
                model: model,
                instructions: "You are a terse assistant. Answer in one short sentence."
            )
            await model.prewarmSessionCache(for: session)
            let response = try await session.respond(to: "Name three primary colors.", options: options)
            attachResponse(response)
            #expect(response.usage.input.cachedTokenCount > 0)
            #expect(!response.content.isEmpty)
        }

        @Test func tokenUsageAndCacheReuse() async throws {
            let options = GenerationOptions(sampling: .greedy, maximumResponseTokens: 8)
            let session = LanguageModelSession(model: model)
            let first = try await session.respond(to: "Say hello.", options: options)
            attachResponse(first, "first")
            #expect(first.usage.input.totalTokenCount > 0)
            #expect(first.usage.input.cachedTokenCount == 0)
            #expect(first.usage.output.totalTokenCount > 0)
            #expect(first.usage.output.totalTokenCount <= 8)

            let second = try await session.respond(to: "Say goodbye.", options: options)
            attachResponse(second, "second")
            #expect(second.usage.input.cachedTokenCount == first.usage.input.totalTokenCount)
            #expect(second.usage.input.totalTokenCount > second.usage.input.cachedTokenCount)
            #expect(session.usage.totalTokenCount == first.usage.totalTokenCount + second.usage.totalTokenCount)

            let fresh = LanguageModelSession(model: model)
            var snapshots: [LanguageModelSession.ResponseStream<String>.Snapshot] = []
            for try await snapshot in fresh.streamResponse(to: "Say hello.", options: options) {
                snapshots.append(snapshot)
            }
            let final = try #require(snapshots.last)
            #expect(final.usage == first.usage)
            #expect(final.content == first.content)
            #expect(fresh.usage == final.usage)
            #expect(snapshots.count >= 2)
            #expect(snapshots.dropLast().last?.rawContent == final.rawContent)
            // The usage arrives with the last token, and the final round's reasoning after it.
            // Qwen3 reasons through all 8 tokens, so its last two snapshots both have the usage.
            let reasoned = final.transcriptEntries.contains { if case .reasoning = $0 { true } else { false } }
            #expect(snapshots.dropLast().last?.usage == (reasoned ? final.usage : .zero))
        }

        @Test func sessionCacheReuseMatchesFreshSession() async throws {
            // The second turn reuses the first turn's cache,
            // so it should match a fresh session with the same history.
            let options = GenerationOptions(sampling: .greedy, maximumResponseTokens: 48)
            let session = LanguageModelSession(model: model)
            let first = try await session.respond(to: "Name three primary colors.", options: options)
            attachResponse(first, "first")
            let history = session.transcript
            let reused = try await session.respond(to: "Which of those is your favorite?", options: options)
            attachResponse(reused, "reused")
            #expect(reused.usage.input.cachedTokenCount > 0)

            let fresh = try await LanguageModelSession(model: model, transcript: history)
                .respond(to: "Which of those is your favorite?", options: options)
            attachResponse(fresh, "fresh")
            #expect(fresh.usage.input.cachedTokenCount == 0)
            #expect(reused.content == fresh.content)
        }

        @Test func tokenUsageStructuredResponseStreamParity() async throws {
            let options = GenerationOptions(sampling: .greedy, maximumResponseTokens: 16)
            let response = try await LanguageModelSession(model: model).respond(
                to: "Return true.",
                generating: Bool.self,
                options: options
            )
            attachResponse(response)
            let session = LanguageModelSession(model: model)
            let streamed = try await session.streamResponse(
                to: "Return true.",
                generating: Bool.self,
                options: options
            ).collect()
            #expect(response.usage.input.totalTokenCount > 0)
            #expect(response.usage.output.totalTokenCount > 0)
            #expect(response.usage.input.cachedTokenCount == 0)
            #expect(streamed.content == response.content)
            #expect(streamed.usage == response.usage)
            #expect(session.usage == streamed.usage)

            let withoutSchema = try await LanguageModelSession(model: model).respond(
                to: "Return true.",
                generating: Bool.self,
                includeSchemaInPrompt: false,
                options: options
            )
            attachResponse(withoutSchema, "withoutSchema")
            #expect(response.usage.input.totalTokenCount > withoutSchema.usage.input.totalTokenCount)
        }

        @Test func tokenUsageSurvivesToolStopAndFailure() async throws {
            var options = GenerationOptions(sampling: .greedy, maximumResponseTokens: 512)
            var custom = MLXLanguageModel.CustomGenerationOptions.default
            custom.additionalContext = ["enable_thinking": .bool(false)]
            options[custom: MLXLanguageModel.self] = custom
            let prompt = "Use getWeather to get the weather in San Francisco."
            let stopped = LanguageModelSession(model: model, tools: [WeatherTool()])
            stopped.toolExecutionDelegate = UsageStopDelegate()
            let response = try await stopped.respond(to: prompt, options: options)
            attachResponse(response)
            #expect(response.transcriptEntries.contains { if case .toolCalls = $0 { true } else { false } })
            #expect(response.usage.input.totalTokenCount > 0)
            #expect(response.usage.output.totalTokenCount > 0)

            let streamed = LanguageModelSession(model: model, tools: [WeatherTool()])
            streamed.toolExecutionDelegate = UsageStopDelegate()
            let collected = try await streamed.streamResponse(to: prompt, options: options).collect()
            #expect(collected.usage == response.usage)
            #expect(streamed.usage == response.usage)

            let completed = LanguageModelSession(model: model, tools: [WeatherTool()])
            var reportedRounds: [LanguageModelSession.Usage] = []
            var lastSnapshot: LanguageModelSession.ResponseStream<String>.Snapshot?
            for try await snapshot in completed.streamResponse(to: prompt, options: options) {
                if snapshot.usage != .zero, snapshot.usage != reportedRounds.last {
                    reportedRounds.append(snapshot.usage)
                }
                lastSnapshot = snapshot
            }
            // A snapshot reports its latest request's usage, and the session counts every request.
            #expect(reportedRounds.count == 2)
            #expect(reportedRounds.first == response.usage)
            let final = try #require(reportedRounds.last)
            var total = response.usage
            total.add(final)
            #expect(lastSnapshot?.requests.total == total)
            #expect(completed.usage == total)
            let fullResponse = try await LanguageModelSession(model: model, tools: [WeatherTool()]).respond(
                to: prompt,
                options: options
            )
            attachResponse(fullResponse, "fullResponse")
            #expect(fullResponse.usage == final)
            #expect(fullResponse.requests.total == total)

            let failing = LanguageModelSession(model: model, tools: [UsageFailingWeatherTool()])
            await #expect(throws: LanguageModelSession.ToolCallError.self) {
                try await failing.streamResponse(to: prompt, options: options).collect()
            }
            #expect(failing.usage == response.usage)
        }

        private struct UsageStopDelegate: ToolExecutionDelegate {
            func toolCallDecision(for toolCall: Transcript.ToolCall, in session: LanguageModelSession) async
                -> ToolExecutionDecision
            {
                .stop
            }
        }

        private struct UsageFailingWeatherTool: Tool {
            let name = WeatherTool().name
            let description = WeatherTool().description
            struct Failure: Error {}
            func call(arguments: WeatherTool.Arguments) async throws -> String { throw Failure() }
        }

        @Test func multiTurnSameSession() async throws {
            let session = LanguageModelSession(model: model)
            let first = try await session.respond(to: "Say hello in one sentence.", options: boundedOptions)
            attachResponse(first, "first")
            #expect(!first.content.isEmpty)

            let second = try await session.respond(
                to: "Now answer with one more short sentence.",
                options: boundedOptions
            )
            attachResponse(second, "second")
            #expect(!second.content.isEmpty)
        }

        @Test func rejectsConcurrentRequestsForSameSession() async throws {
            let session = LanguageModelSession(model: model)
            let stream = session.streamResponse(
                to: "Count from 1 to 400 with one number per line.",
                options: .init(maximumResponseTokens: 256)
            )

            do {
                _ = try await session.respond(to: "This concurrent request should fail.")
                Issue.record("Expected concurrent request to throw.")
            } catch let error as LanguageModelSession.GenerationError {
                switch error {
                case .concurrentRequests:
                    break
                default:
                    Issue.record("Expected .concurrentRequests, got \(error)")
                }
            } catch {
                Issue.record("Expected GenerationError.concurrentRequests, got \(error)")
            }

            for try await _ in stream {
                break
            }
        }

        @Test func withGenerationOptions() async throws {
            let session = LanguageModelSession(model: model)

            let options = withoutThinking(
                GenerationOptions(
                    temperature: 0.7,
                    maximumResponseTokens: 32
                )
            )

            let response = try await session.respond(
                to: "Tell me a fact",
                options: options
            )
            attachResponse(response)
            #expect(!response.content.isEmpty)
        }

        @Test(arguments: [false, true])
        func toolRoundsKeepOneEntry(_ streaming: Bool) async throws {
            // Smaller models stop after the first tool round.
            try await expectOneEntryForEachToolRound(
                model: MLXLanguageModel(modelId: "mlx-community/Qwen3-4B-4bit"),
                streaming: streaming,
                prompt: "Open the front door. /no_think",
                options: GenerationOptions(sampling: .greedy, maximumResponseTokens: 512)
            )
        }

        @Test(arguments: [false, true])
        func stoppedToolRoundKeepsItsEntry(_ streaming: Bool) async throws {
            try await expectStoppedToolRoundKeepsItsEntry(
                model: MLXLanguageModel(modelId: "mlx-community/Qwen3-4B-4bit"),
                streaming: streaming,
                prompt: "Open the front door. /no_think",
                options: GenerationOptions(sampling: .greedy, maximumResponseTokens: 512)
            )
        }

        @Test func withTools() async throws {
            let weatherTool = spy(on: WeatherTool())
            let session = LanguageModelSession(
                model: model,
                tools: [weatherTool],
                instructions: "You are a helpful assistant. Use available tools when needed."
            )

            let response = try await session.respond(
                to: "How's the weather in San Francisco?",
                options: GenerationOptions(sampling: .greedy, maximumResponseTokens: 512)
            )
            attachResponse(response)

            var foundToolOutput = false
            for case let .toolOutput(toolOutput) in response.transcriptEntries {
                #expect(!toolOutput.id.isEmpty)
                #expect(toolOutput.toolName == weatherTool.name)
                foundToolOutput = true
            }
            #expect(foundToolOutput)
            #expect(response.usage.input.totalTokenCount > 0)
            #expect(response.usage.output.totalTokenCount > 0)
            // The response reports its final request's usage, and the session counts every request.
            #expect(session.usage == response.requests.total)
            #expect(session.usage.input.totalTokenCount > response.usage.input.totalTokenCount)

            let calls = await weatherTool.calls
            #expect(calls.count >= 1)
            if let first = calls.first {
                #expect(first.arguments.city.contains("San Francisco"))
            }
        }

        @Test func streamingWithTools() async throws {
            let weatherTool = spy(on: WeatherTool())
            let session = LanguageModelSession(
                model: model,
                tools: [weatherTool],
                instructions: "You are a helpful assistant. Use available tools when needed."
            )

            let stream = session.streamResponse(
                to: "How's the weather in San Francisco?",
                options: GenerationOptions(sampling: .greedy, maximumResponseTokens: 512)
            )

            // Iterate the stream, keeping the last snapshot as the final state.
            var snapshotCount = 0
            var lastSnapshot: LanguageModelSession.ResponseStream<String>.Snapshot?
            for try await snapshot in stream {
                snapshotCount += 1
                lastSnapshot = snapshot
            }

            // The stream yielded incremental snapshots and produced text.
            #expect(snapshotCount >= 1)
            #expect(!(lastSnapshot?.content.isEmpty ?? true))

            // The tool actually executed.
            let calls = await weatherTool.calls
            #expect(calls.count >= 1)
            if let first = calls.first {
                #expect(first.arguments.city.contains("San Francisco"))
            }

            // Tool activity surfaces through the stream's transcript entries.
            var foundToolOutput = false
            for case let .toolOutput(toolOutput) in lastSnapshot?.transcriptEntries ?? [] {
                #expect(!toolOutput.id.isEmpty)
                #expect(toolOutput.toolName == weatherTool.name)
                foundToolOutput = true
            }
            #expect(foundToolOutput)
            #expect((lastSnapshot?.usage.input.totalTokenCount ?? 0) > 0)
            #expect((lastSnapshot?.usage.output.totalTokenCount ?? 0) > 0)
            // The snapshot reports its latest request's usage, and the session counts every request.
            #expect(session.usage == lastSnapshot?.requests.total)
            #expect(session.usage.input.totalTokenCount > (lastSnapshot?.usage.input.totalTokenCount ?? 0))
        }

        @Test(arguments: [false, true])
        func structuredResponseWithTools(_ streaming: Bool) async throws {
            let weatherTool = spy(on: WeatherTool())
            let session = LanguageModelSession(
                model: model,
                tools: [weatherTool],
                instructions: "You are a helpful assistant. Use available tools when needed."
            )
            let prompt = "How's the weather in San Francisco?"
            let options = GenerationOptions(sampling: .greedy, maximumResponseTokens: 512)

            let response =
                try await streaming
                ? session.streamResponse(to: prompt, generating: WeatherReport.self, options: options).collect()
                : session.respond(to: prompt, generating: WeatherReport.self, options: options)
            attachResponse(response)

            let calls = await weatherTool.calls
            #expect(calls.count >= 1)
            #expect(response.transcriptEntries.contains { if case .toolOutput = $0 { true } else { false } })
            // The temperature comes only from the tool's output.
            #expect(response.content.temperatureFahrenheit == 72)
        }

        @Test(arguments: [false, true])
        func structuredResponseStoppedByDelegate(_ streaming: Bool) async throws {
            let weatherTool = spy(on: WeatherTool())
            let session = LanguageModelSession(
                model: model,
                tools: [weatherTool],
                instructions: "You are a helpful assistant. Use available tools when needed."
            )
            session.toolExecutionDelegate = StopToolExecutionDelegate()
            let prompt = "How's the weather in San Francisco?"
            let options = GenerationOptions(sampling: .greedy, maximumResponseTokens: 512)

            do {
                _ =
                    try await streaming
                    ? session.streamResponse(to: prompt, generating: WeatherReport.self, options: options).collect()
                    : session.respond(to: prompt, generating: WeatherReport.self, options: options)
                Issue.record("Expected LanguageModelSession.ToolExecutionStopped")
            } catch let error as LanguageModelSession.ToolExecutionStopped {
                #expect(error.provider == "MLX")
                let calls = error.transcriptEntries.flatMap { entry -> [Transcript.ToolCall] in
                    if case .toolCalls(let calls) = entry { Array(calls) } else { [] }
                }
                #expect(calls.contains { $0.toolName == weatherTool.name })
                #expect(!error.transcriptEntries.contains { if case .toolOutput = $0 { true } else { false } })
            }
            #expect(await weatherTool.calls.isEmpty)
            // The session keeps only the prompt.
            #expect(session.transcript.count == 2)
        }

        /// An array can be empty, so a stopped response of an array type
        /// ends with an empty array and the tool calls that the delegate stopped.
        @Test(arguments: [false, true])
        func arrayResponseStoppedByDelegate(_ streaming: Bool) async throws {
            let weatherTool = spy(on: WeatherTool())
            let session = LanguageModelSession(
                model: model,
                tools: [weatherTool],
                instructions: "You are a helpful assistant. Use available tools when needed."
            )
            session.toolExecutionDelegate = StopToolExecutionDelegate()
            let prompt = "How's the weather in San Francisco?"
            let options = GenerationOptions(sampling: .greedy, maximumResponseTokens: 512)

            let response =
                try await streaming
                ? session.streamResponse(to: prompt, generating: [WeatherReport].self, options: options).collect()
                : session.respond(to: prompt, generating: [WeatherReport].self, options: options)
            #expect(response.content.isEmpty)
            let calls = response.transcriptEntries.flatMap { entry -> [Transcript.ToolCall] in
                if case .toolCalls(let calls) = entry { Array(calls) } else { [] }
            }
            #expect(calls.contains { $0.toolName == weatherTool.name })
            #expect(!response.transcriptEntries.contains { if case .toolOutput = $0 { true } else { false } })
            #expect(await weatherTool.calls.isEmpty)
        }

        @Test func multimodalWithImageURL() async throws {
            let transcript = Transcript(entries: [
                .prompt(
                    Transcript.Prompt(segments: [
                        .text(.init(content: "Describe this image")),
                        .attachment(.init(content: .image(.init(imageURL: testImageURL)))),
                    ])
                )
            ])
            let session = LanguageModelSession(model: visionModel, transcript: transcript)
            var options = boundedOptions
            var mlxOptions = MLXLanguageModel.CustomGenerationOptions.default
            mlxOptions.userInputProcessing = .resize(to: CGSize(width: 512, height: 512))
            options[custom: MLXLanguageModel.self] = mlxOptions
            let response = try await session.respond(to: "", options: options)
            attachResponse(response)
            #expect(!response.content.isEmpty)
        }

        @Test func multimodalWithImageData() async throws {
            let transcript = Transcript(entries: [
                .prompt(
                    Transcript.Prompt(segments: [
                        .text(.init(content: "Describe this image")),
                        .attachment(.init(content: .image(.init(imageData: testImageData, mimeType: "image/png")))),
                    ])
                )
            ])
            let session = LanguageModelSession(model: visionModel, transcript: transcript)
            var options = boundedOptions
            var mlxOptions = MLXLanguageModel.CustomGenerationOptions.default
            mlxOptions.userInputProcessing = .resize(to: CGSize(width: 512, height: 512))
            options[custom: MLXLanguageModel.self] = mlxOptions
            let response = try await session.respond(to: "", options: options)
            attachResponse(response)
            #expect(!response.content.isEmpty)
        }

        @Test func structuredGenerationSimpleString() async throws {
            let session = LanguageModelSession(
                model: model,
                instructions: "You are a helpful assistant that generates structured data."
            )
            let response = try await session.respond(
                to: "Generate a greeting message that says hello",
                generating: SimpleString.self
            )
            attachResponse(response)
            #expect(!response.content.message.isEmpty)
        }

        @Test func structuredGenerationSimpleInt() async throws {
            let session = LanguageModelSession(
                model: model,
                instructions: "You are a helpful assistant that generates structured data."
            )
            let response = try await session.respond(
                to: "Generate a count value of 42",
                generating: SimpleInt.self
            )
            attachResponse(response)
            #expect(response.content.count >= 0)
        }

        @Test func structuredGenerationSimpleDouble() async throws {
            let session = LanguageModelSession(
                model: model,
                instructions: "You are a helpful assistant that generates structured data."
            )
            let response = try await session.respond(
                to: "Generate a temperature value of 72.5 degrees",
                generating: SimpleDouble.self
            )
            attachResponse(response)
            #expect(!response.content.temperature.isNaN)
        }

        @Test func structuredGenerationSimpleBool() async throws {
            let session = LanguageModelSession(
                model: model,
                instructions: "You are a helpful assistant that generates structured data."
            )
            let response = try await session.respond(
                to: "Generate a boolean value: true",
                generating: SimpleBool.self
            )
            attachResponse(response)
            #expect(response.content.value == true)
            let jsonData = response.rawContent.jsonString.data(using: .utf8)
            #expect(jsonData != nil)
            if let jsonData {
                let json = try JSONSerialization.jsonObject(with: jsonData)
                let dictionary = json as? [String: Any]
                let boolValue = dictionary?["value"] as? Bool
                #expect(boolValue != nil)
            }
        }

        @Test func structuredGenerationOptionalFields() async throws {
            let session = LanguageModelSession(
                model: model,
                instructions: "You are a helpful assistant that generates structured data."
            )
            let response = try await session.respond(
                to: "Generate a person named Alex with nickname 'Lex'. Nickname may be omitted if unsure.",
                generating: OptionalFields.self
            )
            attachResponse(response)
            #expect(!response.content.name.isEmpty)
            if let nickname = response.content.nickname {
                #expect(!nickname.isEmpty)
            }
        }

        @Test func structuredGenerationEnum() async throws {
            let session = LanguageModelSession(
                model: model,
                instructions: "You are a helpful assistant that generates structured data."
            )
            let response = try await session.respond(
                to: "Generate a high priority value",
                generating: Priority.self
            )
            attachResponse(response)
            #expect([Priority.low, Priority.medium, Priority.high].contains(response.content))
        }

        @Test func withAdditionalContext() async throws {
            let session = LanguageModelSession(model: model)

            var options = GenerationOptions(
                temperature: 0.7,
                maximumResponseTokens: 32
            )
            var custom = MLXLanguageModel.CustomGenerationOptions.default
            custom.additionalContext = [
                "user_name": JSONValue.string("Alice"),
                "turn_count": JSONValue.int(3),
                "verbose": JSONValue.bool(true),
                // Qwen3's template reads this variable, so the answer shows that the context arrived.
                "enable_thinking": JSONValue.bool(false),
            ]
            options[custom: MLXLanguageModel.self] = custom

            let response = try await session.respond(
                to: "Say hello",
                options: options
            )
            attachResponse(response)
            #expect(!response.content.isEmpty)
        }

        @Test func unavailableForNonexistentModel() async {
            let model = MLXLanguageModel(modelId: "mlx-community/does-not-exist-anylanguagemodel-test")
            await model.removeFromCache()
            #expect(model.availability == .unavailable(.notLoaded))
            #expect(model.isAvailable == false)

            let session = LanguageModelSession(model: model)
            await #expect(throws: Error.self) {
                _ = try await session.respond(to: "Hello")
            }

            switch model.availability {
            case .unavailable(.failedToLoad(let description)):
                #expect(!description.isEmpty)
            default:
                Issue.record("Expected model availability to report failedToLoad after failed request")
            }
            #expect(model.isAvailable == false)
        }

        @Test func removeAllFromCacheThenRespond() async throws {
            await MLXLanguageModel.removeAllFromCache()
            let session = LanguageModelSession(model: model)
            let response = try await session.respond(to: "Say hello after cache clear", options: boundedOptions)
            attachResponse(response)
            #expect(!response.content.isEmpty)
        }
    }

    // These tests need no model or Metal library, so unlike the suite above they also run under
    // `swift test --traits MLX`.
    @Suite("MLXLanguageModel tool rounds")
    struct MLXToolRoundTests {
        // Chat templates match a tool result to its call by `tool_call_id`, and some drop a result without one.
        @Test func toolCallsAreSentBackBeforeTheirResults() throws {
            let transcript = Transcript(entries: [
                .prompt(Transcript.Prompt(segments: [.text(.init(content: "Is it warmer in Paris or Tokyo?"))])),
                .toolCalls(
                    Transcript.ToolCalls([
                        Transcript.ToolCall(
                            id: "call_1",
                            toolName: "getWeather",
                            arguments: try GeneratedContent(json: #"{"city":"Paris"}"#)
                        ),
                        Transcript.ToolCall(
                            id: "call_2",
                            toolName: "getWeather",
                            arguments: try GeneratedContent(json: #"{"city":"Tokyo"}"#)
                        ),
                    ])
                ),
                .toolOutput(
                    Transcript.ToolOutput(
                        id: "call_1",
                        toolName: "getWeather",
                        segments: [.text(.init(content: "18°C"))]
                    )
                ),
                .toolOutput(
                    Transcript.ToolOutput(
                        id: "call_2",
                        toolName: "getWeather",
                        segments: [.text(.init(content: "24°C"))]
                    )
                ),
                .response(Transcript.Response(assetIDs: [], segments: [.text(.init(content: "Tokyo is warmer."))])),
            ])
            let session = LanguageModelSession(model: MockLanguageModel(), transcript: transcript)

            let chat = try convertTranscriptToMLXChat(
                requestContext: session.resolvedRequestContext(),
                fallbackPrompt: "",
                readsImages: true
            )
            let messages = DefaultMessageGenerator().generate(messages: chat)

            let roles = messages.map { $0["role"] as? String }
            try #require(roles == ["user", "assistant", "tool", "assistant", "tool", "assistant"])
            // Llama 3 chat templates reject an assistant message with more than one tool call.
            for (index, id, result) in [(1, "call_1", "18°C"), (3, "call_2", "24°C")] {
                let calls = try #require(messages[index]["tool_calls"] as? [[String: any Sendable]])
                #expect(calls.count == 1)
                #expect(calls.first?["id"] as? String == id)
                #expect(messages[index + 1]["tool_call_id"] as? String == id)
                #expect(messages[index + 1]["name"] as? String == "getWeather")
                #expect(messages[index + 1]["content"] as? String == result)
            }
        }

        @Test func toolOutputImagesBecomePlaceholders() throws {
            let image = Transcript.Segment.attachment(
                .init(content: .image(.init(imageData: Data([0x89]), mimeType: "image/png")))
            )
            let outputs: [[Transcript.Segment]] = [
                [.text(.init(content: "before")), image, .text(.init(content: "after"))],
                [image],
            ]
            var entries: [Transcript.Entry] = [
                .prompt(Transcript.Prompt(segments: [.text(.init(content: "Show me Paris and Tokyo."))])),
                .toolCalls(
                    Transcript.ToolCalls([
                        Transcript.ToolCall(
                            id: "call_1",
                            toolName: "getPhoto",
                            arguments: try GeneratedContent(json: #"{"city":"Paris"}"#)
                        ),
                        Transcript.ToolCall(
                            id: "call_2",
                            toolName: "getPhoto",
                            arguments: try GeneratedContent(json: #"{"city":"Tokyo"}"#)
                        ),
                    ])
                ),
            ]
            for (index, segments) in outputs.enumerated() {
                entries.append(
                    .toolOutput(
                        Transcript.ToolOutput(id: "call_\(index + 1)", toolName: "getPhoto", segments: segments)
                    )
                )
            }
            let session = LanguageModelSession(model: MockLanguageModel(), transcript: Transcript(entries: entries))

            let chat = try convertTranscriptToMLXChat(
                requestContext: session.resolvedRequestContext(),
                fallbackPrompt: "",
                readsImages: true
            )
            let messages = DefaultMessageGenerator().generate(messages: chat)

            let results = messages.filter { $0["role"] as? String == "tool" }.map { $0["content"] as? String }
            #expect(results == ["before\n<image>\nafter", "<image>"])
        }

        @Test func imageDataIsTurnedUpright() throws {
            let context = try #require(
                CGContext(
                    data: nil,
                    width: 2,
                    height: 1,
                    bitsPerComponent: 8,
                    bytesPerRow: 0,
                    space: CGColorSpaceCreateDeviceRGB(),
                    bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
                )
            )
            let data = NSMutableData()
            let destination = try #require(CGImageDestinationCreateWithData(data, "public.jpeg" as CFString, 1, nil))
            let orientation = CGImagePropertyOrientation.right.rawValue
            CGImageDestinationAddImage(
                destination,
                try #require(context.makeImage()),
                [kCGImagePropertyOrientation: orientation] as CFDictionary
            )
            #expect(CGImageDestinationFinalize(destination))
            let image = Transcript.Segment.attachment(
                .init(content: .image(.init(imageData: data as Data, mimeType: "image/jpeg")))
            )
            let transcript = Transcript(entries: [.prompt(.init(segments: [image]))])
            let session = LanguageModelSession(model: MockLanguageModel(), transcript: transcript)

            let chat = try convertTranscriptToMLXChat(
                requestContext: session.resolvedRequestContext(),
                fallbackPrompt: "",
                readsImages: true
            )

            let sizes = chat.flatMap(\.images).map { image in
                if case .ciImage(let decoded) = image.source { decoded.extent.size } else { CGSize.zero }
            }
            #expect(sizes == [CGSize(width: 1, height: 2)])
        }

        /// An answer about an image that the model never got would look like a real one.
        /// A model that doesn't read images ignores all of them.
        @Test(arguments: [false, true], [false, true])
        func dataThatIsNotAnImageThrowsIfTheModelReadsImages(isInHistory: Bool, readsImages: Bool) throws {
            let image = Transcript.Segment.attachment(
                .init(content: .image(.init(imageData: Data("not an image".utf8), mimeType: "image/png")))
            )
            let text = Transcript.Segment.text(.init(content: "Describe it."))
            var entries: [Transcript.Entry] = [.prompt(.init(segments: [text, image]))]
            if isInHistory {
                entries.append(.response(.init(assetIDs: [], segments: [.text(.init(content: "A cat."))])))
                entries.append(.prompt(.init(segments: [.text(.init(content: "Are you sure?"))])))
            }
            let session = LanguageModelSession(model: MockLanguageModel(), transcript: Transcript(entries: entries))
            func convert() throws -> [MLXLMCommon.Chat.Message] {
                try convertTranscriptToMLXChat(
                    requestContext: session.resolvedRequestContext(),
                    fallbackPrompt: "",
                    readsImages: readsImages
                )
            }

            if readsImages {
                let error = #expect(throws: (any Error).self) { _ = try convert() }
                #expect(error?.localizedDescription.contains("image/png") == true)
            } else {
                let chat = try convert()
                #expect(chat.first?.content == "Describe it.")
                #expect(chat.allSatisfy { $0.images.isEmpty })
            }
        }

        @Test(arguments: [nil, "Schema"])
        func structuredGenerationKeepsImages(schemaPrompt: String?) throws {
            let urls = ["first", "second", "third"].map { URL(fileURLWithPath: "/\($0).png") }
            let chat = normalizeChatForStructuredGeneration(
                [
                    .system("Be brief."),
                    .user("One.", images: [.url(urls[0])]),
                    .user("Two.", images: [.url(urls[1])]),
                    .assistant("Yes."),
                    .user("Three.", images: [.url(urls[2])]),
                ],
                schemaPrompt: schemaPrompt
            )

            var images: [URL] = []
            for case .url(let url) in chat.flatMap(\.images).map(\.source) {
                images.append(url)
            }
            #expect(images == urls)
            if schemaPrompt != nil {
                #expect(chat.map(\.role) == [.user, .assistant, .user])
                #expect(chat.map(\.content) == ["Be brief.\n\nOne.\nTwo.", "Yes.", "Schema\n\nThree."])
                #expect(chat.map(\.images.count) == [2, 0, 1])
            }
        }

        /// The model answers the last user message, also when a tool ran after it.
        @Test func schemaIsInTheLastUserMessage() {
            var chat = normalizeChatForStructuredGeneration(
                [.system("Be brief."), .user("One.")],
                schemaPrompt: "Schema"
            )
            #expect(chat.map(\.content) == ["Schema\n\nBe brief.\n\nOne."])

            chat = normalizeChatForStructuredGeneration(
                [.user("One."), .assistant("Yes."), .user("Two."), .assistant("Call."), .tool("Output.")],
                schemaPrompt: "Schema"
            )
            #expect(chat.map(\.content) == ["One.", "Yes.", "Schema\n\nTwo.", "Call.", "Output."])

            chat = normalizeChatForStructuredGeneration([.system("Be brief.")], schemaPrompt: "Schema")
            #expect(chat.map(\.content) == ["Schema\n\nBe brief."])
        }
    }

    // These tests run a scripted model (`makeScriptedMLXModel`), so they download nothing,
    // but they stay gated like the suite above: creating an `MLXArray` loads the Metal library.
    @Suite("MLXLanguageModel scripted generation", .enabled(if: shouldRunMLXTests), .serialized)
    struct MLXScriptedGenerationTests {
        let options = GenerationOptions(sampling: .greedy)

        @Test(arguments: [false, true])
        func reasoningOnlyResponseKeepsItsReasoning(_ streaming: Bool) async throws {
            let (model, _) = makeScriptedMLXModel(outputs: ["<think>thought</think>"])
            let callbacks = Locked(0)
            let session = LanguageModelSession(
                profile: LanguageModelSession.Profile {}
                    .model(model)
                    .onReasoning { _ in callbacks.withLock { $0 += 1 } }
            )
            let entries: ArraySlice<Transcript.Entry>
            if streaming {
                var final: LanguageModelSession.ResponseStream<String>.Snapshot?
                for try await snapshot in session.streamResponse(to: "Think.", options: options) {
                    final = snapshot
                }
                entries = try #require(final).transcriptEntries
            } else {
                entries = try await session.respond(to: "Think.", options: options).transcriptEntries
            }
            #expect(mlxReasoning(in: entries) == ["thought"])
            #expect(callbacks.withLock { $0 } == 1)
            await model.removeFromCache()
        }

        // Some copies of Gemma 3 1B and Phi-3 mini name only the end of a text in their configuration.
        @Test(arguments: ["<end_of_turn>", "<|end|>"], [false, true])
        func turnEndThatTheConfigurationLeavesOutEndsAResponse(_ text: String, streaming: Bool) async throws {
            let (model, _) = makeScriptedMLXModel(outputs: ["Hello."], turnEnd: .init(text: text))
            let session = LanguageModelSession(model: model)
            let options = GenerationOptions(sampling: .greedy, maximumResponseTokens: 20)
            let response =
                if streaming {
                    try await session.streamResponse(to: "Hi.", options: options).collect()
                } else {
                    try await session.respond(to: "Hi.", options: options)
                }
            #expect(response.content == "Hello.")
            #expect(response.usage.output.totalTokenCount < 10)
            await model.removeFromCache()
        }

        @Test func turnEndThatTheConfigurationLeavesOutEndsAToolCallAndANumber() async throws {
            let options = GenerationOptions(sampling: .greedy, maximumResponseTokens: 100)
            let (calling, _) = makeScriptedMLXModel(
                outputs: [#"<tool_call>{"name": "getWeather", "arguments": {"city": "Paris"}}</tool_call>"#, "Sunny."],
                turnEnd: .init(text: "<end_of_turn>")
            )
            let answer = try await LanguageModelSession(model: calling, tools: [WeatherTool()]).respond(
                to: "Hi.",
                options: options
            )
            #expect(answer.content == "Sunny.")
            await calling.removeFromCache()

            let (counting, _) = makeScriptedMLXModel(outputs: ["42"], turnEnd: .init(text: "<end_of_turn>"))
            let number = try await LanguageModelSession(model: counting).respond(
                to: "Hi.",
                generating: Int.self,
                options: options
            )
            #expect(number.content == 42)
            await counting.removeFromCache()
        }

        // Some models have a turn end that isn't marked as a control token.
        @Test func turnEndThatIsNotAControlTokenEndsAResponse() async throws {
            let (model, _) = makeScriptedMLXModel(
                outputs: ["Hello."],
                turnEnd: .init(text: "<end_of_turn>", isControl: false)
            )
            let response = try await LanguageModelSession(model: model).respond(
                to: "Hi.",
                options: GenerationOptions(sampling: .greedy, maximumResponseTokens: 20)
            )
            #expect(response.content == "Hello.")
            await model.removeFromCache()
        }

        // An `<|end|>` that isn't a control token can end a part of the turn, before the answer.
        @Test func textThatLooksLikeATurnEndDoesntEndAResponse() async throws {
            let (model, _) = makeScriptedMLXModel(
                outputs: ["Hello."],
                turnEnd: .init(text: "<|end|>", isControl: false)
            )
            let response = try await LanguageModelSession(model: model).respond(
                to: "Hi.",
                options: GenerationOptions(sampling: .greedy, maximumResponseTokens: 8)
            )
            #expect(response.content == "Hello.<|end|><|end|>")
            await model.removeFromCache()
        }

        // DeepSeek-R1's template ends the prompt with `<think>`,
        // so the model's thought has no opening delimiter.
        @Test(arguments: [false, true])
        func thoughtAfterAPrefilledDelimiterIsReasoning(_ streaming: Bool) async throws {
            let (model, _) = makeScriptedMLXModel(
                outputs: ["thought</think>answer"],
                generationPrompt: "assistant:\n<think>",
                reasoning: .alwaysOnThinking
            )
            let response = try await respond(LanguageModelSession(model: model), to: "Hi.", streaming: streaming)
            #expect(response.content == "answer")
            #expect(mlxReasoning(in: response.transcriptEntries) == ["thought"])
            await model.removeFromCache()
        }

        @Test(arguments: [false, true])
        func thoughtAfterAPrefilledDelimiterIsReasoningWithACachedPrompt(_ streaming: Bool) async throws {
            let (model, _) = makeScriptedMLXModel(
                outputs: ["thought</think>answer", "second thought</think>second answer"],
                generationPrompt: "assistant:\n<think>",
                reasoning: .alwaysOnThinking
            )
            let session = LanguageModelSession(model: model)
            _ = try await respond(session, to: "Hi.", streaming: streaming)
            let response = try await respond(session, to: "Again.", streaming: streaming)
            #expect(response.usage.input.cachedTokenCount > 0)
            #expect(response.content == "second answer")
            #expect(mlxReasoning(in: response.transcriptEntries) == ["second thought"])
            await model.removeFromCache()
        }

        // LFM2's convolution layers rewind at most 64 tokens.
        // The prompt ends with text that the next prompt doesn't repeat,
        // so reusing the cache for the next prompt means rewinding past that text.
        @Test(arguments: [10, 80])
        func cacheThatCantRewindFarEnoughIsRebuilt(rewind: Int) async throws {
            let (model, log) = makeScriptedMLXModel(
                outputs: ["ok"],
                generationPrompt: "assistant:\n" + String(repeating: ".", count: rewind),
                rewindLimit: 64
            )
            let session = LanguageModelSession(model: model)
            _ = try await session.respond(to: "Hi.", options: options)
            let second = try await session.respond(to: "Again.", options: options)
            // Each pass evaluates the prompt that follows the tokens in its cache.
            #expect(log.passes.map { $0.cachedTokenCount + $0.inputTokenCount } == log.prompts.map(\.count))
            if rewind <= 64 {
                #expect(second.usage.input.cachedTokenCount > 0)
            } else {
                #expect(second.usage.input.cachedTokenCount == 0)
            }
            await model.removeFromCache()
        }

        // A cancelled stream lets go of the session at once, but its task ends later.
        // The pause and the tool hold the task back until another request has stored its cache.
        @Test(arguments: [false, true], [false, true])
        func cancelledStreamLeavesTheNextRequestsCache(duringTool: Bool, structured: Bool) async throws {
            let pause = ScriptedMLXPause()
            let tool = HeldTool()
            let (ended, endedContinuation) = AsyncStream<Void>.makeStream()
            let model = makeScriptedMLXModel(
                outputs: duringTool
                    ? [#"<tool_call>{"name": "hold", "arguments": {"city": "Paris"}}</tool_call>"#, "late"]
                    : ["a long answer"],
                pause: duringTool ? nil : pause,
                onDeinit: { endedContinuation.finish() }
            ).model
            // Without a tool, a structured response starts with its JSON.
            let session = LanguageModelSession(model: model, tools: structured && !duringTool ? [] : [tool])
            let consumer = Task { [options] in
                if structured {
                    for try await _ in session.streamResponse(
                        to: "Hi.",
                        generating: SimpleString.self,
                        options: options
                    ) {}
                } else {
                    for try await _ in session.streamResponse(to: "Hi.", options: options) {}
                }
            }
            if duringTool {
                await tool.waitUntilCalled()
            } else {
                try await pause.waitUntilReached(by: consumer)
            }
            consumer.cancel()
            _ = await consumer.result
            await session.waitForResponseCompletion()

            // Only the cancelled stream still uses the first scripted model after this.
            let (_, log) = makeScriptedMLXModel(outputs: ["ok"], replacing: model)
            _ = try await session.respond(to: "Again.", options: options)
            pause.resume()
            tool.resume()
            for await _ in ended {}

            let response = try await session.respond(to: "Once more.", options: options)
            #expect(response.content == "ok")
            #expect(response.usage.input.cachedTokenCount > 0)
            // Each pass evaluates the prompt that follows the tokens in its cache.
            #expect(log.passes.map { $0.cachedTokenCount + $0.inputTokenCount } == log.prompts.map(\.count))
            await model.removeFromCache()
        }

        @Test(arguments: [false, true])
        func requestWaitsForPrewarm(_ streaming: Bool) async throws {
            let pause = ScriptedMLXPause()
            let model = makeScriptedMLXModel(outputs: ["ok"], prefillPause: pause).model
            let session = LanguageModelSession(model: model, instructions: "Be brief.")
            session.prewarm()
            await pause.waitUntilReached()

            let request = Task {
                try await streaming
                    ? session.streamResponse(to: "Hi.", options: options).collect()
                    : session.respond(to: "Hi.", options: options)
            }
            // Give the request time to reach the model while the prewarm holds the session.
            try await Task.sleep(for: .milliseconds(100))
            pause.resume()

            let response = try await request.value
            #expect(response.content == "ok")
            #expect(response.usage.input.cachedTokenCount > 0)
            await model.removeFromCache()
        }

        @Test(arguments: [false, true])
        func cancelledRequestLeavesThePrewarm(_ streaming: Bool) async throws {
            let pause = ScriptedMLXPause()
            let (model, log) = makeScriptedMLXModel(outputs: ["ok"], prefillPause: pause)
            let session = LanguageModelSession(model: model, instructions: "Be brief.")
            session.prewarm()
            await pause.waitUntilReached()

            let cancelled = Task {
                _ =
                    try await streaming
                    ? session.streamResponse(to: "Hi.", options: options).collect()
                    : session.respond(to: "Hi.", options: options)
            }
            try await Task.sleep(for: .milliseconds(100))
            cancelled.cancel()
            // Ends the prewarm if the cancelled request waits for it, so that the test fails and doesn't hang.
            let didTimeOut = Locked(false)
            let timeout = Task {
                try await Task.sleep(for: .seconds(10))
                didTimeOut.withLock { $0 = true }
                pause.resume()
            }
            await #expect(throws: CancellationError.self) { try await cancelled.value }
            await session.waitForResponseCompletion()
            timeout.cancel()
            try #require(!didTimeOut.withLock { $0 })

            let request = Task { try await session.respond(to: "Again.", options: options) }
            try await Task.sleep(for: .milliseconds(100))
            pause.resume()
            let response = try await request.value
            #expect(response.content == "ok")
            #expect(response.usage.input.cachedTokenCount > 0)
            // The prewarm and the second request ran the model; the cancelled request didn't.
            #expect(log.passes.count == 2)
            await model.removeFromCache()
        }

        /// A tool that ignores cancellation and returns only when the test says so.
        struct HeldTool: Tool {
            let name = "hold"
            let description = "Waits"
            private let called = AsyncStream<Void>.makeStream()
            private let held = Locked<(resumed: Bool, continuation: CheckedContinuation<Void, Never>?)>((false, nil))

            @Generable
            struct Arguments {
                var city: String
            }

            func call(arguments: Arguments) async throws -> String {
                called.continuation.yield()
                await withCheckedContinuation { continuation in
                    let resumed = held.withLock { held in
                        if !held.resumed { held.continuation = continuation }
                        return held.resumed
                    }
                    if resumed { continuation.resume() }
                }
                return "done"
            }

            func waitUntilCalled() async {
                for await _ in called.stream { break }
            }

            func resume() {
                let continuation = held.withLock { held in
                    held.resumed = true
                    return held.continuation
                }
                continuation?.resume()
            }
        }

        // Qwen3's template renders the thought of a tool round's assistant message
        // when it reads the thought from the text before `</think>`.
        @Test(arguments: [false, true])
        func toolRoundReasoningIsSentBackInTheContent(_ streaming: Bool) async throws {
            let (model, log) = makeScriptedMLXModel(outputs: [
                #"<think>thought</think><tool_call>{"name": "getWeather", "arguments": {"city": "Paris"}}</tool_call>"#,
                "answer",
            ])
            let session = LanguageModelSession(model: model, tools: [WeatherTool()])
            let response = try await respond(session, to: "Weather in Paris?", streaming: streaming)
            #expect(response.content == "answer")
            #expect(mlxReasoning(in: response.transcriptEntries) == ["thought"])
            let prompts = log.promptTexts
            try #require(prompts.count == 2)
            #expect(prompts[1].contains("assistant:\n<think>thought</think><tool_call>getWeather</tool_call>"))
            await model.removeFromCache()
        }

        @Test(arguments: [false, true])
        func structuredResponseCallsToolsFirst(_ streaming: Bool) async throws {
            let (model, log) = makeScriptedMLXModel(outputs: [
                #"<tool_call>{"name": "getWeather", "arguments": {"city": "Paris"}}</tool_call>"#,
                "answer",
                #"{"city":"Paris","temperatureFahrenheit":72}"#,
            ])
            let tool = spy(on: WeatherTool())
            let session = LanguageModelSession(model: model, tools: [tool])
            let prompt = "Weather in Paris?"
            let response =
                try await streaming
                ? session.streamResponse(to: prompt, generating: WeatherReport.self, options: options).collect()
                : session.respond(to: prompt, generating: WeatherReport.self, options: options)

            #expect(await tool.calls.count == 1)
            #expect(response.content.temperatureFahrenheit == 72)
            #expect(response.transcriptEntries.contains { if case .toolOutput = $0 { true } else { false } })
            // The pass that writes the structured content reads the tool's output.
            let prompts = log.promptTexts
            try #require(prompts.count == 3)
            #expect(prompts[2].contains("<tool_call>getWeather</tool_call>"))
            #expect(prompts[2].contains("72°F"))
            await model.removeFromCache()
        }

        @Test(arguments: [false, true], [false, true])
        func onlyAVisionModelThrowsForDataThatIsNotAnImage(seesImages: Bool, streaming: Bool) async throws {
            let (model, log) = makeScriptedMLXModel(outputs: ["Hello"], seesImages: seesImages)
            let session = LanguageModelSession(model: model)
            let prompt = Prompt {
                "Hi."
                Attachment(imageData: Data("not an image".utf8), mimeType: "image/png")
            }
            func respond() async throws -> String {
                try await streaming
                    ? session.streamResponse(to: prompt, options: options).collect().content
                    : session.respond(to: prompt, options: options).content
            }
            if seesImages {
                await #expect(throws: (any Error).self) { _ = try await respond() }
                #expect(log.passes.isEmpty)
            } else {
                #expect(try await respond() == "Hello")
            }
            await model.removeFromCache()
        }

        // Qwen3's template writes an empty thought when `enable_thinking` is false.
        // Without it, the model starts its JSON where it expects to think.
        @Test(arguments: [false, true])
        func structuredResponseTurnsThinkingOff(_ streaming: Bool) async throws {
            let (model, log) = makeScriptedMLXModel(outputs: [#"{"message":"ok"}"#])
            let withImage = Prompt {
                "Hi."
                Attachment(imageData: testImageData, mimeType: "image/png")
            }
            for prompt in [Prompt("Hi."), withImage] {
                let session = LanguageModelSession(model: model)
                _ =
                    try await streaming
                    ? session.streamResponse(
                        to: prompt,
                        generating: SimpleString.self,
                        options: options
                    ).collect()
                    : session.respond(to: prompt, generating: SimpleString.self, options: options)
            }
            #expect(log.templateVariables.map { $0["enable_thinking"] as? Bool } == [false, false])
            #expect(log.imageCounts == [0, 1])
            await model.removeFromCache()
        }

        @Test(arguments: [nil, false, true], [false, true])
        func structuredResponseKeepsTheAppsTemplateVariables(thinking: Bool?, streaming: Bool) async throws {
            let (model, log) = makeScriptedMLXModel(outputs: [#"{"message":"ok"}"#])
            var custom = MLXLanguageModel.CustomGenerationOptions.default
            custom.additionalContext = ["user_name": "Alice"]
            custom.additionalContext?["enable_thinking"] = thinking.map { .bool($0) }
            var options = options
            options[custom: MLXLanguageModel.self] = custom
            let session = LanguageModelSession(model: model)
            _ =
                try await streaming
                ? session.streamResponse(to: "Hi.", generating: SimpleString.self, options: options).collect()
                : session.respond(to: "Hi.", generating: SimpleString.self, options: options)
            let variables = try #require(log.templateVariables.first)
            #expect(variables["enable_thinking"] as? Bool == thinking ?? false)
            #expect(variables["user_name"] as? String == "Alice")
            #expect(variables.count == 2)
            await model.removeFromCache()
        }

        // The structured pass has its own cache,
        // so its different prompt doesn't cost the next text turn the session's cache.
        @Test(arguments: [false, true])
        func onlyTheStructuredPassTurnsThinkingOff(_ streaming: Bool) async throws {
            let (model, log) = makeScriptedMLXModel(outputs: [
                "hello",
                #"<tool_call>{"name": "getWeather", "arguments": {"city": "Paris"}}</tool_call>"#,
                "answer",
                #"{"city":"Paris","temperatureFahrenheit":72}"#,
                "goodbye",
            ])
            let session = LanguageModelSession(model: model, tools: [WeatherTool()])
            _ = try await respond(session, to: "Hi.", streaming: streaming)
            let prompt = "Weather in Paris?"
            _ =
                try await streaming
                ? session.streamResponse(to: prompt, generating: WeatherReport.self, options: options).collect()
                : session.respond(to: prompt, generating: WeatherReport.self, options: options)
            _ = try await respond(session, to: "Bye.", streaming: streaming)
            #expect(log.templateVariables.map { $0["enable_thinking"] as? Bool } == [nil, nil, nil, false, nil])
            #expect(log.templateVariables.map(\.count) == [0, 0, 0, 1, 0])
            #expect(log.passes.map { $0.cachedTokenCount > 0 } == [false, true, true, false, true])
            await model.removeFromCache()
        }

        @Test(arguments: [false, true])
        func cancelledStructuredResponseStopsTheModel(_ streaming: Bool) async throws {
            let pause = ScriptedMLXPause()
            let (ended, endedContinuation) = AsyncStream<Void>.makeStream()
            let (model, log) = makeScriptedMLXModel(
                outputs: [String(repeating: "a", count: 1000)],
                pause: pause,
                onDeinit: { endedContinuation.finish() }
            )
            let session = LanguageModelSession(model: model)
            let task = Task {
                _ =
                    try await streaming
                    ? session.streamResponse(to: "Hi.", generating: SimpleString.self, options: options).collect()
                    : session.respond(to: "Hi.", generating: SimpleString.self, options: options)
            }
            try await pause.waitUntilReached(by: task)
            task.cancel()
            pause.resume()
            await #expect(throws: CancellationError.self) { try await task.value }
            // A cancelled stream lets go of the session at once, but the model can go on.
            await model.removeFromCache()
            for await _ in ended {}
            // The model pauses in its fifth evaluation, which still ends.
            #expect(log.evaluationCount == 5)
        }

        // Each turn and each tool round builds the whole prompt again.
        @Test(arguments: [false, true])
        func aWebImageIsLoadedOnceForASession(_ streaming: Bool) async throws {
            let gif: [UInt8] =
                Array("GIF89a".utf8) + [1, 0, 1, 0, 0, 0, 0, 0x2C, 0, 0, 0, 0, 1, 0, 1, 0, 0, 2, 2, 0x44, 1, 0, 0x3B]
            let server = try LoopbackServer(
                .partial(contentLength: gif.count, body: String(decoding: gif, as: UTF8.self))
            )
            defer { server.stop() }
            let call = #"<tool_call>{"name": "getWeather", "arguments": {"city": "Paris"}}</tool_call>"#
            let (model, log) = makeScriptedMLXModel(
                outputs: [call, "one", "two", "three", #"{"city":"Paris","temperatureFahrenheit":72}"#],
                seesImages: true
            )
            var session: LanguageModelSession? = LanguageModelSession(model: model, tools: [WeatherTool()])
            weak let images = session?.webImages

            let prompt = Prompt {
                "Look."
                Attachment(imageURL: server.url)
            }
            if streaming {
                _ = try await session?.streamResponse(to: prompt, options: options).collect()
            } else {
                _ = try await session?.respond(to: prompt, options: options)
            }
            _ = try await session?.respond(to: "Again?", options: options)
            _ = try await session?.respond(to: "And now?", generating: WeatherReport.self, options: options)

            #expect(log.passes.count == 5)
            #expect(server.requests.count == 1)
            #expect(images?.withLock { $0.count } == 1)
            await session?.waitForResponseCompletion()
            session = nil
            try await waitUntil { images == nil }
            await model.removeFromCache()
        }

        // Gemma 4's labeled channels need a label, and its template doesn't read a thought from the content.
        // Muse Glimmer's start delimiter belongs to a frame's header.
        @Test(
            arguments: [
                (ReasoningConfig.gemma4, "<|channel>thought\nthought<channel|>"),
                (OnyxReasoningProtocol.glimmer, "to=self<|message|>thought<|eom|>"),
            ],
            [false, true]
        )
        func toolRoundReasoningWithoutTextDelimitersStaysOutOfTheContent(
            _ protocolAndThought: (reasoning: ReasoningConfig, thought: String),
            streaming: Bool
        ) async throws {
            let (model, log) = makeScriptedMLXModel(
                outputs: [
                    protocolAndThought.thought
                        + #"<tool_call>{"name": "getWeather", "arguments": {"city": "Paris"}}</tool_call>"#,
                    "answer",
                ],
                reasoning: protocolAndThought.reasoning
            )
            let session = LanguageModelSession(model: model, tools: [WeatherTool()])
            let response = try await respond(session, to: "Weather in Paris?", streaming: streaming)
            #expect(response.content == "answer")
            #expect(mlxReasoning(in: response.transcriptEntries) == ["thought"])
            let prompts = log.promptTexts
            try #require(prompts.count == 2)
            #expect(prompts[1].contains("assistant:\n<tool_call>getWeather</tool_call>"))
            #expect(!prompts[1].contains("thought"))
            await model.removeFromCache()
        }

        private func respond(
            _ session: LanguageModelSession,
            to prompt: String,
            streaming: Bool
        ) async throws -> LanguageModelSession.Response<String> {
            if streaming {
                return try await session.streamResponse(to: prompt, options: options).collect()
            }
            return try await session.respond(to: prompt, options: options)
        }

        private func mlxReasoning(in entries: ArraySlice<Transcript.Entry>) -> [String] {
            entries.compactMap { entry in
                guard case .reasoning(let reasoning) = entry, reasoning.origin == .mlx else { return nil }
                return reasoning.segments.map { segment in
                    if case .text(let text) = segment { text.content } else { "" }
                }.joined()
            }
        }
    }
#endif  // MLX
