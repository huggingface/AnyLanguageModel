import Foundation
import Observation
import Testing

#if canImport(FoundationModels) && compiler(>=6.4) && !os(tvOS) && !os(watchOS)
    import class FoundationModels.SystemLanguageModel
#endif

@_spi(Compatibility) @testable import AnyLanguageModel

extension SessionPropertyValues {
    @SessionPropertyEntry var profileRevision = 0
}

@Suite("Dynamic profiles")
struct DynamicProfileTests {
    @Test func callbacksAndToolExecutionRetainRequestScopedHistoryEdits() async throws {
        let earlier = Transcript.Entry.prompt(.init(segments: [.text(.init(content: "Remove me"))]))
        let promptMarker = Transcript.Entry.prompt(.init(segments: [.text(.init(content: "Prompt marker"))]))
        let callMarker = Transcript.Entry.prompt(.init(segments: [.text(.init(content: "Call marker"))]))
        let outputMarker = Transcript.Entry.prompt(.init(segments: [.text(.init(content: "Output marker"))]))
        let responseMarker = Transcript.Entry.prompt(.init(segments: [.text(.init(content: "Response marker"))]))
        let session = LanguageModelSession(
            profile: LanguageModelSession.Profile { Instructions("Evolving history") }
                .model(LifecycleFixtureModel())
                .onPrompt { _ in
                    let properties = try #require(SessionPropertyBinding.values)
                    properties.history.removeAll { $0.id == earlier.id }
                    properties.history.append(promptMarker)
                }
                .onToolCall { _ in
                    let properties = try #require(SessionPropertyBinding.values)
                    #expect(!properties.history.contains { $0.id == earlier.id })
                    #expect(properties.history.contains(promptMarker))
                    properties.history.append(callMarker)
                }
                .onToolOutput { _, _ in
                    let properties = try #require(SessionPropertyBinding.values)
                    #expect(!properties.history.contains { $0.id == earlier.id })
                    #expect(properties.history.contains(callMarker))
                    properties.history.removeAll { $0.id == callMarker.id }
                    properties.history.append(outputMarker)
                }
                .onReasoning { _ in
                    let properties = try #require(SessionPropertyBinding.values)
                    #expect(!properties.history.contains { $0.id == earlier.id || $0.id == callMarker.id })
                    #expect(properties.history.contains(outputMarker))
                    properties.history = properties.history
                }
                .onResponse { _ in
                    let properties = try #require(SessionPropertyBinding.values)
                    #expect(!properties.history.contains { $0.id == earlier.id || $0.id == callMarker.id })
                    properties.history.append(responseMarker)
                },
            history: [earlier]
        )
        let context = try await session.resolvedRequestContext(including: [])
        let call = Transcript.ToolCall(id: "call", toolName: "fixture", arguments: .init(properties: [:]))
        let calls = Transcript.Entry.toolCalls(.init([call]))
        let output = Transcript.ToolOutput(
            id: call.id,
            toolName: call.toolName,
            segments: [.text(.init(content: "Done"))]
        )
        let reasoning = Transcript.Entry.reasoning(.init(segments: [.text(.init(content: "Thinking"))]))
        let response = Transcript.Entry.response(.init(assetIDs: [], segments: [.text(.init(content: "Answer"))]))
        try await session.profileWillExecuteToolCall(call, requestContext: context, currentRoundEntries: [calls])
        let toolHistory = await session.withProfileToolExecution(requestContext: context, currentRoundEntries: [calls])
        {
            session.properties.history
        }
        #expect(!toolHistory.contains { $0.id == earlier.id })
        #expect(toolHistory.contains(callMarker))
        try await session.profileDidProduceToolOutput(
            for: call,
            output: output,
            requestContext: context,
            currentRoundEntries: [calls, .toolOutput(output)]
        )
        try await session.profileDidProduceEntries(
            [reasoning, response],
            requestContext: context,
            currentRoundEntries: [calls, .toolOutput(output), reasoning, response]
        )

        #expect(Array(session.properties.history) == [promptMarker, outputMarker, responseMarker])
    }

    @Test func erasedConcreteProfilesKeepDistinctLifecycleIdentities() async throws {
        let state = LifecycleFixtureState()
        let session = LanguageModelSession(profile: ErasedRoutingProfile(state: state))
        _ = try await session.respond(to: "First")
        _ = try await session.respond(to: "Same profile")
        state.useSecond.withLock { $0 = true }
        _ = try await session.respond(to: "Switch")

        #expect(state.events.withLock { $0 } == ["activate:A", "deactivate:A", "activate:B"])
    }

    @Test func lifecycleHistoryEditsAccumulateAcrossPreparationStages() async throws {
        let state = LifecycleFixtureState()
        let first = Transcript.Entry.prompt(.init(segments: [.text(.init(content: "First old entry"))]))
        let second = Transcript.Entry.prompt(.init(segments: [.text(.init(content: "Second old entry"))]))
        let seen = Locked<[[String]]>([])
        let session = LanguageModelSession(
            profile: HistoryEditingLifecycleProfile(state: state, first: first.id, second: second.id, seen: seen),
            history: [first, second]
        )
        _ = try await session.respond(to: "Activate A")
        state.useSecond.withLock { $0 = true }
        _ = try await session.respond(to: "Activate B")

        let stages = seen.withLock { $0 }
        #expect(stages.count == 2)
        #expect(stages.allSatisfy { !$0.contains(first.id) })
        #expect(stages.last?.contains(second.id) == false)
        #expect(!session.properties.history.contains { $0.id == first.id || $0.id == second.id })
    }

    @Test(arguments: [false, true])
    func completionEntryCallbacksShareHistoryEdits(streaming: Bool) async throws {
        let earlier = Transcript.Entry.prompt(.init(segments: [.text(.init(content: "Remove me"))]))
        let marker = Transcript.Entry.prompt(.init(segments: [.text(.init(content: "Marker"))]))
        let session = LanguageModelSession(
            profile: LanguageModelSession.Profile { Instructions("Evolving callback history") }
                .model(LifecycleFixtureModel())
                .onReasoning { _ in
                    let properties = try #require(SessionPropertyBinding.values)
                    properties.history.removeAll { $0.id == earlier.id }
                }
                .onResponse { _ in
                    let properties = try #require(SessionPropertyBinding.values)
                    #expect(!properties.history.contains { $0.id == earlier.id })
                    properties.history.append(marker)
                },
            history: [earlier]
        )
        if streaming {
            _ = try await session.streamResponse(to: "Complete").collect()
        } else {
            _ = try await session.respond(to: "Complete")
        }

        #expect(!session.properties.history.contains { $0.id == earlier.id })
        #expect(session.properties.history.last == marker)
    }

    @Test(arguments: [false, true])
    func prewarmUsesActiveModelAndFeedbackUsesProducingModel(streaming: Bool) async throws {
        let state = ProfileFixtureState()
        let session = LanguageModelSession(
            profile: FixtureProfile(
                state: state,
                first: ProfileFixtureModel(id: "a", state: state),
                second: ProfileFixtureModel(id: "b", state: state)
            )
        )
        session.prewarm(promptPrefix: Prompt("Prefix A"))
        if streaming {
            _ = try await session.streamResponse(to: "First").collect()
        } else {
            _ = try await session.respond(to: "First")
        }
        state.selectSecond()
        session.prewarm(promptPrefix: Prompt("Prefix B"))
        #expect(session.logFeedbackAttachment(sentiment: .positive) == Data("a".utf8))
        if streaming {
            _ = try await session.streamResponse(to: "Second").collect()
        } else {
            _ = try await session.respond(to: "Second")
        }
        #expect(session.logFeedbackAttachment(sentiment: .positive) == Data("b".utf8))
        #expect(state.prewarms.withLock { $0 } == ["a:Prefix A", "b:Prefix B"])
        #expect(state.feedback.withLock { $0 } == ["a", "b"])
    }

    @Test func sameSessionReevaluatesModelInstructionsOptionsAndProperties() async throws {
        let state = ProfileFixtureState()
        let first = ProfileFixtureModel(id: "model-a", state: state)
        let second = ProfileFixtureModel(id: "model-b", state: state)
        let session = LanguageModelSession(
            profile: FixtureProfile(state: state, first: first, second: second)
        )

        _ = try await session.respond(to: "First")
        state.selectSecond()
        session.properties.profileRevision = 7
        _ = try await session.respond(to: "Second")

        let requests = state.requests.withLock { $0 }
        #expect(requests.map(\.modelID) == ["model-a", "model-b"])
        #expect(requests.map(\.instructions) == ["Profile A revision 0", "Profile B revision 7"])
        #expect(requests.map(\.temperature) == [0.2, 0.8])
        #expect(requests.map(\.maximumResponseTokens) == [64, 128])
        #expect(requests.map(\.reasoningLevel) == [.light, .deep])
        #expect(requests.map(\.includeSchemaInPrompt) == [false, true])
        #expect(session.transcript.count == 5)
        #expect(session.properties.history.count == 4)
        let instructions = session.transcript.compactMap { entry -> Transcript.Instructions? in
            if case .instructions(let instructions) = entry { return instructions }
            return nil
        }
        // The transcript's one instructions entry reflects the profile of the latest request.
        #expect(instructions.map { $0.segments.map(\.description) } == [["Profile B revision 7"]])
        #expect(instructions.first?.toolDefinitions.map(\.name) == ["fixture"])
        #expect(session.transcript.first?.id == instructions.first?.id)
    }

    @Test func callSiteOptionsOverrideProfileDefaults() async throws {
        let state = ProfileFixtureState()
        let model = ProfileFixtureModel(id: "model", state: state)
        let session = LanguageModelSession(
            profile: FixtureProfile(state: state, first: model, second: model)
        )

        _ = try await session.respond(
            to: "Override",
            options: .init(
                temperature: 0.45,
                maximumResponseTokens: 17,
                toolCallingMode: .required
            )
        )

        let request = try #require(state.requests.withLock { $0.last })
        #expect(request.temperature == 0.45)
        #expect(request.maximumResponseTokens == 17)
        #expect(request.toolCallingMode == .required)
        #expect(request.reasoningLevel == .light)
        #expect(request.includeSchemaInPrompt == false)
    }

    @Test func lifecycleCallbacksAccumulateInOrderForResponseAndStream() async throws {
        let state = LifecycleFixtureState()
        let model = LifecycleFixtureModel()
        let session = LanguageModelSession(profile: LifecycleFixtureProfile(state: state, model: model))

        _ = try await session.respond(to: "One")
        _ = try await session.streamResponse(to: "Two").collect()
        state.useSecond.withLock { $0 = true }
        _ = try await session.respond(to: "Three")

        #expect(
            state.events.withLock { $0 } == [
                "outer-activate:A", "inner-activate:A", "outer-prompt:A", "inner-prompt:A",
                "outer-reasoning:A", "inner-reasoning:A", "outer-response:A", "inner-response:A",
                "outer-prompt:A", "inner-prompt:A", "outer-reasoning:A", "inner-reasoning:A",
                "outer-response:A", "inner-response:A", "inner-deactivate:A", "outer-deactivate:A",
                "outer-activate:B", "inner-activate:B", "outer-prompt:B", "inner-prompt:B",
                "outer-reasoning:B", "inner-reasoning:B", "outer-response:B", "inner-response:B",
            ]
        )
    }

    @MainActor
    @Test func appleConcurrencyAndObservationSurfaceCompiles() {
        var callbackCount = 0
        _ = LanguageModelSession.Profile { Instructions("Actor callbacks") }
            .model(LifecycleFixtureModel())
            .onActivate { callbackCount += 1 }
            .onDeactivate { callbackCount += 1 }
            .onPrompt { (_: Transcript.Prompt) in callbackCount += 1 }
            .onResponse { (_: Transcript.Response) in callbackCount += 1 }
            .onReasoning { (_: Transcript.Reasoning) in callbackCount += 1 }
            .onToolCall { (_: Transcript.ToolCall) in callbackCount += 1 }
            .onToolOutput { (_: Transcript.ToolCall, _: Transcript.ToolOutput) in
                callbackCount += 1
            }

        let session = LanguageModelSession(model: LifecycleFixtureModel())
        let _: any Observable = session.properties
    }

    @Test func concurrentSnapshotsDispatchEachCallbackOnce() async throws {
        let probe = ConcurrentCallbackProbe()
        let model = LifecycleFixtureModel()
        let session = LanguageModelSession(
            profile: LanguageModelSession.Profile { Instructions("Concurrent callback") }
                .model(model)
                .onResponse { _ in await probe.recordInvocation() }
        )
        let context = try await session.resolvedRequestContext(including: [], options: .init())
        let entry = Transcript.Entry.response(
            .init(assetIDs: [], segments: [.text(.init(content: "response"))])
        )

        let first = Task {
            try await session.profileDidProduceEntries(
                [entry],
                requestContext: context,
                currentRoundEntries: [entry]
            )
        }
        await probe.waitUntilFirstInvocation()
        let second = Task {
            try await session.profileDidProduceEntries(
                [entry],
                requestContext: context,
                currentRoundEntries: [entry]
            )
        }
        // The second dispatch waits for the first callback to finish.
        await session.profileLifecycle.actionSerializer.waitUntilContended()
        await probe.releaseFirstInvocation()
        try await first.value
        try await second.value

        let invocationCount = await probe.invocationCount
        #expect(invocationCount == 1)
    }

    @Test(arguments: [false, true])
    func completionCallbacksSeeAndPreserveCommittedHistory(streaming: Bool) async throws {
        let histories = Locked<[[Transcript.Entry]]>([])
        let session = LanguageModelSession(
            profile: LanguageModelSession.Profile { Instructions("Completion history") }
                .model(LifecycleFixtureModel())
                .onResponse { _ in
                    let properties = try #require(SessionPropertyBinding.values)
                    let history = properties.history
                    histories.withLock { $0.append(Array(history)) }
                    properties.history = history
                }
        )

        if streaming {
            _ = try await session.streamResponse(to: "Complete").collect()
        } else {
            _ = try await session.respond(to: "Complete")
        }

        let history = try #require(histories.withLock { $0.first })
        #expect(history == Array(session.properties.history))
        #expect(session.transcript.count == history.count + 1)
        #expect(history.contains { if case .response = $0 { true } else { false } })
        #expect(history.contains { if case .reasoning = $0 { true } else { false } })
    }

    @Test(arguments: [false, true])
    func historyObserversSeeCompletionAndCallbackRollback(streaming: Bool) async throws {
        let completionObserved = Locked(false)
        let rollbackObserved = Locked(false)
        let session = LanguageModelSession(
            profile: LanguageModelSession.Profile { Instructions("Observe completion") }
                .model(LifecycleFixtureModel())
                .onPrompt { _ in
                    let properties = try #require(SessionPropertyBinding.values)
                    withObservationTracking {
                        _ = properties.history
                    } onChange: {
                        completionObserved.withLock { $0 = true }
                    }
                }
                .onResponse { _ in
                    let properties = try #require(SessionPropertyBinding.values)
                    withObservationTracking {
                        _ = properties.history
                    } onChange: {
                        rollbackObserved.withLock { $0 = true }
                    }
                    throw LifecycleFixtureError.rejected
                }
        )

        await #expect(throws: LifecycleFixtureError.self) {
            if streaming {
                _ = try await session.streamResponse(to: "Roll back").collect()
            } else {
                _ = try await session.respond(to: "Roll back")
            }
        }

        #expect(completionObserved.withLock { $0 })
        #expect(rollbackObserved.withLock { $0 })
        #expect(session.properties.history.count == 1)
    }

    @Test func nestedInstructionsReceiveReadOnlyHistory() {
        let writability = Locked<[Bool]>([])
        let session = LanguageModelSession(profile: HistoryBindingProfile(writability: writability))

        // Creating the session evaluates the body once, then the request evaluates it again.
        #expect(writability.withLock { $0 } == [true, false])
        _ = session.resolvedRequestContext()

        #expect(writability.withLock { $0 } == [true, false, true, false])
    }

    @Test func toolHistoryExcludesStaticInstructions() async {
        let session = LanguageModelSession(model: LifecycleFixtureModel(), instructions: "Static")
        let context = session.resolvedRequestContext()
        let history = await session.withProfileToolExecution(requestContext: context, currentRoundEntries: []) {
            session.properties.history
        }

        #expect(history.isEmpty)
        #expect(session.transcript.count == 1)
    }

    @Test(arguments: [false, true])
    func promptCallbackUsesTheActualRequestAfterHistoryMutation(streaming: Bool) async throws {
        let prompts = Locked<[String]>([])
        let session = LanguageModelSession(profile: PromptRemovingProfile(prompts: prompts))

        if streaming {
            _ = try await session.streamResponse(to: "Actual request").collect()
        } else {
            _ = try await session.respond(to: "Actual request")
        }

        #expect(prompts.withLock { $0 } == ["Actual request"])
    }

    @Test func concurrentStreamsKeepTheirOwnPromptCallbacks() async throws {
        let prompts = Locked<[String]>([])
        let session = LanguageModelSession(
            profile: LanguageModelSession.Profile { Instructions("Concurrent prompts") }
                .model(LifecycleFixtureModel())
                .onPrompt { (prompt: Transcript.Prompt) in
                    let text = prompt.segments.compactMap { segment in
                        if case .text(let text) = segment { return text.content }
                        return nil
                    }.joined()
                    prompts.withLock { $0.append(text) }
                }
        )
        let first = session.streamResponse(to: "First")
        let second = session.streamResponse(to: "Second")
        async let firstResponse = first.collect()
        async let secondResponse = second.collect()
        _ = try await (firstResponse, secondResponse)

        #expect(prompts.withLock { $0.sorted() } == ["First", "Second"])
    }

    @Test(arguments: [false, true])
    func callbackErrorsPropagateWithoutCommittingAResponse(streaming: Bool) async throws {
        let model = LifecycleFixtureModel()
        let session = LanguageModelSession(profile: ThrowingResponseProfile(model: model))

        if streaming {
            await #expect(throws: LifecycleFixtureError.self) {
                _ = try await session.streamResponse(to: "Fail").collect()
            }
        } else {
            await #expect(throws: LifecycleFixtureError.self) {
                _ = try await session.respond(to: "Fail")
            }
        }

        #expect(session.properties.history.count == 1)
        #expect(session.properties.history.allSatisfy { if case .prompt = $0 { true } else { false } })
    }

    @Test(arguments: [false, true])
    func promptFailureUsesTheProducingRequestPolicy(streaming: Bool) async throws {
        let state = PromptFailureProfileState()
        let session = LanguageModelSession(
            profile: PromptFailureProfile(state: state, model: LifecycleFixtureModel())
        )

        if streaming {
            await #expect(throws: LifecycleFixtureError.self) {
                _ = try await session.streamResponse(to: "Revert").collect()
            }
        } else {
            await #expect(throws: LifecycleFixtureError.self) {
                _ = try await session.respond(to: "Revert")
            }
        }
        #expect(session.properties.history.isEmpty)
        #expect(session.transcriptErrorHandlingPolicy == nil)

        state.useRevert.withLock { $0 = false }
        if streaming {
            await #expect(throws: LifecycleFixtureError.self) {
                _ = try await session.streamResponse(to: "Keep").collect()
            }
        } else {
            await #expect(throws: LifecycleFixtureError.self) {
                _ = try await session.respond(to: "Keep")
            }
        }
        #expect(session.properties.history.count == 1)
        guard case .prompt? = session.properties.history.first else {
            Issue.record("Expected the second request prompt to be retained")
            return
        }
        #expect(session.transcriptErrorHandlingPolicy == nil)
    }

    @Test func dynamicInstructionsAndToolsShareSessionProperties() async throws {
        let model = ProfileFixtureModel(id: "model", state: ProfileFixtureState())
        let session = LanguageModelSession(
            model: model,
            dynamicInstructions: PropertyInstructions()
        )
        session.properties.profileRevision = 4

        let context = session.resolvedRequestContext()
        #expect(context.instructions?.description == "Revision 4")

        let tool = PropertyFixtureTool()
        _ = try await session.withProfileToolExecution(
            requestContext: context,
            currentRoundEntries: []
        ) {
            try await tool.makeOutputSegments(from: GeneratedContent(properties: [:]))
        }
        #expect(session.properties.profileRevision == 5)
    }

    @Test func rehydrationKeepsCanonicalHistoryAndUsesTheCurrentProfile() async throws {
        let oldState = ProfileFixtureState()
        let model = ProfileFixtureModel(id: "model", state: oldState)
        let oldSession = LanguageModelSession(
            profile: FixtureProfile(state: oldState, first: model, second: model)
        )
        _ = try await oldSession.respond(to: "Old")
        let saved = oldSession.transcript

        let restoredState = ProfileFixtureState()
        restoredState.selectSecond()
        let restoredModel = ProfileFixtureModel(id: "restored", state: restoredState)
        let restored = LanguageModelSession(
            profile: FixtureProfile(
                state: restoredState,
                first: restoredModel,
                second: restoredModel
            ),
            history: saved
        )
        _ = try await restored.respond(to: "New")

        #expect(restoredState.requests.withLock { $0.last?.instructions } == "Profile B revision 0")
        #expect(restored.transcript.count == saved.count + 2)
        // The restored session keeps the saved instructions entry's ID
        // and replaces its content with the current profile's instructions.
        let instructions = restored.transcript.compactMap { entry -> Transcript.Instructions? in
            if case .instructions(let instructions) = entry { return instructions }
            return nil
        }
        #expect(instructions.map(\.id) == [saved.first?.id])
        #expect(instructions.first?.segments.map(\.description) == ["Profile B revision 0"])
    }

    @Test func transformedCurrentRoundDoesNotReplaceCanonicalTranscript() async throws {
        let state = ProfileFixtureState()
        let model = ProfileFixtureModel(id: "model-a", state: state)
        let session = LanguageModelSession(
            profile: FixtureProfile(state: state, first: model, second: model)
        )
        _ = try await session.respond(to: "First")
        let durableBefore = session.transcript
        let call = Transcript.ToolCall(
            id: "call-1",
            toolName: "fixture",
            arguments: GeneratedContent(properties: [:])
        )
        let output = Transcript.ToolOutput(
            id: call.id,
            toolName: call.toolName,
            segments: [.text(.init(content: "output"))]
        )
        let inFlight: [Transcript.Entry] = [
            .toolCalls(.init([call])),
            .toolOutput(output),
        ]

        let context = try await session.resolvedRequestContext(
            including: inFlight,
            options: .init()
        )

        #expect(context.transcript.contains { $0.id == output.id })
        #expect(state.transformedHistory.withLock { $0.last?.contains(output.id) } == true)
        #expect(session.transcript == durableBefore)
    }

    @Test func toolCallbacksUseProducingSnapshotAndSessionPropertiesStayIsolated() async throws {
        let state = ProfileFixtureState()
        let model = ProfileFixtureModel(id: "model-a", state: state)
        let first = LanguageModelSession(
            profile: FixtureProfile(state: state, first: model, second: model)
        )
        let second = LanguageModelSession(
            profile: FixtureProfile(state: state, first: model, second: model)
        )
        let call = Transcript.ToolCall(
            id: "call",
            toolName: "fixture",
            arguments: GeneratedContent(properties: [:])
        )
        let output = Transcript.ToolOutput(
            id: call.id,
            toolName: call.toolName,
            segments: [.text(.init(content: "done"))]
        )
        let request = try await first.resolvedRequestContext(including: [], options: .init())
        let unrelated = Transcript.Entry.prompt(
            .init(id: "unrelated", segments: [.text(.init(content: "Other request"))])
        )
        first.properties.history = [unrelated]
        let callEntry = Transcript.Entry.toolCalls(.init([call]))
        let outputEntry = Transcript.Entry.toolOutput(output)

        try await first.profileWillExecuteToolCall(
            call,
            requestContext: request,
            currentRoundEntries: [callEntry]
        )
        try await first.profileDidProduceToolOutput(
            for: call,
            output: output,
            requestContext: request,
            currentRoundEntries: [callEntry, outputEntry]
        )
        let toolHistory = await first.withProfileToolExecution(
            requestContext: request,
            currentRoundEntries: [callEntry, outputEntry]
        ) {
            first.properties.history.map(\.id)
        }

        #expect(first.properties.profileRevision == 1)
        #expect(second.properties.profileRevision == 0)
        #expect(state.callbackEvents.withLock { $0 } == ["call:call", "output:call"])
        #expect(
            state.callbackHistories.withLock { $0 }
                == [[callEntry.id], [callEntry.id, outputEntry.id]]
        )
        #expect(toolHistory == [callEntry.id, outputEntry.id])
    }

    @Test func callbackHistoryDoesNotDuplicateCanonicalEntries() async throws {
        let state = ProfileFixtureState()
        let model = ProfileFixtureModel(id: "model-a", state: state)
        let call = Transcript.ToolCall(
            id: "call",
            toolName: "fixture",
            arguments: GeneratedContent(properties: [:])
        )
        let output = Transcript.ToolOutput(
            id: call.id,
            toolName: call.toolName,
            segments: [.text(.init(content: "done"))]
        )
        let callEntry = Transcript.Entry.toolCalls(.init([call]))
        let outputEntry = Transcript.Entry.toolOutput(output)
        let session = LanguageModelSession(
            profile: FixtureProfile(state: state, first: model, second: model),
            history: [callEntry]
        )
        let request = try await session.resolvedRequestContext(including: [], options: .init())

        try await session.profileDidProduceToolOutput(
            for: call,
            output: output,
            requestContext: request,
            currentRoundEntries: [callEntry, outputEntry]
        )
        let toolHistory = await session.withProfileToolExecution(
            requestContext: request,
            currentRoundEntries: [callEntry, outputEntry]
        ) {
            session.properties.history.map(\.id)
        }

        #expect(state.callbackHistories.withLock { $0 } == [[callEntry.id, outputEntry.id]])
        #expect(toolHistory == [callEntry.id, outputEntry.id])
    }

    @Test func continuationHistoryMutationDoesNotCommitPendingEntries() async throws {
        let state = ProfileFixtureState()
        let model = ProfileFixtureModel(id: "model", state: state)
        let session = LanguageModelSession(profile: HistoryWritingProfile(model: model))
        _ = try await session.respond(to: "Durable")
        let durableBefore = session.transcript
        let call = Transcript.ToolCall(
            id: "pending-call",
            toolName: "fixture",
            arguments: GeneratedContent(properties: [:])
        )
        let output = Transcript.ToolOutput(
            id: call.id,
            toolName: call.toolName,
            segments: [.text(.init(content: "pending"))]
        )
        let pending: [Transcript.Entry] = [
            .toolCalls(.init([call])),
            .toolOutput(output),
        ]

        let context = try await session.resolvedRequestContext(
            including: pending,
            options: .init()
        )

        #expect(context.transcript.contains { $0.id == output.id })
        #expect(session.transcript == durableBefore)
    }

    enum UsageEntryPoint: CaseIterable {
        case prompt, schema, images
    }

    private enum UsageFailure: Error { case failed }

    @available(*, deprecated)
    @Test(arguments: UsageEntryPoint.allCases, [false, true])
    func profileCountsEachRequestBeforeResponseCompletes(entryPoint: UsageEntryPoint, fails: Bool) async throws {
        let usage = LanguageModelSession.Usage(
            input: .init(totalTokenCount: 13, cachedTokenCount: 0),
            output: .init(totalTokenCount: 5, reasoningTokenCount: 0)
        )
        let activeSession = Locked<LanguageModelSession?>(nil)
        let observed = Locked<LanguageModelSession.Usage?>(nil)
        var model = MockLanguageModel { _, _ in
            var requests = RequestsUsage()
            requests.add(usage)
            observed.withLock { $0 = activeSession.withLock { $0?.usage } }
            if fails { throw UsageFailure.failed }
            return #""Done""#
        }
        model.usage = usage
        let session = LanguageModelSession(
            profile: LanguageModelSession.Profile { Instructions("Request accounting") }.model(model)
        )
        activeSession.withLock { $0 = session }
        func respond() async throws {
            switch entryPoint {
            case .prompt:
                _ = try await session.respond(to: Prompt("Hi"))
            case .schema:
                _ = try await session.respond(to: Prompt("Hi"), schema: String.generationSchema)
            case .images:
                _ = try await session.respond(to: "Hi", images: [])
            }
        }
        if fails {
            await #expect(throws: UsageFailure.self) { try await respond() }
        } else {
            try await respond()
        }
        #expect(observed.withLock { $0 } == usage)
        #expect(session.usage == usage)
        #expect(!session.isResponding)
    }

    @available(*, deprecated)
    @Test(arguments: UsageEntryPoint.allCases, [false, true])
    func aStreamDoesNotReportUsageToItsSurroundingResponse(entryPoint: UsageEntryPoint, profile: Bool) async throws {
        let usage = LanguageModelSession.Usage(
            input: .init(totalTokenCount: 7, cachedTokenCount: 0),
            output: .init(totalTokenCount: 3, reasoningTokenCount: 0)
        )
        var model = MockLanguageModel { _, _ in
            var requests = RequestsUsage()
            requests.add(usage)
            return #""Done""#
        }
        model.usage = usage
        let session =
            profile
            ? LanguageModelSession(
                profile: LanguageModelSession.Profile { Instructions("Stream accounting") }.model(model)
            ) : LanguageModelSession(model: model)
        let channel = RequestUsageChannel { _ in }
        try await RequestUsageChannel.$current.withValue(channel) {
            switch entryPoint {
            case .prompt:
                _ = try await session.streamResponse(to: Prompt("Hi")).collect()
            case .schema:
                _ = try await session.streamResponse(to: Prompt("Hi"), schema: String.generationSchema).collect()
            case .images:
                _ = try await session.streamResponse(to: "Hi", images: []).collect()
            }
        }
        #expect(channel.reportedUsage == .zero)
        #expect(session.usage == usage)
        #expect(!session.isResponding)
    }

    @Test(arguments: [false, true], [false, true])
    func modelHandoffPreservesFinalAndEarlierRequestUsage(streaming: Bool, finalReportsUsage: Bool) async throws {
        let prefix = LanguageModelSession.Usage(
            input: .init(totalTokenCount: 11, cachedTokenCount: 0),
            output: .init(totalTokenCount: 3, reasoningTokenCount: 0)
        )
        let earlier = LanguageModelSession.Usage(
            input: .init(totalTokenCount: 7, cachedTokenCount: 0),
            output: .init(totalTokenCount: 2, reasoningTokenCount: 0)
        )
        let final =
            finalReportsUsage
            ? LanguageModelSession.Usage(
                input: .init(totalTokenCount: 5, cachedTokenCount: 0),
                output: .init(totalTokenCount: 1, reasoningTokenCount: 0)
            ) : .zero
        let model = HandoffUsageModel(requests: .init(earlier: earlier, final: final))
        let session = LanguageModelSession(
            profile: LanguageModelSession.Profile { Instructions("Usage handoff") }.model(model)
        )
        let context = session.resolvedRequestContext()
        let call = Transcript.ToolCall(id: "earlier-call", toolName: "fixture", arguments: .init(properties: [:]))
        let entries: [Transcript.Entry] = [
            .toolCalls(.init([call])),
            .toolOutput(.init(id: call.id, toolName: call.toolName, segments: [.text(.init(content: "Earlier"))])),
        ]
        let response: LanguageModelSession.Response<String>
        if streaming {
            let stream: LanguageModelSession.ResponseStream<String> = try #require(
                session.profileContinuationStream(
                    ifSelectedModelDiffersFrom: UUID(),
                    requestContext: context,
                    prompt: Prompt("Continue"),
                    generating: String.self,
                    schema: String.generationSchema,
                    includeSchemaInPrompt: true,
                    prefixEntries: entries,
                    prefixUsage: prefix,
                    prefixText: ""
                )
            )
            response = try await stream.collect()
        } else {
            response = try #require(
                try await session.profileContinuationResponse(
                    ifSelectedModelDiffersFrom: UUID(),
                    requestContext: context,
                    prompt: Prompt("Continue"),
                    generating: String.self,
                    schema: String.generationSchema,
                    includeSchemaInPrompt: true,
                    prefixEntries: entries,
                    prefixUsage: prefix,
                    prefixText: ""
                )
            )
        }
        var total = prefix
        total.add(earlier)
        let expectedEarlier = total
        total.add(final)
        #expect(response.usage == final)
        #expect(response.requests.earlier == expectedEarlier)
        #expect(response.requests.total == total)
    }

    @Test func modelHandoffIsSkippedForTheInitialRequest() async throws {
        let session = LanguageModelSession(
            profile: LifecycleFixtureProfile(
                state: LifecycleFixtureState(),
                model: LifecycleFixtureModel()
            )
        )
        let context = try await session.resolvedRequestContext(including: [], options: .init())
        let response: LanguageModelSession.Response<String>? = try await session.profileContinuationResponse(
            ifSelectedModelDiffersFrom: UUID(),
            requestContext: context,
            prompt: Prompt("Initial"),
            generating: String.self,
            schema: String.generationSchema,
            includeSchemaInPrompt: true,
            prefixEntries: [],
            prefixUsage: .zero,
            prefixText: ""
        )
        let stream: LanguageModelSession.ResponseStream<String>? = session.profileContinuationStream(
            ifSelectedModelDiffersFrom: UUID(),
            requestContext: context,
            prompt: Prompt("Initial"),
            generating: String.self,
            schema: String.generationSchema,
            includeSchemaInPrompt: true,
            prefixEntries: [],
            prefixUsage: .zero,
            prefixText: ""
        )

        #expect(response == nil)
        #expect(stream == nil)
    }

    @Test func profileErrorPolicyDoesNotLeakIntoTheNextProfile() async throws {
        let state = LifecycleFixtureState()
        let session = LanguageModelSession(
            profile: ErrorPolicyProfile(state: state, model: FailingProfileModel())
        )
        session.transcriptErrorHandlingPolicy = .preserveTranscript

        await #expect(throws: LifecycleFixtureError.self) {
            _ = try await session.respond(to: "Revert")
        }
        #expect(session.properties.history.isEmpty)

        state.useSecond.withLock { $0 = true }
        await #expect(throws: LifecycleFixtureError.self) {
            _ = try await session.streamResponse(to: "Preserve").collect()
        }
        #expect(session.properties.history.count == 1)
        #expect(session.properties.history.allSatisfy { if case .prompt = $0 { true } else { false } })
        #expect(session.transcriptErrorHandlingPolicy == .preserveTranscript)
    }

    @Test func requestResolutionThrowsForAMissingModelBeforeLifecycleActionsRun() async throws {
        let state = LifecycleFixtureState()
        let session = LanguageModelSession(
            profile: LanguageModelSession.Profile { Instructions("No model") }
                .onActivate { state.record("activate") }
                .onPrompt { _ in state.record("prompt") }
        )

        await #expect(throws: LanguageModelSession.DynamicProfileError.missingModel) {
            _ = try await session.resolvedRequestContext(including: [])
        }
        #expect(state.events.withLock { $0 }.isEmpty)
    }

    @Test func requestResolutionForAMissingModelKeepsTheHistory() async throws {
        let prompt = Transcript.Entry.prompt(.init(segments: [.text(.init(content: "Kept"))]))
        let session = LanguageModelSession(profile: HistoryClearingProfileWithoutModel(), history: [prompt])

        await #expect(throws: LanguageModelSession.DynamicProfileError.missingModel) {
            _ = try await session.resolvedRequestContext(including: [])
        }
        #expect(Array(session.properties.history) == [prompt])
    }

    @Test(arguments: [false, true])
    func switchingToAProfileWithoutAModelKeepsTheActiveProfile(streaming: Bool) async throws {
        let state = LifecycleFixtureState()
        let session = LanguageModelSession(profile: MissingModelSwitchProfile(state: state))
        _ = try await session.respond(to: "First")
        let transcript = session.transcript.map(\.id)

        state.useSecond.withLock { $0 = true }
        await #expect(throws: LanguageModelSession.DynamicProfileError.missingModel) {
            if streaming {
                _ = try await session.streamResponse(to: "Second").collect()
            } else {
                _ = try await session.respond(to: "Second")
            }
        }

        #expect(state.events.withLock { $0 } == ["activate:A", "prompt:A"])
        #expect(session.transcript.map(\.id) == transcript)
    }
}

private struct HistoryClearingProfileWithoutModel: LanguageModelSession.DynamicProfile, @unchecked Sendable {
    @SessionProperty(\.history) private var history

    var body: some LanguageModelSession.DynamicProfile {
        history.removeAll()
        return LanguageModelSession.Profile { Instructions("Clears history without a model") }
    }
}

private struct MissingModelSwitchProfile: LanguageModelSession.DynamicProfile {
    let state: LifecycleFixtureState

    var body: some LanguageModelSession.DynamicProfile {
        if state.useSecond.withLock({ $0 }) {
            LanguageModelSession.Profile { Instructions("Profile B without a model") }
                .onActivate { state.record("activate:B") }
                .onPrompt { _ in state.record("prompt:B") }
        } else {
            LanguageModelSession.Profile { Instructions("Profile A") }
                .model(LifecycleFixtureModel())
                .onActivate { state.record("activate:A") }
                .onDeactivate { state.record("deactivate:A") }
                .onPrompt { _ in state.record("prompt:A") }
        }
    }
}

private struct FixtureProfile: LanguageModelSession.DynamicProfile, @unchecked Sendable {
    let state: ProfileFixtureState
    let first: ProfileFixtureModel
    let second: ProfileFixtureModel
    @SessionProperty(\.profileRevision) private var revision
    @SessionProperty(\.history) private var history

    var body: some LanguageModelSession.DynamicProfile {
        if state.usesSecond {
            LanguageModelSession.Profile {
                Instructions("Profile B revision \(revision)")
                FixtureProfileTool()
            }
            .model(second)
            .temperature(0.8)
            .maximumResponseTokens(128)
            .reasoningLevel(.deep)
            .includeSchemaInPrompt(true)
            .historyTransform(recordingTransform)
            .onToolCall(perform: recordCall)
            .onToolOutput(perform: recordOutput)
        } else {
            LanguageModelSession.Profile {
                Instructions("Profile A revision \(revision)")
                FixtureProfileTool()
            }
            .model(first)
            .temperature(0.2)
            .maximumResponseTokens(64)
            .reasoningLevel(.light)
            .includeSchemaInPrompt(false)
            .historyTransform(recordingTransform)
            .onToolCall(perform: recordCall)
            .onToolOutput(perform: recordOutput)
        }
    }

    private func recordingTransform(_ entries: [Transcript.Entry]) -> [Transcript.Entry] {
        state.transformedHistory.withLock { $0.append(entries.map(\.id)) }
        return entries
    }

    private func recordCall(_ call: Transcript.ToolCall) async throws {
        state.callbackEvents.withLock { $0.append("call:\(call.id)") }
        state.callbackHistories.withLock { $0.append(history.map(\.id)) }
    }

    private func recordOutput(
        _ call: Transcript.ToolCall,
        _ output: Transcript.ToolOutput
    ) async throws {
        revision += 1
        state.callbackEvents.withLock { $0.append("output:\(output.id)") }
        state.callbackHistories.withLock { $0.append(history.map(\.id)) }
    }
}

private struct FixtureProfileTool: Tool {
    let name = "fixture"
    let description = "Fixture"

    @Generable
    struct Arguments {}

    func call(arguments: Arguments) async throws -> String { "done" }
}

private struct HandoffUsageModel: LanguageModel {
    typealias UnavailableReason = Never
    let requests: RequestsUsage

    func respond<Content: Generable>(
        within session: LanguageModelSession,
        to prompt: Prompt,
        generating type: Content.Type,
        includeSchemaInPrompt: Bool,
        options: GenerationOptions
    ) async throws -> LanguageModelSession.Response<Content> {
        let raw = GeneratedContent("Final")
        return .init(content: try Content(raw), rawContent: raw, transcriptEntries: [], requests: requests)
    }

    func streamResponse<Content: Generable>(
        within session: LanguageModelSession,
        to prompt: Prompt,
        generating type: Content.Type,
        includeSchemaInPrompt: Bool,
        options: GenerationOptions
    ) -> sending LanguageModelSession.ResponseStream<Content> {
        .init(
            stream: AsyncThrowingStream { continuation in
                do {
                    let raw = GeneratedContent("Final")
                    continuation.yield(
                        .init(content: try Content(raw).asPartiallyGenerated(), rawContent: raw, requests: requests)
                    )
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
        )
    }
}

private struct ProfileFixtureModel: LanguageModel {
    typealias UnavailableReason = Never
    let id: String
    let state: ProfileFixtureState

    func prewarm(for session: LanguageModelSession, promptPrefix: Prompt?) {
        state.prewarms.withLock { $0.append("\(id):\(promptPrefix?.description ?? "")") }
    }

    func logFeedbackAttachment(
        within session: LanguageModelSession,
        sentiment: LanguageModelFeedback.Sentiment?,
        issues: [LanguageModelFeedback.Issue],
        desiredOutput: Transcript.Entry?
    ) -> Data {
        state.feedback.withLock { $0.append(id) }
        return Data(id.utf8)
    }

    func respond<Content>(
        within session: LanguageModelSession,
        to prompt: Prompt,
        generating type: Content.Type,
        includeSchemaInPrompt: Bool,
        options: GenerationOptions
    ) async throws -> LanguageModelSession.Response<Content> where Content: Generable {
        let context = try await session.resolvedRequestContext(including: [], options: options)
        state.requests.withLock {
            $0.append(
                .init(
                    modelID: id,
                    instructions: context.instructions?.description,
                    temperature: context.options.temperature,
                    maximumResponseTokens: context.options.maximumResponseTokens,
                    toolCallingMode: context.options.toolCallingMode,
                    reasoningLevel: context.contextOptions.reasoningLevel,
                    includeSchemaInPrompt: includeSchemaInPrompt
                )
            )
        }
        let raw = GeneratedContent("response")
        return .init(content: try Content(raw), rawContent: raw, transcriptEntries: [])
    }

    func streamResponse<Content>(
        within session: LanguageModelSession,
        to prompt: Prompt,
        generating type: Content.Type,
        includeSchemaInPrompt: Bool,
        options: GenerationOptions
    ) -> sending LanguageModelSession.ResponseStream<Content> where Content: Generable {
        let stream = AsyncThrowingStream<LanguageModelSession.ResponseStream<Content>.Snapshot, any Error> {
            continuation in
            let task = Task {
                do {
                    let response: LanguageModelSession.Response<Content> = try await respond(
                        within: session,
                        to: prompt,
                        generating: type,
                        includeSchemaInPrompt: includeSchemaInPrompt,
                        options: options
                    )
                    continuation.yield(
                        .init(
                            content: response.content.asPartiallyGenerated(),
                            rawContent: response.rawContent
                        )
                    )
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
        return .init(stream: stream)
    }
}

private final class ProfileFixtureState: @unchecked Sendable {
    struct Request: Equatable {
        let modelID: String
        let instructions: String?
        let temperature: Double?
        let maximumResponseTokens: Int?
        let toolCallingMode: GenerationOptions.ToolCallingMode?
        let reasoningLevel: ContextOptions.ReasoningLevel?
        let includeSchemaInPrompt: Bool
    }

    private let selection = Locked(false)
    let requests = Locked<[Request]>([])
    let transformedHistory = Locked<[[String]]>([])
    let callbackEvents = Locked<[String]>([])
    let callbackHistories = Locked<[[String]]>([])
    let prewarms = Locked<[String]>([])
    let feedback = Locked<[String]>([])

    var usesSecond: Bool { selection.withLock { $0 } }
    func selectSecond() { selection.withLock { $0 = true } }
}

private struct PropertyInstructions: DynamicInstructions, @unchecked Sendable {
    @SessionProperty(\.profileRevision) private var revision

    var body: some DynamicInstructions {
        Instructions("Revision \(revision)")
    }
}

private struct PropertyFixtureTool: Tool, @unchecked Sendable {
    let name = "property"
    let description = "Updates a session property"
    @SessionProperty(\.profileRevision) private var revision

    @Generable struct Arguments {}

    func call(arguments: Arguments) async throws -> String {
        revision += 1
        return "updated"
    }
}

private enum LifecycleFixtureError: Error {
    case rejected
}

private struct HistoryBindingProfile: LanguageModelSession.DynamicProfile, @unchecked Sendable {
    let writability: Locked<[Bool]>

    var body: some LanguageModelSession.DynamicProfile {
        writability.withLock { $0.append(SessionPropertyBinding.history?.isWritable ?? false) }
        return LanguageModelSession.Profile { HistoryBindingInstructions(writability: writability) }
            .model(LifecycleFixtureModel())
    }
}

private struct HistoryBindingInstructions: DynamicInstructions, @unchecked Sendable {
    let writability: Locked<[Bool]>

    var body: some DynamicInstructions {
        writability.withLock { $0.append(SessionPropertyBinding.history?.isWritable ?? true) }
        return Instructions("Read-only instructions")
    }
}

private struct PromptRemovingProfile: LanguageModelSession.DynamicProfile, @unchecked Sendable {
    let prompts: Locked<[String]>
    @SessionProperty(\.history) private var history

    var body: some LanguageModelSession.DynamicProfile {
        history = []
        return LanguageModelSession.Profile { Instructions("Removed prompt") }
            .model(LifecycleFixtureModel())
            .onPrompt { (prompt: Transcript.Prompt) in
                let text = prompt.segments.compactMap { segment in
                    if case .text(let text) = segment { return text.content }
                    return nil
                }.joined()
                prompts.withLock { $0.append(text) }
            }
    }
}

private actor ConcurrentCallbackProbe {
    private(set) var invocationCount = 0
    private var firstInvocationWaiter: CheckedContinuation<Void, Never>?
    private var firstInvocationRelease: CheckedContinuation<Void, Never>?

    func recordInvocation() async {
        invocationCount += 1
        guard invocationCount == 1 else { return }
        firstInvocationWaiter?.resume()
        firstInvocationWaiter = nil
        await withCheckedContinuation { firstInvocationRelease = $0 }
    }

    func waitUntilFirstInvocation() async {
        guard invocationCount == 0 else { return }
        await withCheckedContinuation { firstInvocationWaiter = $0 }
    }

    func releaseFirstInvocation() {
        firstInvocationRelease?.resume()
        firstInvocationRelease = nil
    }
}

private final class LifecycleFixtureState: @unchecked Sendable {
    let useSecond = Locked(false)
    let events = Locked<[String]>([])

    func record(_ value: String) {
        events.withLock { $0.append(value) }
    }
}

private enum FirstErasedProfile {}
private enum SecondErasedProfile {}

private struct ErasedLeafProfile<Identity>: LanguageModelSession.DynamicProfile {
    var body: some LanguageModelSession.DynamicProfile {
        LanguageModelSession.Profile { Instructions("Same leaf type") }
    }
}

private struct ErasedRoutingProfile: LanguageModelSession.DynamicProfile {
    let state: LifecycleFixtureState

    var body: some LanguageModelSession.DynamicProfile {
        let second = state.useSecond.withLock { $0 }
        let profile =
            second
            ? LanguageModelSession.AnyDynamicProfile(ErasedLeafProfile<SecondErasedProfile>())
            : LanguageModelSession.AnyDynamicProfile(ErasedLeafProfile<FirstErasedProfile>())
        let label = second ? "B" : "A"
        return profile.model(LifecycleFixtureModel())
            .onActivate { state.record("activate:\(label)") }
            .onDeactivate { state.record("deactivate:\(label)") }
    }
}

private struct HistoryEditingLifecycleProfile: LanguageModelSession.DynamicProfile {
    let state: LifecycleFixtureState
    let first: String
    let second: String
    let seen: Locked<[[String]]>

    var body: some LanguageModelSession.DynamicProfile {
        if state.useSecond.withLock({ $0 }) {
            LanguageModelSession.Profile { Instructions("B") }
                .model(LifecycleFixtureModel())
                .onActivate {
                    guard let properties = SessionPropertyBinding.values else { return }
                    seen.withLock { $0.append(properties.history.map(\.id)) }
                    properties.history.removeAll { $0.id == second }
                }
                .onPrompt { _ in
                    let properties = try #require(SessionPropertyBinding.values)
                    seen.withLock { $0.append(properties.history.map(\.id)) }
                }
        } else {
            LanguageModelSession.Profile { Instructions("A") }
                .model(LifecycleFixtureModel())
                .onDeactivate {
                    guard let properties = SessionPropertyBinding.values else { return }
                    properties.history.removeAll { $0.id == first }
                }
        }
    }
}

private struct CountingNativeInstructions: DynamicInstructions {
    @SessionProperty(\.profileRevision) private var revision

    var body: some DynamicInstructions {
        revision += 1
        return Instructions("Revision \(revision)")
    }
}

private struct LifecycleFixtureProfile: LanguageModelSession.DynamicProfile, @unchecked Sendable {
    let state: LifecycleFixtureState
    let model: LifecycleFixtureModel

    var body: some LanguageModelSession.DynamicProfile {
        if state.useSecond.withLock({ $0 }) {
            profile(label: "B")
        } else {
            profile(label: "A")
        }
    }

    private func profile(label: String) -> some LanguageModelSession.DynamicProfile {
        LanguageModelSession.Profile { Instructions("Lifecycle \(label)") }
            .model(model)
            .onActivate { state.record("inner-activate:\(label)") }
            .onDeactivate { state.record("inner-deactivate:\(label)") }
            .onPrompt { state.record("inner-prompt:\(label)") }
            .onReasoning { state.record("inner-reasoning:\(label)") }
            .onResponse { state.record("inner-response:\(label)") }
            .onActivate { state.record("outer-activate:\(label)") }
            .onDeactivate { state.record("outer-deactivate:\(label)") }
            .onPrompt { state.record("outer-prompt:\(label)") }
            .onReasoning { state.record("outer-reasoning:\(label)") }
            .onResponse { state.record("outer-response:\(label)") }
    }
}

private struct ThrowingResponseProfile: LanguageModelSession.DynamicProfile {
    let model: LifecycleFixtureModel

    var body: some LanguageModelSession.DynamicProfile {
        LanguageModelSession.Profile { Instructions("Throw after response") }
            .model(model)
            .onResponse { throw LifecycleFixtureError.rejected }
    }
}

private struct HistoryWritingProfile: LanguageModelSession.DynamicProfile {
    let model: ProfileFixtureModel
    @SessionProperty(\.history) private var history

    var body: some LanguageModelSession.DynamicProfile {
        history = history.filter { entry in
            if case .toolCalls = entry { return false }
            if case .toolOutput = entry { return false }
            return true
        }
        return LanguageModelSession.Profile { Instructions("History") }
            .model(model)
    }
}

private struct ErrorPolicyProfile: LanguageModelSession.DynamicProfile, @unchecked Sendable {
    let state: LifecycleFixtureState
    let model: FailingProfileModel

    var body: some LanguageModelSession.DynamicProfile {
        if state.useSecond.withLock({ $0 }) {
            LanguageModelSession.Profile { Instructions("Caller policy") }
                .model(model)
        } else {
            LanguageModelSession.Profile { Instructions("Profile policy") }
                .model(model)
                .transcriptErrorHandlingPolicy(.revertTranscript)
        }
    }
}

private final class PromptFailureProfileState: @unchecked Sendable {
    let useRevert = Locked(true)
}

private struct PromptFailureProfile: LanguageModelSession.DynamicProfile, @unchecked Sendable {
    let state: PromptFailureProfileState
    let model: LifecycleFixtureModel

    var body: some LanguageModelSession.DynamicProfile {
        if state.useRevert.withLock({ $0 }) {
            LanguageModelSession.Profile { Instructions("Revert prompt failures") }
                .model(model)
                .transcriptErrorHandlingPolicy(.revertTranscript)
                .onPrompt { throw LifecycleFixtureError.rejected }
        } else {
            LanguageModelSession.Profile { Instructions("Keep prompt failures") }
                .model(model)
                .onPrompt { throw LifecycleFixtureError.rejected }
        }
    }
}

private struct FailingProfileModel: LanguageModel {
    typealias UnavailableReason = Never

    func respond<Content>(
        within session: LanguageModelSession,
        to prompt: Prompt,
        generating type: Content.Type,
        includeSchemaInPrompt: Bool,
        options: GenerationOptions
    ) async throws -> LanguageModelSession.Response<Content> where Content: Generable {
        throw LifecycleFixtureError.rejected
    }

    func streamResponse<Content>(
        within session: LanguageModelSession,
        to prompt: Prompt,
        generating type: Content.Type,
        includeSchemaInPrompt: Bool,
        options: GenerationOptions
    ) -> sending LanguageModelSession.ResponseStream<Content> where Content: Generable {
        .init(stream: AsyncThrowingStream { $0.finish(throwing: LifecycleFixtureError.rejected) })
    }
}

private struct LifecycleFixtureModel: LanguageModel {
    typealias UnavailableReason = Never

    func respond<Content>(
        within session: LanguageModelSession,
        to prompt: Prompt,
        generating type: Content.Type,
        includeSchemaInPrompt: Bool,
        options: GenerationOptions
    ) async throws -> LanguageModelSession.Response<Content> where Content: Generable {
        let raw = GeneratedContent("response")
        let reasoning = Transcript.Entry.reasoning(
            .init(segments: [.text(.init(content: "reasoning"))])
        )
        return .init(
            content: try Content(raw),
            rawContent: raw,
            transcriptEntries: [reasoning]
        )
    }

    func streamResponse<Content>(
        within session: LanguageModelSession,
        to prompt: Prompt,
        generating type: Content.Type,
        includeSchemaInPrompt: Bool,
        options: GenerationOptions
    ) -> sending LanguageModelSession.ResponseStream<Content> where Content: Generable {
        let stream = AsyncThrowingStream<LanguageModelSession.ResponseStream<Content>.Snapshot, any Error> {
            continuation in
            let task = Task {
                do {
                    let response: LanguageModelSession.Response<Content> = try await respond(
                        within: session,
                        to: prompt,
                        generating: type,
                        includeSchemaInPrompt: includeSchemaInPrompt,
                        options: options
                    )
                    continuation.yield(
                        .init(
                            content: response.content.asPartiallyGenerated(),
                            rawContent: response.rawContent,
                            transcriptEntries: response.transcriptEntries
                        )
                    )
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
        return .init(stream: stream)
    }
}
