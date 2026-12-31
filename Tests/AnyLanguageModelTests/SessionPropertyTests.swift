import Foundation
import Observation
import Testing

@_spi(Compatibility) @testable import AnyLanguageModel

extension SessionPropertyValues {
    @SessionPropertyEntry var revision = 0
    @SessionPropertyEntry var optionalSelection: String? = nil
    @SessionPropertyEntry var optionalTone: String? = "warm"
    @SessionPropertyEntry var nestedOptional: Int?? = .some(.none)
    @SessionPropertyEntry var items: [Int] = []
    @SessionPropertyEntry var mode: SessionPropertyMode = .first
    @SessionPropertyEntry var counter = SessionPropertyCounter()
    @SessionPropertyEntry var annotatedCounter: SessionPropertyCounter = .init()
}

final class SessionPropertyCounter: @unchecked Sendable {
    var count = 0
}

enum SessionPropertyMode {
    case first
    case second
}

@Suite("Session properties")
struct SessionPropertyTests {
    @Test(arguments: [false, true])
    func executionToolsCarryPropertiesIntoDetachedExecution(dynamic: Bool) async throws {
        let session =
            dynamic
            ? LanguageModelSession(
                model: SessionPropertyFixtureModel(),
                dynamicInstructions: PropertyToolInstructions()
            )
            : LanguageModelSession(
                model: SessionPropertyFixtureModel(),
                tools: [PropertyBoundTool()],
                instructions: "Static"
            )
        let earlier = Transcript.Entry.prompt(.init(segments: [.text(.init(content: "Earlier"))]))
        session.properties.history = [earlier]
        session.properties.revision = 7
        let context = session.resolvedRequestContext()
        #expect(context.tools.first is PropertyBoundTool)
        let tool = try #require(context.toolsForExecution(in: session).first)
        let output = try await Task.detached {
            #expect(SessionPropertyBinding.values == nil)
            return try await tool.makeOutputSegments(from: GeneratedContent("read"))
        }.value

        switch try #require(output.first) {
        case .text(let text):
            #expect(text.content == "revision:7 history:1")
        case .structure(let structured):
            #expect(try String(structured.content) == "revision:7 history:1")
        case .image:
            Issue.record("Unexpected image output")
        }
        #expect(session.properties.revision == 8)
        #expect(Array(session.properties.history) == [earlier])
        #expect(SessionPropertyBinding.values == nil)
    }

    @Test func propertyDefaultsCanReadAnotherProperty() {
        let session = LanguageModelSession(model: SessionPropertyFixtureModel())
        SessionPropertyBinding.$values.withValue(session.properties) {
            #expect(session.properties[DerivedPropertyKey.self] == 42)
            session.properties[BasePropertyKey.self] = 7
            #expect(session.properties[DerivedPropertyKey.self] == 42)
        }
    }

    @available(*, deprecated)
    @Test(arguments: [false, true], [false, true])
    func replacingHistoryDiscardsStaleGenerationCommits(streaming: Bool, images: Bool) async throws {
        let (started, start) = AsyncStream<Void>.makeStream()
        let (resume, resumeContinuation) = AsyncStream<Void>.makeStream()
        let session = LanguageModelSession(
            model: PausedHistoryModel(started: start, resume: resume),
            instructions: "Keep instructions"
        )
        let request = Task {
            if streaming {
                let stream =
                    images
                    ? session.streamResponse(to: "Old request", images: [])
                    : session.streamResponse(to: "Old request")
                return try await stream.collect().content
            }
            let response =
                try await images
                ? session.respond(to: "Old request", images: [])
                : session.respond(to: "Old request")
            return response.content
        }
        for await _ in started.prefix(1) {}
        let replacement = Transcript.Entry.prompt(.init(segments: [.text(.init(content: "New conversation"))]))
        session.properties.history = [replacement]
        resumeContinuation.yield()

        #expect(try await request.value == "Done")
        #expect(Array(session.properties.history) == [replacement])
        #expect(session.transcript.count == 2)
        #expect(!session.isResponding)
    }

    @Test func replacingHistoryDiscardsStaleStreamingFailureCheckpoint() async {
        let (started, start) = AsyncStream<Void>.makeStream()
        let (resume, resumeContinuation) = AsyncStream<Void>.makeStream()
        let session = LanguageModelSession(model: PausedHistoryModel(started: start, resume: resume, fail: true))
        session.transcriptErrorHandlingPolicy = .preserveTranscript
        let request = Task { try await session.streamResponse(to: "Old request").collect() }
        for await _ in started.prefix(1) {}
        let replacement = Transcript.Entry.prompt(.init(segments: [.text(.init(content: "New conversation"))]))
        session.properties.history = [replacement]
        resumeContinuation.yield()

        await #expect(throws: PausedHistoryError.self) { try await request.value }
        #expect(Array(session.properties.history) == [replacement])
        #expect(!session.isResponding)
    }

    @Test func dynamicInstructionsReadAndUpdateSessionProperties() {
        let session = LanguageModelSession(
            model: SessionPropertyFixtureModel(),
            dynamicInstructions: SessionPropertyFixtureInstructions()
        )

        #expect(session.properties.revision == 0)
        let first = session.resolvedRequestContext()
        let second = session.resolvedRequestContext()

        #expect(first.instructions?.description == "Revision 0")
        #expect(second.instructions?.description == "Revision 1")
        #expect(session.properties.revision == 2)
    }

    @Test func historyIsInstructionFreeAndUsesTheCurrentRequestSnapshot() {
        let prompt = Transcript.Entry.prompt(
            Transcript.Prompt(segments: [.text(.init(content: "Earlier"))])
        )
        let session = LanguageModelSession(
            model: SessionPropertyFixtureModel(),
            dynamicInstructions: SessionPropertyHistoryInstructions(),
            history: [prompt]
        )

        let context = session.resolvedRequestContext()

        #expect(context.instructions?.description == "History count 1")
        #expect(context.transcript.count == 2)
        #expect(Array(session.properties.history) == [prompt])
    }

    // The blocked resolution runs outside the cooperative pool.
    @available(macOS 15.0, iOS 18.0, macCatalyst 18.0, tvOS 18.0, watchOS 11.0, visionOS 2.0, *)
    @Test func requestUsesOneHistorySnapshotDuringDynamicResolution() async {
        let initial = Transcript.Entry.prompt(
            Transcript.Prompt(segments: [.text(.init(content: "Initial"))])
        )
        let replacement = Transcript.Entry.prompt(
            Transcript.Prompt(segments: [.text(.init(content: "Replacement"))])
        )
        let (started, startedContinuation) = AsyncStream<Void>.makeStream()
        let resume = DispatchSemaphore(value: 0)
        let session = LanguageModelSession(
            model: SessionPropertyFixtureModel(),
            dynamicInstructions: BlockingHistoryInstructions(
                started: startedContinuation,
                resume: resume
            ),
            history: [initial]
        )

        let request = Task.detached(executorPreference: BlockingTaskExecutor()) {
            session.resolvedRequestContext()
        }
        for await _ in started.prefix(1) {}
        session.properties.history = [replacement]
        resume.signal()
        let context = await request.value

        #expect(context.instructions?.description == "History count 1")
        #expect(
            context.transcript.filter { entry in
                if case .instructions = entry { return false }
                return true
            } == [initial]
        )
        #expect(Array(session.properties.history) == [replacement])
    }

    @Test func replacingHistoryNotifiesTranscriptObservers() {
        let session = LanguageModelSession(model: SessionPropertyFixtureModel())
        let changed = Locked(false)
        let prompt = Transcript.Entry.prompt(
            Transcript.Prompt(segments: [.text(.init(content: "Replacement"))])
        )

        withObservationTracking {
            _ = session.transcript
        } onChange: {
            changed.withLock { $0 = true }
        }
        session.properties.history = [prompt]

        #expect(changed.withLock { $0 })
    }

    @Test func generatedPropertiesParticipateInObservation() {
        let session = LanguageModelSession(model: SessionPropertyFixtureModel())
        let changed = Locked(false)

        withObservationTracking {
            _ = session.properties.revision
        } onChange: {
            changed.withLock { $0 = true }
        }
        session.properties.revision = 1

        #expect(changed.withLock { $0 })
    }

    @Test func generatedPropertiesPreserveExplicitTypeContext() {
        let session = LanguageModelSession(model: SessionPropertyFixtureModel())

        #expect(session.properties.optionalSelection == nil)
        #expect(session.properties.items.isEmpty)
        #expect(session.properties.mode == .first)
        session.properties.optionalSelection = "selected"
        session.properties.items = [1, 2]
        session.properties.mode = .second
        #expect(session.properties.optionalSelection == "selected")
        #expect(session.properties.items == [1, 2])
        #expect(session.properties.mode == .second)
    }

    /// As in Foundation Models, an optional property reads its default until it's set,
    /// and a property set to `nil` stays `nil`.
    @Test func optionalPropertiesReadTheirDefaultUntilSet() {
        let session = LanguageModelSession(model: SessionPropertyFixtureModel())
        #expect(session.properties.optionalTone == "warm")
        session.properties.optionalTone = nil
        #expect(session.properties.optionalTone == nil)
        session.properties.optionalTone = "cool"
        #expect(session.properties.optionalTone == "cool")
        session.properties.optionalTone = nil
        #expect(session.properties.optionalTone == nil)

        // Setting `nil` before the first read also replaces the default.
        let other = LanguageModelSession(model: SessionPropertyFixtureModel())
        other.properties.optionalTone = nil
        #expect(other.properties.optionalTone == nil)

        // A change in place starts from the default.
        let appended = LanguageModelSession(model: SessionPropertyFixtureModel())
        appended.properties.optionalTone?.append("er")
        #expect(appended.properties.optionalTone == "warmer")
    }

    @Test func nestedOptionalPropertiesKeepEachLevel() {
        let session = LanguageModelSession(model: SessionPropertyFixtureModel())
        #expect(session.properties.nestedOptional == .some(.none))
        session.properties.nestedOptional = .none
        #expect(session.properties.nestedOptional == .none)
        session.properties.nestedOptional = .some(.none)
        #expect(session.properties.nestedOptional == .some(.none))
        session.properties.nestedOptional = 3
        #expect(session.properties.nestedOptional == 3)
    }

    @Test func optionalDefaultsAreEvaluatedOncePerSession() {
        let session = LanguageModelSession(model: SessionPropertyFixtureModel())
        let evaluations = Locked(0)
        CountedOptionalKey.$evaluations.withValue(evaluations) {
            #expect(session.properties[CountedOptionalKey.self] == 1)
            #expect(session.properties[CountedOptionalKey.self] == 1)
        }
        #expect(evaluations.withLock { $0 } == 1)
    }

    /// A nested profile and its dynamic instructions read the default, and then an explicit `nil`.
    @Test func nestedProfilesReadOptionalDefaults() {
        let session = LanguageModelSession(profile: OptionalToneProfile())
        #expect(session.resolvedRequestContext().instructions?.description == "Profile warm, instructions warm")
        session.properties.optionalTone = nil
        #expect(session.resolvedRequestContext().instructions?.description == "Profile none, instructions none")
    }

    @Test func historyObservationTracksSessionTranscriptChanges() async throws {
        let session = LanguageModelSession(model: CompletingSessionPropertyModel())
        let changed = Locked(false)

        withObservationTracking {
            _ = session.properties.history
        } onChange: {
            changed.withLock { $0 = true }
        }
        _ = try await session.respond(to: "Observe history")

        #expect(changed.withLock { $0 })
        #expect(session.properties.history.count == 2)
    }

    @Test func propertiesAndHistoryAreIsolatedBetweenSessions() {
        let first = LanguageModelSession(model: SessionPropertyFixtureModel())
        let second = LanguageModelSession(model: SessionPropertyFixtureModel())
        let prompt = Transcript.Entry.prompt(
            Transcript.Prompt(segments: [.text(.init(content: "Replacement"))])
        )

        first.properties.revision = 7
        first.properties.history = [prompt]

        #expect(first.properties.revision == 7)
        #expect(first.transcript == Transcript(entries: [prompt]))
        #expect(second.properties.revision == 0)
        #expect(second.transcript.isEmpty)
        let _: any Observable = first.properties
    }

    @Test func referenceTypeDefaultsAreDistinctBetweenSessions() {
        let first = LanguageModelSession(model: SessionPropertyFixtureModel())
        let second = LanguageModelSession(model: SessionPropertyFixtureModel())

        first.properties.counter.count += 1
        first.properties.annotatedCounter.count += 1

        #expect(first.properties.counter === first.properties.counter)
        #expect(first.properties.counter !== second.properties.counter)
        #expect(first.properties.annotatedCounter !== second.properties.annotatedCounter)
        #expect(first.properties.counter.count == 1)
        #expect(second.properties.counter.count == 0)
        #expect(second.properties.annotatedCounter.count == 0)
    }

    @Test func toolCallErrorsReportTheCallersTool() throws {
        let session = LanguageModelSession(
            model: SessionPropertyFixtureModel(),
            tools: [PropertyBoundTool()]
        )
        let tool = try #require(session.resolvedRequestContext().toolsForExecution(in: session).first)
        #expect(!(tool is PropertyBoundTool))

        let error = LanguageModelSession.ToolCallError(tool: tool, underlyingError: CancellationError())

        #expect(error.tool is PropertyBoundTool)
        #expect(error.tool.name == "property")
    }

    @Test func replacingHistoryPreservesStaticInstructions() {
        let session = LanguageModelSession(
            model: SessionPropertyFixtureModel(),
            instructions: "Keep these instructions"
        )
        let prompt = Transcript.Entry.prompt(
            Transcript.Prompt(segments: [.text(.init(content: "Replacement"))])
        )

        session.properties.history = [prompt]

        #expect(Array(session.properties.history) == [prompt])
        #expect(session.transcript.count == 2)
        guard case .instructions = session.transcript[0] else {
            Issue.record("Expected the static instructions entry to remain first")
            return
        }
        #expect(session.transcript[1] == prompt)
    }

    /// Before the Tool returns, its task can't write the history.
    @Test func aTaskThatOutlivesAToolUsesTheSessionHistory() async throws {
        let (resume, resumeContinuation) = AsyncStream<Void>.makeStream()
        let tool = OutlivingTaskTool(resume: resume)
        let session = LanguageModelSession(model: SessionPropertyFixtureModel(), tools: [tool])
        session.properties.history = [.prompt(.init(segments: [.text(.init(content: "Earlier"))]))]
        tool.session.withLock { $0 = session }
        let bound = try #require(session.resolvedRequestContext().toolsForExecution(in: session).first)
        _ = try await bound.makeOutputSegments(from: GeneratedContent("start"))

        let replacement = Transcript.Entry.prompt(.init(segments: [.text(.init(content: "Replacement"))]))
        session.properties.history = [replacement, replacement]
        resumeContinuation.yield()
        let count = await tool.task.withLock { $0 }?.value

        #expect(count == 2)
        #expect(session.properties.history.isEmpty)
    }

    @Test func aTaskThatOutlivesACallbackUsesTheSessionHistory() async throws {
        let (resume, resumeContinuation) = AsyncStream<Void>.makeStream()
        let sessionBox = Locked<LanguageModelSession?>(nil)
        let task = Locked<Task<Int?, Never>?>(nil)
        let session = LanguageModelSession(
            profile: LanguageModelSession.Profile { Instructions("Summarize") }
                .model(CompletingSessionPropertyModel())
                .onResponse { _ in
                    guard task.withLock({ $0 }) == nil else { return }
                    let session = sessionBox.withLock { $0 }
                    let outliving = Task {
                        for await _ in resume.prefix(1) {}
                        let count = session?.properties.history.count
                        session?.properties.history = []
                        return count
                    }
                    task.withLock { $0 = outliving }
                }
        )
        sessionBox.withLock { $0 = session }
        _ = try await session.respond(to: "First")
        _ = try await session.respond(to: "Second")
        resumeContinuation.yield()
        let count = await task.withLock { $0 }?.value

        #expect(count == 4)
        #expect(session.properties.history.isEmpty)
    }

    @Test func boundHistoryOnlyAppliesToItsOwningSession() {
        let earlier = Transcript.Entry.prompt(.init(segments: [.text(.init(content: "Earlier"))]))
        let replacement = Transcript.Entry.prompt(.init(segments: [.text(.init(content: "Replacement"))]))
        let other = LanguageModelSession(model: SessionPropertyFixtureModel())
        other.properties.history = [earlier]
        let session = LanguageModelSession(
            model: SessionPropertyFixtureModel(),
            dynamicInstructions: ForeignSessionHistoryInstructions(other: other, replacement: replacement)
        )

        let context = session.resolvedRequestContext()

        #expect(context.instructions?.description == "Other history count 1")
        #expect(session.properties.history.isEmpty)
        #expect(Array(other.properties.history) == [replacement])
    }

    @Test func replacingHistoryRejectsForeignInstructions() {
        let other = LanguageModelSession(model: SessionPropertyFixtureModel(), instructions: "Foreign")
        let prompt = Transcript.Entry.prompt(.init(segments: [.text(.init(content: "Earlier"))]))
        other.properties.history = [prompt]
        let session = LanguageModelSession(
            model: SessionPropertyFixtureModel(),
            dynamicInstructions: SessionPropertyHistoryInstructions()
        )

        session.properties.history = .init(other.transcript)
        let context = session.resolvedRequestContext()

        #expect(session.transcript == Transcript(entries: [prompt]))
        #expect(context.instructions?.description == "History count 1")
        #expect(context.transcript.count == 2)
    }
}

private struct PropertyToolInstructions: DynamicInstructions {
    var body: some DynamicInstructions {
        Instructions("Property Tool")
        PropertyBoundTool()
    }
}

private struct PropertyBoundTool: Tool {
    @LanguageModelSession.SessionProperty(\.revision) private var revision
    @LanguageModelSession.SessionProperty(\.history) private var history

    let name = "property"
    let description = "Read and update session properties"
    var parameters: GenerationSchema { String.generationSchema }

    func call(arguments: String) async throws -> String {
        let result = "revision:\(revision) history:\(history.count)"
        revision += 1
        return result
    }
}

private enum BasePropertyKey: SessionPropertyKey {
    static let defaultValue = 42
}

private enum DerivedPropertyKey: SessionPropertyKey {
    static var defaultValue: Int {
        SessionPropertyBinding.values![BasePropertyKey.self]
    }
}

private enum CountedOptionalKey: SessionPropertyKey {
    @TaskLocal static var evaluations: Locked<Int>?

    static var defaultValue: Int? {
        evaluations?.withLock {
            $0 += 1
            return $0
        }
    }
}

private struct OptionalToneProfile: LanguageModelSession.DynamicProfile {
    var body: some LanguageModelSession.DynamicProfile {
        OptionalToneLeafProfile().model(SessionPropertyFixtureModel())
    }
}

private struct OptionalToneLeafProfile: LanguageModelSession.DynamicProfile {
    @LanguageModelSession.SessionProperty(\.optionalTone) private var tone

    var body: some LanguageModelSession.DynamicProfile {
        LanguageModelSession.Profile { OptionalToneInstructions(profileTone: tone) }
    }
}

private struct OptionalToneInstructions: DynamicInstructions {
    let profileTone: String?
    @SessionProperty(\.optionalTone) private var tone

    var body: some DynamicInstructions {
        Instructions("Profile \(profileTone ?? "none"), instructions \(tone ?? "none")")
    }
}

private enum PausedHistoryError: Error { case failed }

/// Starts a task that replaces the session's history after the call.
private struct OutlivingTaskTool: Tool {
    let name = "outliving"
    let description = "Starts a task"
    let resume: AsyncStream<Void>
    let session = Locked<LanguageModelSession?>(nil)
    let task = Locked<Task<Int?, Never>?>(nil)

    func call(arguments: String) async throws -> String {
        let session = session.withLock { $0 }
        let outliving = Task { [resume] in
            for await _ in resume.prefix(1) {}
            let count = session?.properties.history.count
            session?.properties.history = []
            return count
        }
        task.withLock { $0 = outliving }
        return "Started"
    }
}

private struct PausedHistoryModel: LanguageModel {
    typealias UnavailableReason = Never
    let started: AsyncStream<Void>.Continuation
    let resume: AsyncStream<Void>
    var fail = false

    private var entries: [Transcript.Entry] {
        [.reasoning(.init(segments: [.text(.init(content: "Old reasoning"))]))]
    }

    func respond<Content>(
        within session: LanguageModelSession,
        to prompt: Prompt,
        generating type: Content.Type,
        includeSchemaInPrompt: Bool,
        options: GenerationOptions
    ) async throws -> LanguageModelSession.Response<Content> where Content: Generable {
        started.yield()
        for await _ in resume.prefix(1) {}
        let raw = GeneratedContent("Done")
        return .init(content: try Content(raw), rawContent: raw, transcriptEntries: entries[...])
    }

    func streamResponse<Content>(
        within session: LanguageModelSession,
        to prompt: Prompt,
        generating type: Content.Type,
        includeSchemaInPrompt: Bool,
        options: GenerationOptions
    ) -> sending LanguageModelSession.ResponseStream<Content> where Content: Generable {
        .init(
            stream: AsyncThrowingStream { continuation in
                Task {
                    do {
                        let raw = GeneratedContent("Done")
                        continuation.yield(
                            .init(
                                content: try Content.PartiallyGenerated(raw),
                                rawContent: raw,
                                transcriptEntries: entries[...]
                            )
                        )
                        started.yield()
                        for await _ in resume.prefix(1) {}
                        if fail { throw PausedHistoryError.failed }
                        continuation.finish()
                    } catch {
                        continuation.finish(throwing: error)
                    }
                }
            }
        )
    }
}

private struct ForeignSessionHistoryInstructions: DynamicInstructions {
    let other: LanguageModelSession
    let replacement: Transcript.Entry

    var body: some DynamicInstructions {
        let count = other.properties.history.count
        other.properties.history = [replacement]
        return Instructions("Other history count \(count)")
    }
}

private struct SessionPropertyFixtureInstructions: DynamicInstructions {
    @SessionProperty(\.revision) private var revision

    var body: some DynamicInstructions {
        let currentRevision = revision
        revision += 1
        return Instructions("Revision \(currentRevision)")
    }
}

private struct SessionPropertyHistoryInstructions: DynamicInstructions {
    @SessionProperty(\.history) private var history

    var body: some DynamicInstructions {
        Instructions("History count \(history.count)")
    }
}

private struct BlockingHistoryInstructions: DynamicInstructions {
    @SessionProperty(\.history) private var history
    let started: AsyncStream<Void>.Continuation
    let resume: DispatchSemaphore

    var body: some DynamicInstructions {
        let count = history.count
        started.yield()
        resume.wait()
        return Instructions("History count \(count)")
    }
}

private struct SessionPropertyFixtureModel: LanguageModel {
    typealias UnavailableReason = Never

    var availability: Availability<Never> { .available }

    func supports(locale: Locale) -> Bool { true }

    func respond<Content>(
        within session: LanguageModelSession,
        to prompt: Prompt,
        generating type: Content.Type,
        includeSchemaInPrompt: Bool,
        options: GenerationOptions
    ) async throws -> LanguageModelSession.Response<Content> where Content: Generable {
        fatalError("SessionPropertyFixtureModel does not generate responses")
    }

    func streamResponse<Content>(
        within session: LanguageModelSession,
        to prompt: Prompt,
        generating type: Content.Type,
        includeSchemaInPrompt: Bool,
        options: GenerationOptions
    ) -> sending LanguageModelSession.ResponseStream<Content> where Content: Generable {
        fatalError("SessionPropertyFixtureModel does not generate responses")
    }
}

private struct CompletingSessionPropertyModel: LanguageModel {
    typealias UnavailableReason = Never

    func respond<Content>(
        within session: LanguageModelSession,
        to prompt: Prompt,
        generating type: Content.Type,
        includeSchemaInPrompt: Bool,
        options: GenerationOptions
    ) async throws -> LanguageModelSession.Response<Content> where Content: Generable {
        let raw = GeneratedContent("Done")
        return .init(content: try Content(raw), rawContent: raw, transcriptEntries: [])
    }

    func streamResponse<Content>(
        within session: LanguageModelSession,
        to prompt: Prompt,
        generating type: Content.Type,
        includeSchemaInPrompt: Bool,
        options: GenerationOptions
    ) -> sending LanguageModelSession.ResponseStream<Content> where Content: Generable {
        fatalError("This fixture only supports non-streaming responses")
    }
}
