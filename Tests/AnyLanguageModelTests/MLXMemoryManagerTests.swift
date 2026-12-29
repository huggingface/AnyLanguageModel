import Foundation
import Testing

@testable import AnyLanguageModel

#if MLX
    // MLX's cache limit is one setting for the process, and tests run at the same time.
    // So these tests give each manager functions that record its calls,
    // and no test here reads or changes MLX's settings.

    private typealias Configuration = MLXLanguageModel.GPUMemoryConfiguration

    private enum Event: Equatable {
        case limit(Int)
        case clear
        /// Nothing uses the model any longer.
        case modelReleased
    }

    /// A manager that records what it would do to MLX's cache.
    private final class RecordingManager: Sendable {
        private let recorded: Locked<[Event]>
        let manager: MLXLanguageModel.GPUMemoryManager

        /// - Parameter willSetLimit: Runs before each change of the limit.
        init(willSetLimit: @escaping @Sendable (Int) -> Void = { _ in }) {
            let events = Locked<[Event]>([])
            recorded = events
            manager = .init(
                setCacheLimit: { limit in
                    willSetLimit(limit)
                    events.withLock { $0.append(.limit(limit)) }
                },
                clearCache: { events.withLock { $0.append(.clear) } }
            )
        }

        var events: [Event] { recorded.withLock { $0 } }

        /// The limits that the manager set.
        var limits: [Int] {
            events.compactMap { event in
                if case .limit(let limit) = event { limit } else { nil }
            }
        }

        func record(_ event: Event) { recorded.withLock { $0.append(event) } }
    }

    private let small = Configuration(activeCacheLimit: 100, idleCacheLimit: 10)
    private let large = Configuration(activeCacheLimit: 200, idleCacheLimit: 20)

    @Suite("MLXLanguageModel GPU memory manager")
    struct MLXMemoryManagerTests {
        private let recording = RecordingManager()
        private var manager: MLXLanguageModel.GPUMemoryManager { recording.manager }

        @Test func overlappingScopesUseTheLargestLimits() {
            manager.register(small)
            let first = manager.markActive(small)
            let second = manager.markActive(large)
            let third = manager.markActive(small)
            manager.markIdle(scope: first)
            manager.markIdle(scope: second)
            manager.markIdle(scope: third)
            // The idle limit is the largest of all configurations, not only of the last scope's.
            let limits = [10, 100, 200, 200, 200, 100, 20]
            #expect(recording.events == limits.map { .limit($0) })
        }

        /// The app can have set its own limit during the scope.
        @Test func changesOutsideAScopeLeaveTheActiveLimit() {
            let scope = manager.markActive(small)
            manager.register(large)
            manager.evict()
            #expect(recording.events == [.limit(100)])
            manager.markIdle(scope: scope)
            #expect(recording.limits == [100, 20])
        }

        @Test func evictionWhenIdleClearsTheCache() {
            manager.register(small)
            manager.evict()
            #expect(recording.events == [.limit(10), .limit(10), .clear])
        }

        @Test func evictionBeforeAnyModelUsesTheAutomaticConfiguration() {
            manager.evict()
            #expect(recording.events == [.limit(Configuration.automatic.idleCacheLimit), .clear])
        }

        @Test func evictionFollowsTheConfigurationWithTheLargestIdleLimit() {
            manager.register(small)
            manager.register(.unconstrained)
            manager.evict()
            #expect(recording.events.last == .limit(.max))
        }

        /// A scope that ends while another starts can't set the idle limit after the active limit.
        @Test func limitsApplyInTheOrderOfTheScopes() async {
            let isHeld = Locked(false)
            let (reached, reachedContinuation) = AsyncStream<Void>.makeStream()
            let released = DispatchSemaphore(value: 0)
            let recording = RecordingManager { limit in
                guard limit == 10, isHeld.withLock({ $0 }) else { return }
                reachedContinuation.finish()
                // If the other scope can't start during the wait, the order is already safe.
                _ = released.wait(timeout: .now() + 0.5)
            }
            let manager = recording.manager
            let first = manager.markActive(small)
            isHeld.withLock { $0 = true }

            Thread.detachNewThread { manager.markIdle(scope: first) }
            for await _ in reached {}
            await withCheckedContinuation { continuation in
                Thread.detachNewThread {
                    _ = manager.markActive(small)
                    released.signal()
                    continuation.resume()
                }
            }
            let events = { recording.events }
            while events().count < 3 { await Task.yield() }
            #expect(events() == [.limit(100), .limit(10), .limit(100)])
        }

        @Test func evictionDuringAScopeWaitsForTheLastScope() {
            let first = manager.markActive(small)
            let second = manager.markActive(small)
            manager.evict()
            manager.markIdle(scope: first)
            #expect(!recording.events.contains(.clear))
            manager.markIdle(scope: second)
            #expect(recording.events.suffix(2) == [.limit(10), .clear])

            // The eviction happens once.
            manager.markIdle(scope: manager.markActive(small))
            #expect(recording.events.count { $0 == .clear } == 1)
        }

        /// The order of a set differs from one set to the next, so one pair could pass by chance.
        @Test func evictionClearsTheCacheIfAnyTiedConfigurationDoes() {
            for activeCacheLimit in 0 ..< 64 {
                let recording = RecordingManager()
                for clears in [true, false] {
                    recording.manager.register(
                        .init(activeCacheLimit: activeCacheLimit, idleCacheLimit: 10, clearCacheOnEviction: clears)
                    )
                }
                recording.manager.evict()
                #expect(recording.events.last == .clear)
            }
        }

        /// MLX reads the limit as an unsigned number, so a negative one would be larger than any cache.
        @Test func aNegativeLimitIsZero() {
            let configuration = Configuration(activeCacheLimit: -1, idleCacheLimit: .min)
            manager.register(configuration)
            manager.markIdle(scope: manager.markActive(configuration))
            #expect(recording.events == [.limit(0), .limit(0), .limit(0)])
        }
    }

    /// The ways to use a model.
    private enum Request: CaseIterable {
        case response, structuredResponse, stream, structuredStream

        func run(_ session: LanguageModelSession) async throws {
            let options = GenerationOptions(sampling: .greedy)
            switch self {
            case .response:
                _ = try await session.respond(to: "Hi.", options: options)
            case .structuredResponse:
                _ = try await session.respond(to: "Hi.", generating: SimpleString.self, options: options)
            case .stream:
                for try await _ in session.streamResponse(to: "Hi.", options: options) {}
            case .structuredStream:
                for try await _ in session.streamResponse(
                    to: "Hi.",
                    generating: SimpleString.self,
                    options: options
                ) {}
            }
        }
    }

    @Suite("MLXLanguageModel GPU memory scopes")
    struct MLXMemoryScopeTests {
        /// The scope includes the time that the model loads,
        /// so a model that can't load shows it without a download or the GPU.
        @Test(arguments: Request.allCases)
        private func aRequestThatThrowsEndsItsScope(_ request: Request) async throws {
            let recording = RecordingManager()
            let model = MLXLanguageModel(
                modelId: "missing",
                directory: URL(fileURLWithPath: "/nonexistent/\(UUID().uuidString)"),
                gpuMemory: small,
                memoryManager: recording.manager
            )
            await #expect(throws: (any Error).self) { try await request.run(LanguageModelSession(model: model)) }
            try await waitUntil { recording.events.count >= 3 }
            #expect(recording.events == [.limit(10), .limit(100), .limit(10)])
        }

        @Test func aPrewarmThatFailsEndsItsScope() async {
            let recording = RecordingManager()
            let model = MLXLanguageModel(
                modelId: "missing",
                directory: URL(fileURLWithPath: "/nonexistent/\(UUID().uuidString)"),
                gpuMemory: small,
                memoryManager: recording.manager
            )
            await model.prewarmSessionCache(for: LanguageModelSession(model: model, instructions: "Be brief."))
            #expect(recording.events == [.limit(10), .limit(100), .limit(10)])
        }
    }

    // These tests run a scripted model, which needs the Metal library but no download.
    @Suite("MLXLanguageModel GPU memory with a scripted model", .enabled(if: shouldRunMLXTests), .serialized)
    struct MLXMemoryScriptedTests {
        private func makeModel(
            _ recording: RecordingManager,
            outputs: [String],
            pause: ScriptedMLXPause? = nil
        ) -> MLXLanguageModel {
            let model = MLXLanguageModel(
                modelId: "scripted-\(UUID().uuidString)",
                gpuMemory: small,
                memoryManager: recording.manager
            )
            return makeScriptedMLXModel(
                outputs: outputs,
                replacing: model,
                pause: pause,
                onDeinit: { recording.record(.modelReleased) }
            ).model
        }

        /// The model still uses the GPU for a moment after the request is cancelled.
        @Test(arguments: Request.allCases)
        private func aCancelledRequestEndsItsScopeAfterTheModelStops(_ request: Request) async throws {
            let recording = RecordingManager()
            let pause = ScriptedMLXPause()
            let model = makeModel(recording, outputs: [String(repeating: "a", count: 1000)], pause: pause)
            let session = LanguageModelSession(model: model)
            let task = Task { try await request.run(session) }
            try await pause.waitUntilReached(by: task)
            task.cancel()
            // A stream ends for its consumer before the model stops.
            if [.stream, .structuredStream].contains(request) { _ = await task.result }
            try await Task.sleep(for: .milliseconds(100))
            #expect(recording.limits == [10, 100])

            pause.resume()
            _ = await task.result
            try await waitUntil { recording.limits.count >= 3 }
            #expect(recording.limits == [10, 100, 10])
            await model.removeFromCache()
        }

        @Test func aStreamThatItsConsumerLeavesEndsItsScopeAfterTheModelStops() async throws {
            let recording = RecordingManager()
            let pause = ScriptedMLXPause()
            let model = makeModel(recording, outputs: [String(repeating: "a", count: 1000)], pause: pause)
            let session = LanguageModelSession(model: model)
            let task = Task {
                for try await _ in session.streamResponse(to: "Hi.") {
                    await pause.waitUntilReached()
                    break
                }
            }
            try await task.value
            try await Task.sleep(for: .milliseconds(100))
            #expect(recording.limits == [10, 100])

            pause.resume()
            try await waitUntil { recording.limits.count >= 3 }
            #expect(recording.limits == [10, 100, 10])
            await model.removeFromCache()
        }

        /// MLX moves the weights to its cache when it frees them,
        /// so clearing the cache before then would leave them there.
        @Test(arguments: Request.allCases)
        private func removalDuringAGenerationClearsTheCacheAfterTheModelIsReleased(_ request: Request) async throws {
            let recording = RecordingManager()
            let pause = ScriptedMLXPause()
            let model = makeModel(recording, outputs: [#"{"message":"ok"}"#], pause: pause)
            let task = Task { try await request.run(LanguageModelSession(model: model)) }
            try await pause.waitUntilReached(by: task)
            await model.removeFromCache()
            #expect(recording.events == [.limit(10), .limit(100)])

            pause.resume()
            try await task.value
            try await waitUntil { recording.events.count >= 5 }
            #expect(recording.events == [.limit(10), .limit(100), .modelReleased, .limit(10), .clear])
        }
    }
#endif
