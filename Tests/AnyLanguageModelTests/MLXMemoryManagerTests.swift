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
#endif
