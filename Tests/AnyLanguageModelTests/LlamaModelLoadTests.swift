import Foundation
import Testing

@testable import AnyLanguageModel

#if Llama
    @Suite("LlamaLanguageModel load")
    struct LlamaModelLoadTests {
        /// A load can take many seconds.
        /// On a thread that Swift tasks share, a few loads at a time would stop every task in the app.
        @Test(.timeLimit(.minutes(2)))
        @available(macOS 15.0, iOS 18.0, macCatalyst 18.0, tvOS 18.0, watchOS 11.0, visionOS 2.0, *)
        func aLoadLeavesItsThreadToOtherTasks() async throws {
            // The load waits in `open` until something opens the other end of this pipe.
            let pipe = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).gguf")
            try #require(mkfifo(pipe.path, 0o600) == 0)
            defer { try? FileManager.default.removeItem(at: pipe) }

            // This executor has one thread, and it runs the load's job before the other task's.
            let executor = BlockingTaskExecutor()
            let model = LlamaLanguageModel(modelPath: pipe.path)
            let load = Task(executorPreference: executor) { try await model.ensureModelLoaded() }
            let hasRun = Locked(false)
            let other = Task(executorPreference: executor) { hasRun.withLock { $0 = true } }

            try await waitUntil { hasRun.withLock { $0 } }

            // An empty file isn't a model, so the load ends with an error.
            Thread.detachNewThread { close(open(pipe.path, O_WRONLY)) }
            await #expect(throws: LlamaLanguageModelError.self) { try await load.value }
            await other.value
        }
    }
#endif
