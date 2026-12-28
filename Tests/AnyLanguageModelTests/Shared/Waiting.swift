import Testing

/// An event that a fake sends once and one test waits for.
///
/// Prefer this to polling: the wait ends when the event occurs, however slow the machine is.
/// The wait also ends when its task is cancelled, as at a test's time limit.
struct Signal: Sendable {
    private let events = AsyncStream<Void>.makeStream()

    func send() {
        events.continuation.yield()
        events.continuation.finish()
    }

    func wait() async {
        for await _ in events.stream {}
    }
}

/// Waits until a condition holds, for state that has no event to wait for.
///
/// Every test starts at once, so on a machine with few cores
/// a task can wait many seconds for its turn.
/// The limit is long for that reason, and below the one-minute time limit of the suites.
func waitUntil(
    sourceLocation: SourceLocation = #_sourceLocation,
    _ condition: () -> Bool
) async throws {
    let deadline = ContinuousClock.now + .seconds(45)
    while !condition() {
        guard ContinuousClock.now < deadline else {
            Issue.record("Timed out waiting for a condition", sourceLocation: sourceLocation)
            return
        }
        try await Task.sleep(for: .milliseconds(5))
    }
}
