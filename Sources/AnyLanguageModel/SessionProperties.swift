import Foundation
import Observation

extension Transcript {
    /// The mutable, instruction-free history exposed through session properties.
    ///
    /// - Note: This API is exclusive to AnyLanguageModel on OS 26. It mirrors
    ///   Foundation Models 27's `Transcript.HistoryView` role with value semantics.
    public struct HistoryView: RandomAccessCollection, MutableCollection, RangeReplaceableCollection,
        ExpressibleByArrayLiteral, Sendable
    {
        public typealias Element = Entry
        public typealias SubSequence = HistoryView
        public typealias Indices = Range<Index>
        private var entries: ArraySlice<Entry>

        public struct Index: Comparable, Hashable, Strideable, Sendable {
            fileprivate let offset: Int

            public static func < (lhs: Self, rhs: Self) -> Bool { lhs.offset < rhs.offset }
            public func distance(to other: Self) -> Int { other.offset - offset }
            public func advanced(by n: Int) -> Self { Self(offset: offset + n) }
        }

        public init() { entries = [] }
        public init<S: Sequence>(_ elements: S) where S.Element == Entry { entries = Array(elements)[...] }
        public init(arrayLiteral elements: Entry...) { entries = elements[...] }
        private init(entries: ArraySlice<Entry>) { self.entries = entries }

        public var startIndex: Index { Index(offset: entries.startIndex) }
        public var endIndex: Index { Index(offset: entries.endIndex) }
        public var indices: Indices { startIndex ..< endIndex }
        public func index(after i: Index) -> Index { i.advanced(by: 1) }
        public func index(before i: Index) -> Index { i.advanced(by: -1) }
        public func index(_ i: Index, offsetBy distance: Int) -> Index { i.advanced(by: distance) }
        public func distance(from start: Index, to end: Index) -> Int { start.distance(to: end) }

        public subscript(position: Index) -> Entry {
            get { entries[position.offset] }
            set { entries[position.offset] = newValue }
        }

        public subscript(bounds: Range<Index>) -> HistoryView {
            get { HistoryView(entries: entries[bounds.lowerBound.offset ..< bounds.upperBound.offset]) }
            set { replaceSubrange(bounds, with: newValue) }
        }

        public mutating func replaceSubrange<C: Collection>(_ subrange: Range<Index>, with newElements: C)
        where C.Element == Entry {
            entries.replaceSubrange(subrange.lowerBound.offset ..< subrange.upperBound.offset, with: newElements)
        }
    }
}

/// A type-keyed session property.
///
/// - Note: This API is exclusive to AnyLanguageModel on OS 26 and mirrors the
///   Foundation Models 27 session-property contract.
public protocol SessionPropertyKey: SendableMetatype {
    associatedtype Value
    static var defaultValue: Value { get }
}

/// Declares a stored value on ``SessionPropertyValues``.
@attached(accessor)
@attached(peer, names: prefixed(__Key_))
public macro SessionPropertyEntry() =
    #externalMacro(module: "AnyLanguageModelMacros", type: "SessionPropertyEntryMacro")

/// Makes a session property key's default value a computed property,
/// so that each session gets its own value.
///
/// ``SessionPropertyEntry()`` applies this macro; don't use it directly.
@attached(accessor)
public macro __SessionPropertyEntryDefaultValue() =
    #externalMacro(module: "AnyLanguageModelMacros", type: "SessionPropertyEntryDefaultValueMacro")

/// Session-scoped storage shared by profiles, dynamic instructions, and tools.
///
/// - Note: This API is exclusive to AnyLanguageModel on OS 26 and mirrors
///   Foundation Models 27.
@Observable
public final class SessionPropertyValues: @unchecked Sendable {
    @ObservationIgnored private let sessionPropertyRegistrar = ObservationRegistrar()
    @ObservationIgnored private let customValues = Locked<[ObjectIdentifier: Any]>([:])
    @ObservationIgnored private let historyGetter: @Sendable () -> [Transcript.Entry]
    @ObservationIgnored private let historySetter:
        @Sendable (@Sendable ([Transcript.Entry]) -> [Transcript.Entry]) -> Void
    @ObservationIgnored private let historyReplacer: @Sendable ([Transcript.Entry], UInt64) -> UInt64?

    /// Creates session properties backed by a session's history.
    ///
    /// `historySetter` replaces the history with what its argument returns for the current history.
    /// `historyReplacer` replaces the history only if it's still at the given version,
    /// and returns the new version, or `nil` if the history changed.
    init(
        historyGetter: @escaping @Sendable () -> [Transcript.Entry],
        historySetter: @escaping @Sendable (@Sendable ([Transcript.Entry]) -> [Transcript.Entry]) -> Void,
        historyReplacer: @escaping @Sendable ([Transcript.Entry], UInt64) -> UInt64?
    ) {
        self.historyGetter = historyGetter
        self.historySetter = historySetter
        self.historyReplacer = historyReplacer
    }

    /// The canonical session history after dynamic instructions.
    ///
    /// During a response from OpenAI, Open Responses, Anthropic, Gemini, Ollama, MLX,
    /// or llama.cpp, a Tool's `call` reads the calls and outputs of the response's
    /// earlier tool rounds and every call in the current round, including its own call.
    /// It doesn't read the outputs of the other calls in the current round,
    /// even the ones that have finished, because the calls in a round run at once.
    /// A Tool in a program that uses Foundation Models 27 directly reads the same entries.
    ///
    /// - Important: Setting this property from dynamic instructions or a Tool's `call`
    ///   stops the process with a precondition failure.
    ///   A task that you start there can set it after the instructions or the call returns,
    ///   but the history can change before then, so read it again in the task before you change it.
    ///   If the task writes back entries that it read earlier instead,
    ///   the session keeps the entries that were added since.
    ///   A write from such a task can make a profile callback that sets the history
    ///   throw ``LanguageModelSession/DynamicProfileError/historyMutationWhileRunningCallback``.
    ///   A task that a profile callback starts can also write after the callback returns.
    ///   The next callbacks for the same model request read that write, and can set the history too.
    ///   But `onResponse`, a callback for a later model request,
    ///   and a callback that is already running can still throw that error.
    public var history: Transcript.HistoryView {
        get {
            _accessSessionProperty(keyPath: \.history)
            if SessionPropertyBinding.values === self, let history = SessionPropertyBinding.history {
                return Transcript.HistoryView(history.entries)
            }
            if SessionPropertyBinding.values === self { SessionPropertyBinding.endedHistory?.markAsReread() }
            return Transcript.HistoryView(historyGetter())
        }
        set {
            _withSessionPropertyMutation(keyPath: \.history) {
                let newValue = Array(newValue).filter { entry in
                    if case .instructions = entry { return false }
                    return true
                }
                if SessionPropertyBinding.values === self, let history = SessionPropertyBinding.history {
                    precondition(
                        history.isWritable,
                        "Session history is read-only while dynamic instructions or a Tool is active"
                    )
                    history.entries = newValue
                    history.persist(history.entries)
                } else {
                    let ended = SessionPropertyBinding.values === self ? SessionPropertyBinding.endedHistory : nil
                    if let ended, ended.persistAfterEnd(newValue) { return }
                    historySetter { current in ended?.rebasing(newValue, onto: current) ?? newValue }
                }
            }
        }
    }

    public subscript<Key>(key: Key.Type) -> Key.Value where Key: SessionPropertyKey {
        get {
            if let stored = customValues.withLock({ $0[ObjectIdentifier(key)] as? StoredValue<Key.Value> }) {
                return stored.value
            }
            let defaultValue = Key.defaultValue
            return customValues.withLock { values in
                if let stored = values[ObjectIdentifier(key)] as? StoredValue<Key.Value> { return stored.value }
                values[ObjectIdentifier(key)] = StoredValue(value: defaultValue)
                return defaultValue
            }
        }
        set {
            customValues.withLock { values in
                values[ObjectIdentifier(key)] = StoredValue(value: newValue)
            }
        }
    }

    /// Returns a history binding for a profile, dynamic instructions, or a Tool,
    /// whose entries reflect the session history at `snapshotVersion`,
    /// or at the version that `version` holds now if there's no `snapshotVersion`.
    ///
    /// A writable binding with a `version` persists each write right away,
    /// but only if the session history is still at the version that the binding's entries reflect,
    /// and `version`, which the request's bindings share, is still at that version too.
    /// So a binding whose snapshot is older than another binding's committed write
    /// can't undo that write.
    /// A committed write moves `version` and `snapshotVersion` to the new history version,
    /// and calls `onChange` while it holds `version`'s lock.
    /// Otherwise, the write isn't kept, `version` becomes `nil`
    /// so that later writes aren't kept either,
    /// and ``SessionHistoryBinding/hasConflict`` becomes `true`.
    /// A writable binding without a version keeps its writes to itself.
    ///
    /// A write after the binding ended also moves `version` and calls `onChange`,
    /// if the session history is still at `version`,
    /// so that the request's later callbacks read that write and can write too.
    /// It doesn't move `snapshotVersion`,
    /// so a callback that read the history before that write can't undo it.
    /// For this reason, each callback needs its own binding,
    /// with entries and a snapshot version that were read together under `version`'s lock.
    func historyBinding(
        _ entries: [Transcript.Entry],
        isWritable: Bool,
        protecting protectedEntryKeys: Set<TranscriptEntryKey> = [],
        persistingAt version: Locked<UInt64?>? = nil,
        readAt snapshotVersion: Locked<UInt64?>? = nil,
        onChange: (@Sendable ([Transcript.Entry]) -> Void)? = nil
    ) -> SessionHistoryBinding {
        let conflict = Locked(false)
        let persist: (@Sendable ([Transcript.Entry]) -> Void)?
        let persistAfterEnd: (@Sendable (SessionHistoryBinding, [Transcript.Entry]) -> Bool)?
        if isWritable, let version {
            let snapshotVersion = snapshotVersion ?? Locked(version.withLock { $0 })
            persist = { [historyReplacer] updated in
                let durable = removingProtectedTranscriptEntries(
                    from: updated,
                    protecting: protectedEntryKeys,
                    in: entries
                )
                let isCommitted = version.withLock { base in
                    guard let expected = snapshotVersion.withLock({ $0 }),
                        base == expected,
                        let committed = historyReplacer(durable, expected)
                    else {
                        base = nil
                        return false
                    }
                    base = committed
                    snapshotVersion.withLock { $0 = committed }
                    onChange?(updated)
                    return true
                }
                if !isCommitted {
                    conflict.withLock { $0 = true }
                }
            }
            persistAfterEnd = { [historyGetter, historyReplacer] binding, updated in
                version.withLock { base in
                    guard let expected = base else { return false }
                    let durable = binding.rebasing(updated, onto: historyGetter())
                    guard let committed = historyReplacer(durable, expected) else { return false }
                    base = committed
                    onChange?(binding.addingProtectedEntries(to: durable))
                    return true
                }
            }
        } else {
            persist = nil
            persistAfterEnd = nil
        }
        return SessionHistoryBinding(
            entries,
            isWritable: isWritable,
            protectedEntryKeys: protectedEntryKeys,
            conflict: conflict,
            persist: persist,
            persistAfterEnd: persistAfterEnd
        )
    }

    @_documentation(visibility: internal)
    public func _accessSessionProperty<Member>(
        keyPath: KeyPath<SessionPropertyValues, Member>
    ) {
        sessionPropertyRegistrar.access(self, keyPath: keyPath)
    }

    @_documentation(visibility: internal)
    public func _withSessionPropertyMutation<Member, Result>(
        keyPath: KeyPath<SessionPropertyValues, Member>,
        _ mutation: () throws -> Result
    ) rethrows -> Result {
        try sessionPropertyRegistrar.withMutation(
            of: self,
            keyPath: keyPath,
            mutation
        )
    }
}

/// A session property's value as it's stored.
///
/// A cast of a missing value to an optional type succeeds with `nil`,
/// so the wrapper tells a value that was never set from one that was set to `nil`.
private struct StoredValue<Value> {
    let value: Value
}

enum SessionPropertyBinding {
    @TaskLocal static var values: SessionPropertyValues?
    @TaskLocal private static var historyScope: SessionHistoryScope?

    /// The history bound for the operation that's running, or `nil` once that operation is over.
    ///
    /// A task that the operation started inherits the binding, and can outlive the operation.
    static var history: SessionHistoryBinding? {
        guard let historyScope, !historyScope.hasEnded else { return nil }
        return historyScope.binding
    }

    /// The history that was bound for the operation that started this task, once that operation is over.
    static var endedHistory: SessionHistoryBinding? {
        guard let historyScope, historyScope.hasEnded else { return nil }
        return historyScope.binding
    }

    /// Binds `history` until `operation` returns.
    static func withHistory<Result>(
        _ history: SessionHistoryBinding?,
        operation: () throws -> Result
    ) rethrows -> Result {
        let scope = history.map(SessionHistoryScope.init)
        defer { scope?.end() }
        return try $historyScope.withValue(scope, operation: operation)
    }

    /// Binds `history` until `operation` returns.
    static func withHistory<Result>(
        _ history: SessionHistoryBinding,
        isolation: isolated (any Actor)? = #isolation,
        operation: () async throws -> Result
    ) async rethrows -> Result {
        let scope = SessionHistoryScope(history)
        defer { scope.end() }
        return try await $historyScope.withValue(scope, operation: operation, isolation: isolation)
    }
}

/// How long a history binding applies.
private final class SessionHistoryScope: Sendable {
    let binding: SessionHistoryBinding
    private let ended = Locked(false)

    init(_ history: SessionHistoryBinding) {
        binding = history
    }

    var hasEnded: Bool { ended.withLock { $0 } }

    func end() {
        ended.withLock { $0 = true }
    }
}

final class SessionHistoryBinding: @unchecked Sendable {
    private let storage: Locked<[Transcript.Entry]>
    let isWritable: Bool
    /// The keys of the entries that the session's transcript didn't have yet.
    let protectedEntryKeys: Set<TranscriptEntryKey>
    private let protectedEntries: [Transcript.Entry]
    private let originalEntries: [Transcript.Entry]
    private let conflict: Locked<Bool>
    private let isReread = Locked(false)
    private let persistValue: (@Sendable ([Transcript.Entry]) -> Void)?
    private let persistValueAfterEnd: (@Sendable (SessionHistoryBinding, [Transcript.Entry]) -> Bool)?

    init(
        _ entries: [Transcript.Entry],
        isWritable: Bool,
        protectedEntryKeys: Set<TranscriptEntryKey> = [],
        conflict: Locked<Bool> = Locked(false),
        persist: (@Sendable ([Transcript.Entry]) -> Void)? = nil,
        persistAfterEnd: (@Sendable (SessionHistoryBinding, [Transcript.Entry]) -> Bool)? = nil
    ) {
        storage = Locked(
            entries.filter { entry in
                if case .instructions = entry { return false }
                return true
            }
        )
        self.isWritable = isWritable
        self.protectedEntryKeys = protectedEntryKeys
        self.originalEntries = entries
        self.protectedEntries = keyedTranscriptEntries(entries).filter { protectedEntryKeys.contains($0.key) }.map(
            \.entry
        )
        self.conflict = conflict
        self.persistValue = persist
        self.persistValueAfterEnd = persistAfterEnd
    }

    /// Whether the session history changed after the snapshot that this binding reflects,
    /// so that a write wasn't kept.
    var hasConflict: Bool { conflict.withLock { $0 } }

    var entries: [Transcript.Entry] {
        get { storage.withLock { $0 } }
        set {
            let updated = addingProtectedEntries(to: newValue)
            storage.withLock { $0 = updated }
        }
    }

    /// Returns `entries` with the protected entries unchanged at the end.
    func addingProtectedEntries(to entries: [Transcript.Entry]) -> [Transcript.Entry] {
        removingProtectedTranscriptEntries(from: entries, protecting: protectedEntryKeys, in: originalEntries)
            + protectedEntries
    }

    func persist(_ entries: [Transcript.Entry]) {
        persistValue?(entries)
    }

    /// Writes `updated` to the session history for a task that outlived this binding,
    /// as a change of the binding's request.
    ///
    /// Returns `false`, without a change, if the binding doesn't persist writes
    /// or the session history changed outside the request.
    func persistAfterEnd(_ updated: [Transcript.Entry]) -> Bool {
        persistValueAfterEnd?(self, updated) ?? false
    }

    /// Records that a task read the session's own history after this binding ended.
    func markAsReread() {
        isReread.withLock { $0 = true }
    }

    /// Returns the history to keep when a task writes `updated` after this binding ended.
    ///
    /// The task can have read `updated` while the binding applied.
    /// Then it can have entries that `current`, the session's history, doesn't have yet,
    /// which the response still adds when it ends, so this removes them.
    /// It can also lack entries that the session added since, so this adds those,
    /// unless a task read the history again, or `updated` has none of the binding's entries
    /// and so replaces the whole history.
    /// An added output goes after its round's calls and their other outputs, and other entries go at the end.
    func rebasing(_ updated: [Transcript.Entry], onto current: [Transcript.Entry]) -> [Transcript.Entry] {
        let items = keyedTranscriptEntries(current)
        let durable = removingProtectedTranscriptEntries(
            from: updated,
            protecting: protectedEntryKeys.subtracting(items.map(\.key)),
            in: originalEntries
        )
        let knownKeys = Set(keyedTranscriptEntries(originalEntries).map(\.key))
        guard !isReread.withLock({ $0 }),
            keyedTranscriptEntries(updated).contains(where: { knownKeys.contains($0.key) })
        else { return durable }
        var result = durable
        for item in items where !knownKeys.contains(item.key) {
            // Providers reject a request with an entry between a tool call and its output.
            if case .toolOutput(let round?, _, _) = item.key,
                let index = keyedTranscriptEntries(result).lastIndex(where: { $0.key.isInRound(round) }),
                !keyedTranscriptEntries(result).contains(where: { $0.key == item.key })
            {
                result.insert(item.entry, at: index + 1)
            } else {
                result = mergingTranscriptEntries(result, with: [item])
            }
        }
        return result
    }
}

extension LanguageModelSession {
    /// Accesses a value in the currently evaluating session.
    ///
    /// - Important: Reading or writing the wrapped value
    ///   anywhere except a session's profile, including its callbacks and history transforms,
    ///   its dynamic instructions, and a Tool's `call` during its response
    ///   stops the process with a precondition failure.
    ///   This includes calling a Tool's `call` directly,
    ///   a Tool's `description`, and a ``ToolExecutionDelegate``.
    ///   Use ``LanguageModelSession/properties`` in those places.
    @propertyWrapper
    public struct SessionProperty<Value> {
        private let keyPath: ReferenceWritableKeyPath<SessionPropertyValues, Value>

        public init(_ keyPath: ReferenceWritableKeyPath<SessionPropertyValues, Value>) {
            self.keyPath = keyPath
        }

        public var wrappedValue: Value {
            get {
                guard let values = SessionPropertyBinding.values else {
                    preconditionFailure(
                        "SessionProperty can only be accessed while a session profile, dynamic instructions, or a Tool is active"
                    )
                }
                return values[keyPath: keyPath]
            }
            nonmutating set {
                guard let values = SessionPropertyBinding.values else {
                    preconditionFailure(
                        "SessionProperty can only be accessed while a session profile, dynamic instructions, or a Tool is active"
                    )
                }
                values[keyPath: keyPath] = newValue
            }
        }
    }
}

extension LanguageModelSession.SessionProperty: @unchecked Sendable where Value: Sendable {}

extension DynamicInstructions {
    public typealias SessionProperty = LanguageModelSession.SessionProperty
}

extension Tool {
    public typealias SessionProperty = LanguageModelSession.SessionProperty

    func bindingSessionProperties(
        _ properties: SessionPropertyValues,
        history: [Transcript.Entry],
        protecting protectedEntryKeys: Set<TranscriptEntryKey>
    ) -> any Tool {
        SessionPropertyTool(
            wrapped: self,
            properties: properties,
            history: history,
            protectedEntryKeys: protectedEntryKeys
        )
    }
}

/// A tool that runs another tool with a session's properties bound.
protocol SessionPropertyBoundTool {
    /// The tool as the caller gave it.
    var unboundTool: any Tool { get }
}

private struct SessionPropertyTool<Wrapped: Tool>: Tool, SessionPropertyBoundTool {
    let wrapped: Wrapped
    let properties: SessionPropertyValues
    let history: [Transcript.Entry]
    let protectedEntryKeys: Set<TranscriptEntryKey>

    var name: String { wrapped.name }
    var description: String { wrapped.description }
    var parameters: GenerationSchema { wrapped.parameters }
    var includesSchemaInInstructions: Bool { wrapped.includesSchemaInInstructions }
    var unboundTool: any Tool { wrapped }

    func call(arguments: Wrapped.Arguments) async throws -> Wrapped.Output {
        let current = SessionPropertyBinding.values === properties ? SessionPropertyBinding.history : nil
        let history = SessionHistoryBinding(
            current?.entries ?? history,
            isWritable: false,
            protectedEntryKeys: current?.protectedEntryKeys ?? protectedEntryKeys
        )
        return try await SessionPropertyBinding.$values.withValue(properties) {
            try await SessionPropertyBinding.withHistory(history) {
                try await wrapped.call(arguments: arguments)
            }
        }
    }
}
