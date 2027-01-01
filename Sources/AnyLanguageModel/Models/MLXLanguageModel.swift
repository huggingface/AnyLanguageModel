import Foundation

#if canImport(UIKit) && canImport(CoreImage)
    import UIKit
    import CoreImage
#endif

#if canImport(AppKit) && canImport(CoreImage)
    import AppKit
    import CoreImage
#endif

#if MLX
    import JSONSchema
    import MLXLMCommon
    import MLX
    import MLXLLM
    import MLXVLM
    import MLXHuggingFace
    import HuggingFace
    import Tokenizers

    extension ModelContext {
        /// Whether the processor reads the images of a prompt, which only that of a vision model does.
        fileprivate var readsImages: Bool { model is any VLMModel }

        /// Loads the web images that this context's processor would load with a URL cache.
        fileprivate func loadingWebImages(
            in input: MLXLMCommon.UserInput,
            for session: LanguageModelSession
        ) async throws -> MLXLMCommon.UserInput {
            readsImages ? try await input.loadingWebImages(keepingIn: session.webImages) : input
        }
    }

    /// Options that turn an image upright by the orientation in its metadata.
    ///
    /// Core Image doesn't do this by default, and most of MLX's processors ignore the orientation,
    /// so the model would see a photo from a phone on its side.
    private var uprightImageOptions: [CIImageOption: Any] { [.applyOrientationProperty: true] }

    extension MLXLMCommon.UserInput {
        /// Returns this input with each image upright, and each web image loaded without a URL cache.
        ///
        /// A file that can't be read stays a URL, for which MLX throws its own error.
        /// An image that `store` has isn't loaded again.
        /// Afterward, `store` has only images of this input,
        /// so one that has left the conversation is released.
        /// The first ones that fit in `limit` bytes are kept, in the form in which they were loaded.
        /// One that might be cut off isn't kept, so the next prompt loads it again.
        func loadingWebImages(
            keepingIn store: Locked<[URL: Data]>,
            limit: Int = 64 * 1024 * 1024
        ) async throws -> Self {
            var input = self
            var known = store.withLock { $0.mapValues { WebImage.Download(data: $0, isComplete: true) } }
            var kept: [URL: Data] = [:]
            // After an error too, so another attempt doesn't load the same images again.
            defer { store.withLock { $0 = kept } }
            for (index, image) in images.enumerated() {
                guard case .url(let url) = image.source else { continue }
                guard WebImage.isWebURL(url) else {
                    if let loaded = CIImage(contentsOf: url, options: uprightImageOptions) {
                        input.images[index].source = .ciImage(loaded)
                    }
                    continue
                }
                let address = url.absoluteURL
                if known[address] == nil { known[address] = try await WebImage.download(at: url) }
                guard let download = known[address],
                    let loaded = CIImage(data: download.data, options: uprightImageOptions)
                else {
                    throw WebImageError(url: url)
                }
                input.images[index].source = .ciImage(loaded)
                let data = download.data
                if download.isComplete, kept.values.reduce(data.count, { $0 + $1.count }) <= limit {
                    kept[address] = data
                }
            }
            return input
        }
    }

    /// The error for a web image that can't be loaded, with the description that MLX's own error has.
    private struct WebImageError: LocalizedError {
        let url: URL

        var errorDescription: String? { "Unable to load image from URL: \(url.path)." }
    }

    /// Keeps vocabulary-derived tokens alive with the loaded model and tokenizer.
    private struct LoadedModelContext {
        let context: ModelContext
        let tokenCache = StructuredGenerationTokenCache()
    }

    /// Wrapper to store model availability state in NSCache.
    private final class CachedModelState: NSObject, @unchecked Sendable {
        enum Value {
            case loaded(LoadedModelContext)
            case failed(String)
        }

        let value: Value

        init(_ value: Value) {
            self.value = value
        }
    }

    /// Coordinates a bounded in-memory cache with structured, coalesced loading.
    private final class ModelContextCache: @unchecked Sendable {
        private let cache: NSCache<NSString, CachedModelState>
        private let inFlight = Locked<[String: Task<CachedModelState, Error>]>([:])

        /// Creates a cache with a count-based eviction limit.
        init(countLimit: Int) {
            let cache = NSCache<NSString, CachedModelState>()
            cache.countLimit = countLimit
            self.cache = cache
        }

        /// Returns a cached context or loads it exactly once per key.
        func context(
            for key: String,
            loader: @escaping @Sendable () async throws -> ModelContext
        ) async throws -> LoadedModelContext {
            let cacheKey = key as NSString
            // The cache returns an autoreleased object,
            // which would keep the model in memory after a request that never suspends.
            let cached = autoreleasepool { cache.object(forKey: cacheKey)?.value }
            if case .loaded(let context) = cached {
                return context
            }

            if let task = inFlightTask(for: key) {
                let cached = try await task.value
                if case .loaded(let context) = cached.value {
                    return context
                }
                throw CancellationError()
            }

            let task = Task {
                let context = try await loader()
                return CachedModelState(.loaded(LoadedModelContext(context: context)))
            }
            setInFlight(task, for: key)

            do {
                let cached = try await task.value
                cache.setObject(cached, forKey: cacheKey)
                clearInFlight(for: key)
                if case .loaded(let context) = cached.value {
                    return context
                }
                throw CancellationError()
            } catch {
                // Don't treat cancellations as load failures.
                if error is CancellationError || Task.isCancelled {
                    cache.removeObject(forKey: cacheKey)
                    clearInFlight(for: key)
                    throw error
                }
                cache.setObject(
                    CachedModelState(.failed(String(reflecting: error))),
                    forKey: cacheKey
                )
                clearInFlight(for: key)
                throw error
            }
        }

        /// Stores a context that is already loaded for the key.
        func insert(_ context: ModelContext, for key: String) {
            cache.setObject(CachedModelState(.loaded(LoadedModelContext(context: context))), forKey: key as NSString)
        }

        /// Removes a cached context for the key.
        func remove(for key: String) {
            cache.removeObject(forKey: key as NSString)
        }

        /// Clears all cached contexts.
        func removeAll() {
            cache.removeAllObjects()
        }

        /// Returns whether a cached context exists for the key.
        func contains(_ key: String) -> Bool {
            guard let cached = cache.object(forKey: key as NSString) else {
                return false
            }
            if case .loaded = cached.value {
                return true
            }
            return false
        }

        /// Returns a description of the most recent load failure for the key.
        func failureDescription(for key: String) -> String? {
            guard let cached = cache.object(forKey: key as NSString) else {
                return nil
            }
            if case .failed(let description) = cached.value {
                return description
            }
            return nil
        }

        /// Cancels in-flight work and removes cached data for the key.
        func removeAndCancel(for key: String) async {
            let task = removeInFlight(for: key)
            task?.cancel()
            cache.removeObject(forKey: key as NSString)
        }

        /// Cancels all in-flight work and clears cached data.
        func removeAllAndCancel() async {
            let tasks = removeAllInFlight()
            tasks.forEach { $0.cancel() }
            cache.removeAllObjects()
        }

        private func inFlightTask(for key: String) -> Task<CachedModelState, Error>? {
            inFlight.withLock { $0[key] }
        }

        private func setInFlight(_ task: Task<CachedModelState, Error>, for key: String) {
            inFlight.withLock { $0[key] = task }
        }

        private func clearInFlight(for key: String) {
            inFlight.withLock { $0[key] = nil }
        }

        private func removeInFlight(for key: String) -> Task<CachedModelState, Error>? {
            inFlight.withLock {
                let task = $0[key]
                $0[key] = nil
                return task
            }
        }

        private func removeAllInFlight() -> [Task<CachedModelState, Error>] {
            inFlight.withLock {
                let tasks = Array($0.values)
                $0.removeAll()
                return tasks
            }
        }
    }

    /// Runs `body`, which changes only MLX's cache, and ignores an MLX error.
    ///
    /// The first use of the cache starts Metal, which fails without a device or MLX's shader library.
    /// MLX's default error handler would then stop the process, even if the app never uses the model.
    private func ignoringMLXErrors(_ body: () -> Void) {
        try? withError { _ in body() }
    }

    /// Shared cache across MLXLanguageModel instances.
    private let sharedModelCache = ModelContextCache(countLimit: 3)

    // MARK: - MLXLanguageModel

    /// A language model that runs locally using MLX.
    ///
    /// Use this model to run language models on Apple silicon using the MLX framework.
    /// Models are automatically downloaded and cached when first used.
    ///
    /// ```swift
    /// let model = MLXLanguageModel(modelId: "mlx-community/Llama-3.2-3B-Instruct-4bit")
    /// ```
    ///
    /// When a session has tools and a response has a schema,
    /// the model calls tools first, as it does for a text response.
    /// It then generates the structured content from the tool calls and their outputs,
    /// and can't call a tool while it does.
    ///
    /// The model reads a tool's output as text.
    /// An image in the output becomes the text `<image>` at its position,
    /// so the model doesn't see the image; the transcript keeps it.
    public struct MLXLanguageModel: LanguageModel {
        /// The reason the model is unavailable.
        public enum UnavailableReason: Sendable, Equatable, Hashable {
            /// The model has not been loaded into memory yet.
            case notLoaded
            /// The model failed to load and includes the underlying error details.
            case failedToLoad(String)
        }

        /// Configures MLX-specific generation behavior.
        ///
        /// Set these values through
        /// `GenerationOptions[custom: MLXLanguageModel.self]`,
        /// an AnyLanguageModel extension.
        public struct CustomGenerationOptions: AnyLanguageModel.CustomGenerationOptions, Codable {
            /// Configures KV-cache behavior for MLX generation.
            public struct KVCache: Codable, Equatable, Sendable {
                /// Limits how many tokens the KV cache retains.
                ///
                /// Set this to `nil` to use the backend default.
                public var maxSize: Int?

                /// Sets the KV-cache quantization bit width.
                ///
                /// Set this to `nil` to disable KV quantization.
                public var bits: Int?

                /// Sets the token group size used for KV quantization.
                public var groupSize: Int

                /// Sets the token offset where quantized KV storage starts.
                public var quantizedStart: Int

                /// Default KV-cache options used when none are provided at runtime.
                /// By default, the token group size is 64 and the quantized start is 0.
                public static var `default`: Self {
                    .init(
                        maxSize: nil,
                        bits: nil,
                        groupSize: 64,
                        quantizedStart: 0
                    )
                }

                /// Creates KV-cache configuration for MLX generation.
                ///
                /// - Parameters:
                ///   - maxSize: The maximum number of tokens to retain in KV cache storage.
                ///     Pass `nil` to use the backend default.
                ///   - bits: The KV-cache quantization bit width.
                ///     Pass `nil` to disable KV quantization.
                ///   - groupSize: The token group size used for KV quantization.
                ///   - quantizedStart: The token index where quantized KV storage begins.
                public init(
                    maxSize: Int?,
                    bits: Int?,
                    groupSize: Int,
                    quantizedStart: Int
                ) {
                    self.maxSize = maxSize
                    self.bits = bits
                    self.groupSize = groupSize
                    self.quantizedStart = quantizedStart
                }
            }
            /// KV-cache configuration used for generation.
            public var kvCache: KVCache

            /// Configures media preprocessing applied before model input.
            public struct UserInputProcessing: Codable, Equatable, Sendable {
                /// Optional resize target applied to media before tokenization.
                public var resize: CGSize?

                /// Creates user-input processing configuration.
                ///
                /// - Parameter resize: Optional target size for media resizing.
                init(resize: CGSize?) {
                    self.resize = resize
                }

                /// Creates processing that resizes media to a fixed size.
                ///
                /// - Parameter size: Target size used for resizing media inputs.
                public static func resize(to size: CGSize) -> Self {
                    .init(resize: size)
                }

                var mlxValue: MLXLMCommon.UserInput.Processing {
                    .init(resize: resize)
                }
            }
            /// Processing to apply to user media before input preparation.
            public var userInputProcessing: UserInputProcessing?

            var processingForUserInput: MLXLMCommon.UserInput.Processing {
                userInputProcessing?.mlxValue
                    ?? .init(resize: nil)
            }

            /// Additional key-value pairs injected into the chat template rendering context.
            ///
            /// For the prompt that a structured response is generated from,
            /// `enable_thinking` is `false` unless you set it here,
            /// because the model can't write a thought before the JSON.
            public var additionalContext: [String: AnyLanguageModel.JSONValue]?

            var additionalContextForUserInput: [String: any Sendable]? {
                additionalContext?.mapValues { $0.toSendable() }
            }

            /// Top-p (nucleus) sampling threshold.
            ///
            /// A non-`nil` value overrides nucleus sampling from `GenerationOptions.sampling`.
            /// When this is `nil`, the nucleus sampling threshold is used if provided. If neither
            /// supplies a threshold, regular generation uses `1.0` and structured generation uses `0.95`.
            /// Set this to `1.0` to disable top-p sampling explicitly.
            public var topP: Float?

            /// Top-k sampling: restricts sampling to the `k` most likely tokens.
            ///
            /// A positive value restricts sampling to that many tokens. A non-`nil` value overrides
            /// top-k sampling from `GenerationOptions.sampling`. When this is `nil`, the top-k count
            /// is inherited if provided; if neither supplies a count, top-k sampling is disabled.
            /// Set this to `0` to disable top-k sampling explicitly.
            public var topK: Int?

            /// Min-p sampling threshold, relative to the most likely token's probability.
            ///
            /// Set this to `nil` or `0` to disable min-p sampling.
            public var minP: Float?

            /// Penalty factor applied to recently generated tokens to reduce repetition.
            ///
            /// Set this to `nil` to use no penalty for regular generation or `1.1` for
            /// structured generation. Set this to `1.0` to neutralize the penalty explicitly.
            public var repetitionPenalty: Float?

            /// Number of recent tokens considered by the repetition penalty.
            ///
            /// Set this to `nil` to use `20` for regular generation or `64` for structured generation.
            public var repetitionContextSize: Int?

            /// Additive penalty applied to tokens that appear in the recent context.
            ///
            /// Set this to `nil` or `0` to use no presence penalty.
            public var presencePenalty: Float?

            /// Number of recent tokens considered by the presence penalty.
            ///
            /// Set this to `nil` to use `20`.
            /// Set this to `0` or less to use no presence penalty.
            /// MLX can't use a window larger than `Int32.max`,
            /// so when the presence penalty is active,
            /// a larger value makes a request throw an error before the model loads.
            public var presenceContextSize: Int?

            /// Creates MLX-specific generation options.
            ///
            /// - Parameters:
            ///   - kvCache: KV-cache configuration used for generation.
            ///   - additionalContext: Additional key-value pairs injected into the chat
            ///     template rendering context.
            ///   - userInputProcessing: Processing to apply to user media before input preparation.
            ///     Defaults to `nil`, which lets MLX use its default media handling.
            ///   - topP: Top-p (nucleus) sampling override. Defaults to `nil`, which inherits the
            ///     core nucleus threshold if provided. When neither supplies a threshold, regular
            ///     generation uses `1.0` and structured generation uses `0.95`. Set to `1.0` to disable.
            ///   - topK: Top-k sampling override. Positive values restrict sampling to that many
            ///     tokens; `0` disables it. Defaults to `nil`, which inherits the core top-k count
            ///     if provided. When neither supplies a count, top-k sampling is disabled.
            ///   - minP: Min-p sampling threshold. Defaults to `nil` (disabled).
            ///   - repetitionPenalty: Repetition penalty factor. Defaults to `nil`, which uses no
            ///     penalty for regular generation or `1.1` for structured generation. Set to `1.0`
            ///     to neutralize the penalty explicitly.
            ///   - repetitionContextSize: Repetition-penalty token window. Defaults to `nil`
            ///     (`20` for regular generation or `64` for structured generation).
            ///   - presencePenalty: Additive presence penalty. Defaults to `nil` (disabled).
            ///   - presenceContextSize: Presence-penalty token window. Defaults to `nil` (`20`).
            public init(
                kvCache: KVCache,
                userInputProcessing: UserInputProcessing?,
                additionalContext: [String: AnyLanguageModel.JSONValue]?,
                topP: Float? = nil,
                topK: Int? = nil,
                minP: Float? = nil,
                repetitionPenalty: Float? = nil,
                repetitionContextSize: Int? = nil,
                presencePenalty: Float? = nil,
                presenceContextSize: Int? = nil
            ) {
                self.kvCache = kvCache
                self.additionalContext = additionalContext
                self.userInputProcessing = userInputProcessing
                self.topP = topP
                self.topK = topK
                self.minP = minP
                self.repetitionPenalty = repetitionPenalty
                self.repetitionContextSize = repetitionContextSize
                self.presencePenalty = presencePenalty
                self.presenceContextSize = presenceContextSize
            }

            /// Default MLX generation options used when none are provided at runtime.
            public static var `default`: Self {
                .init(
                    kvCache: .default,
                    userInputProcessing: nil,
                    additionalContext: nil
                )
            }
        }

        /// Controls GPU buffer-pool limits during active and idle phases.
        ///
        /// MLX keeps freed GPU buffers in a cache so that later allocations can reuse them.
        /// `MLX.Memory.cacheLimit` sets the largest size of that cache.
        /// The limit is one setting for the whole process:
        /// all `MLXLanguageModel` instances, your app,
        /// and any other package that uses MLX read and write the same value.
        ///
        /// `MLXLanguageModel` sets the limit at these times:
        ///
        /// - When you create a model and no generation is active,
        ///   the model sets the idle limit.
        /// - When a generation starts in `respond`, `streamResponse`, or a session prewarm,
        ///   the model sets the largest ``activeCacheLimit`` of all active generations.
        ///   A generation includes the time that it loads the model and calls tools.
        /// - When a generation ends,
        ///   the model sets the largest active limit of the generations that remain,
        ///   or the idle limit if no generation remains.
        ///   A generation that you cancel, or whose stream you stop reading,
        ///   ends when the model and any tool that it called have stopped.
        ///   A tool that ignores cancellation delays the end until it returns.
        /// - When you call `removeFromCache()` or `removeAllFromCache()`,
        ///   the model sets the idle limit.
        ///   If ``clearCacheOnEviction`` is `true`,
        ///   the model also calls `MLX.Memory.clearCache()`,
        ///   which frees all cached buffers in the process.
        ///   If a generation is active, both happen when the last one ends.
        ///
        /// When the model sets the idle limit, it also reduces a larger cache to that limit.
        /// MLX frees the least recently used buffers first,
        /// and can free more than the limit requires.
        /// The next generation allocates again the buffers that it needs.
        /// To keep the buffers between generations, use the same value for both limits.
        ///
        /// The idle limit is the largest ``idleCacheLimit``
        /// of all configurations that models in the process have used.
        /// The idle limit does not decrease when you remove a model from the cache.
        /// The ``clearCacheOnEviction`` value comes from the same configuration.
        /// If several configurations have that idle limit,
        /// removing a model clears the cache if the value is `true` in any of them.
        ///
        /// The model does not read the current limit before it changes it,
        /// and it does not restore an earlier value.
        /// If your app or another package sets `MLX.Memory.cacheLimit`,
        /// the model replaces that value at its next change.
        /// Code that sets the limit during a generation
        /// also replaces the value that the model set.
        /// To use one limit in the whole process,
        /// give all models a configuration that sets that value as both limits,
        /// and do not set `MLX.Memory.cacheLimit` in other code.
        public struct GPUMemoryConfiguration: Sendable, Hashable {
            /// The cache limit, in bytes, applied while at least one generation is active.
            ///
            /// The model applies a negative value as 0, which turns the cache off.
            public var activeCacheLimit: Int
            /// The cache limit, in bytes, applied when no generations are active.
            ///
            /// The model applies a negative value as 0, which turns the cache off.
            public var idleCacheLimit: Int
            /// Indicates whether MLX clears cached GPU buffers after you remove a model from the cache.
            public var clearCacheOnEviction: Bool

            /// Creates a GPU-memory configuration for MLX generations.
            ///
            /// - Parameters:
            ///   - activeCacheLimit: The GPU cache-limit value, in bytes, used during active generation.
            ///   - idleCacheLimit: The GPU cache-limit value, in bytes, used while idle.
            ///   - clearCacheOnEviction: A Boolean value that indicates whether to clear
            ///     cached GPU buffers after you remove a model from the cache.
            public init(
                activeCacheLimit: Int,
                idleCacheLimit: Int,
                clearCacheOnEviction: Bool = true
            ) {
                self.activeCacheLimit = activeCacheLimit
                self.idleCacheLimit = idleCacheLimit
                self.clearCacheOnEviction = clearCacheOnEviction
            }

            /// Returns a memory configuration using physical-memory heuristics.
            ///
            /// The active limit scales with device RAM,
            /// and the idle limit stays conservative to reduce background memory pressure.
            public static var automatic: GPUMemoryConfiguration {
                let ramBytes = ProcessInfo.processInfo.physicalMemory
                let ramGB = ramBytes / (1024 * 1024 * 1024)
                let active: Int
                switch ramGB {
                case ..<4:
                    active = 128_000_000
                case ..<6:
                    active = 256_000_000
                case ..<8:
                    active = 512_000_000
                default:
                    active = 768_000_000
                }

                return .init(
                    activeCacheLimit: active,
                    idleCacheLimit: 50_000_000,
                    clearCacheOnEviction: true
                )
            }

            /// Returns a memory configuration that leaves GPU cache effectively unconstrained.
            ///
            /// Use this when your application prefers maximum reuse over memory reclamation.
            public static var unconstrained: GPUMemoryConfiguration {
                .init(
                    activeCacheLimit: Int.max,
                    idleCacheLimit: Int.max,
                    clearCacheOnEviction: false
                )
            }
        }

        private struct CacheConfigSignature: Equatable {
            let maxKVSize: Int?
            let kvBits: Int?
            let kvGroupSize: Int
            let quantizedKVStart: Int
        }

        private final class SessionCacheEntry: @unchecked Sendable {
            let kvCache: [MLXLMCommon.KVCache]
            let prefillTokenCount: Int
            let prefixTokens: [Int32]
            let cacheConfigSignature: CacheConfigSignature
            /// Model state that continuing this cache requires, such as M-RoPE position deltas.
            let state: MLXLMCommon.LMOutput.State?

            init(
                kvCache: [MLXLMCommon.KVCache],
                prefillTokenCount: Int,
                prefixTokens: [Int32],
                cacheConfigSignature: CacheConfigSignature,
                state: MLXLMCommon.LMOutput.State?
            ) {
                self.kvCache = kvCache
                self.state = state
                self.prefillTokenCount = prefillTokenCount
                self.prefixTokens = prefixTokens
                self.cacheConfigSignature = cacheConfigSignature
            }
        }

        private final class SessionKVStore: @unchecked Sendable {
            private final class WeakSessionReference: @unchecked Sendable {
                weak var session: LanguageModelSession?

                init(_ session: LanguageModelSession) {
                    self.session = session
                }
            }

            private struct SessionBucket {
                let sessionReference: WeakSessionReference
                var modelEntries: [String: SessionCacheEntry]
            }

            private let lock = NSLock()
            private var buckets: [ObjectIdentifier: SessionBucket] = [:]

            /// Removes and returns the entry, so that no other request can use it.
            func take(
                for session: LanguageModelSession,
                modelKey: String
            ) -> SessionCacheEntry? {
                lock.withLock {
                    reapDeadSessionsLocked()
                    let id = ObjectIdentifier(session)
                    guard var bucket = buckets[id] else {
                        return nil
                    }
                    let entry = bucket.modelEntries.removeValue(forKey: modelKey)
                    if bucket.modelEntries.isEmpty {
                        buckets[id] = nil
                    } else {
                        buckets[id] = bucket
                    }
                    return entry
                }
            }

            func set(
                _ entry: SessionCacheEntry,
                for session: LanguageModelSession,
                modelKey: String
            ) {
                lock.withLock {
                    reapDeadSessionsLocked()
                    let id = ObjectIdentifier(session)
                    var bucket =
                        buckets[id]
                        ?? SessionBucket(
                            sessionReference: WeakSessionReference(session),
                            modelEntries: [:]
                        )
                    bucket.modelEntries[modelKey] = entry
                    buckets[id] = bucket
                }
            }

            func removeEntries(forModelKey modelKey: String) {
                lock.withLock {
                    reapDeadSessionsLocked()
                    for id in Array(buckets.keys) {
                        guard var bucket = buckets[id] else {
                            continue
                        }
                        bucket.modelEntries[modelKey] = nil
                        if bucket.modelEntries.isEmpty {
                            buckets[id] = nil
                        } else {
                            buckets[id] = bucket
                        }
                    }
                }
            }

            func removeAll() {
                lock.withLock {
                    buckets.removeAll()
                }
            }

            private func reapDeadSessionsLocked() {
                let deadSessionIDs = buckets.compactMap { id, bucket in
                    bucket.sessionReference.session == nil ? id : nil
                }
                for id in deadSessionIDs {
                    buckets[id] = nil
                }
            }
        }

        private final class SessionGenerationGate: @unchecked Sendable {
            private let lock = NSLock()
            private var activeSessions: Set<ObjectIdentifier> = []
            private var prewarms: [ObjectIdentifier: Task<Void, Never>] = [:]

            /// Reserves the session for a request, unless another request has it.
            ///
            /// A prewarm doesn't stop a request from taking the session,
            /// but the request must call ``waitForPrewarm(session:)`` before it generates.
            func acquire(session: LanguageModelSession) -> Bool {
                lock.withLock {
                    let id = ObjectIdentifier(session)
                    guard !activeSessions.contains(id) else {
                        return false
                    }
                    activeSessions.insert(id)
                    return true
                }
            }

            /// Starts a prewarm, unless the session has a request or another prewarm.
            func startPrewarm(
                session: LanguageModelSession,
                operation: @escaping @Sendable () async -> Void
            ) -> Task<Void, Never>? {
                lock.withLock {
                    let id = ObjectIdentifier(session)
                    guard !activeSessions.contains(id), prewarms[id] == nil else {
                        return nil
                    }
                    let task = Task {
                        await operation()
                        finishPrewarm(session: session)
                    }
                    prewarms[id] = task
                    return task
                }
            }

            /// Waits for a prewarm that started before the session's request.
            ///
            /// Throws `CancellationError` if the request is cancelled, and lets the prewarm go on.
            func waitForPrewarm(session: LanguageModelSession) async throws {
                if let prewarm = lock.withLock({ prewarms[ObjectIdentifier(session)] }) {
                    // Waiting for the stream ends on cancellation, which waiting for a task's value doesn't.
                    let (finished, continuation) = AsyncStream<Never>.makeStream()
                    Task {
                        await prewarm.value
                        continuation.finish()
                    }
                    for await _ in finished {}
                }
                try Task.checkCancellation()
            }

            private func finishPrewarm(session: LanguageModelSession) {
                lock.withLock {
                    prewarms[ObjectIdentifier(session)] = nil
                }
            }

            func release(session: LanguageModelSession) {
                _ = lock.withLock {
                    activeSessions.remove(ObjectIdentifier(session))
                }
            }
        }

        /// Sets MLX's cache limit for the generations of every model in the process.
        ///
        /// See ``GPUMemoryConfiguration`` for the rules.
        final class GPUMemoryManager: Sendable {
            /// The manager that models share, because MLX has one cache for the process.
            static let shared = GPUMemoryManager(
                setCacheLimit: { limit in ignoringMLXErrors { MLX.Memory.cacheLimit = limit } },
                trimCache: {
                    ignoringMLXErrors {
                        // MLX reduces the cache to its limit only at its next allocation,
                        // which an idle process might never make, so make one.
                        // One byte can't take a larger buffer out of the cache before MLX checks the limit.
                        _ = MLXArray(false)
                    }
                },
                clearCache: { ignoringMLXErrors { MLX.Memory.clearCache() } }
            )

            private struct State {
                /// Every configuration that a model has used.
                var configurations: Set<GPUMemoryConfiguration> = []
                var activeScopes: [UUID: GPUMemoryConfiguration] = [:]
                /// Whether a model was removed since the process was last idle.
                var isEvictionPending = false

                /// The limit that applies now.
                ///
                /// MLX reads the limit as an unsigned number,
                /// so a negative one would turn the limit off.
                var cacheLimit: Int { max(0, activeScopes.values.map(\.activeCacheLimit).max() ?? idleCacheLimit) }

                var clearsCacheOnEviction: Bool {
                    policies.contains { $0.idleCacheLimit == idleCacheLimit && $0.clearCacheOnEviction }
                }

                private var idleCacheLimit: Int { policies.map(\.idleCacheLimit).max() ?? 0 }

                private var policies: Set<GPUMemoryConfiguration> {
                    configurations.isEmpty ? [.automatic] : configurations
                }
            }

            private let state = Locked(State())
            private let setCacheLimit: @Sendable (Int) -> Void
            private let trimCache: @Sendable () -> Void
            private let clearCache: @Sendable () -> Void

            /// Creates a manager.
            ///
            /// Tests pass functions that record the calls and don't change MLX's settings.
            ///
            /// - Parameters:
            ///   - setCacheLimit: Sets the limit, and can leave a larger cache as it is.
            ///   - trimCache: Reduces the cache to the limit.
            ///   - clearCache: Frees the whole cache.
            init(
                setCacheLimit: @escaping @Sendable (Int) -> Void,
                trimCache: @escaping @Sendable () -> Void,
                clearCache: @escaping @Sendable () -> Void
            ) {
                self.setCacheLimit = setCacheLimit
                self.trimCache = trimCache
                self.clearCache = clearCache
            }

            /// Includes a new model's configuration in the idle limit.
            func register(_ configuration: GPUMemoryConfiguration) {
                updateIdleCache { $0.configurations.insert(configuration) }
            }

            /// Starts a scope that uses the GPU.
            func markActive(_ configuration: GPUMemoryConfiguration) -> UUID {
                let id = UUID()
                state.withLock { state in
                    state.configurations.insert(configuration)
                    state.activeScopes[id] = configuration
                    // Set the limit under the lock here and below,
                    // so that two scopes can't apply their limits in the wrong order.
                    setCacheLimit(state.cacheLimit)
                }
                return id
            }

            /// Ends a scope. Its work must have stopped and released the model.
            func markIdle(scope id: UUID) {
                updateIdleCache { state in
                    state.activeScopes[id] = nil
                    if !state.activeScopes.isEmpty { setCacheLimit(state.cacheLimit) }
                }
            }

            /// Runs an operation in a scope.
            func withScope<T>(
                _ configuration: GPUMemoryConfiguration,
                isolation: isolated (any Actor)? = #isolation,
                _ operation: () async throws -> T
            ) async rethrows -> T {
                let scope = markActive(configuration)
                defer { markIdle(scope: scope) }
                return try await operation()
            }

            /// Applies the idle limit and the eviction policy after a model is removed,
            /// now or when the last active scope ends.
            func evict() {
                updateIdleCache { $0.isEvictionPending = true }
            }

            /// Changes the state, then applies the idle limit and any pending eviction if no scope is active.
            private func updateIdleCache(_ change: (inout State) -> Void) {
                let reduceCache: (@Sendable () -> Void)? = state.withLock { state in
                    change(&state)
                    guard state.activeScopes.isEmpty else { return nil }
                    setCacheLimit(state.cacheLimit)
                    defer { state.isEvictionPending = false }
                    return state.isEvictionPending && state.clearsCacheOnEviction ? clearCache : trimCache
                }
                // Clearing the cache takes MLX's evaluation lock,
                // which another thread can hold while it schedules GPU work, so this runs after the lock.
                // If a scope starts in the meantime, trimming uses its limit,
                // and clearing takes only buffers that it could have reused.
                reduceCache?()
            }
        }

        private static let sessionKVCache = SessionKVStore()
        private static let sessionGenerationGate = SessionGenerationGate()

        /// The model identifier.
        public let modelId: String

        /// The Hugging Face Hub client used for downloading models.
        public let hub: HubClient?

        /// The local directory containing the model files.
        public let directory: URL?

        /// GPU memory behavior used for this model's generation scopes.
        ///
        /// The model applies these limits to MLX's cache limit,
        /// which is one setting for the whole process.
        /// See ``GPUMemoryConfiguration`` for when the model changes the limit.
        public let gpuMemory: GPUMemoryConfiguration

        /// The manager that applies `gpuMemory`.
        private let memoryManager: GPUMemoryManager

        /// The cache that keeps the loaded model.
        private let modelCache: ModelContextCache

        /// Creates an MLX language model.
        ///
        /// - Parameters:
        ///   - modelId: The model identifier (for example, "mlx-community/Llama-3.2-3B-Instruct-4bit").
        ///   - hub: An optional Hugging Face Hub client for downloading models. If not provided, the default client is used.
        ///   - directory: An optional local directory URL containing the model files. If provided, the model is loaded from this directory instead of downloading.
        ///   - gpuMemory: The GPU-memory behavior used for this model's active and idle phases.
        public init(
            modelId: String,
            hub: HubClient? = nil,
            directory: URL? = nil,
            gpuMemory: GPUMemoryConfiguration = .automatic
        ) {
            self.init(
                modelId: modelId,
                hub: hub,
                directory: directory,
                gpuMemory: gpuMemory,
                memoryManager: .shared,
                modelCache: sharedModelCache
            )
        }

        /// Creates a model with its own model cache, for tests.
        ///
        /// Tests run at the same time, and models in other tests could evict this one from the shared cache.
        init(
            modelId: String,
            directory: URL? = nil,
            gpuMemory: GPUMemoryConfiguration = .automatic,
            memoryManager: GPUMemoryManager
        ) {
            self.init(
                modelId: modelId,
                hub: nil,
                directory: directory,
                gpuMemory: gpuMemory,
                memoryManager: memoryManager,
                modelCache: ModelContextCache(countLimit: 1)
            )
        }

        private init(
            modelId: String,
            hub: HubClient?,
            directory: URL?,
            gpuMemory: GPUMemoryConfiguration,
            memoryManager: GPUMemoryManager,
            modelCache: ModelContextCache
        ) {
            self.modelId = modelId
            self.hub = hub
            self.directory = directory
            self.gpuMemory = gpuMemory
            self.memoryManager = memoryManager
            self.modelCache = modelCache
            memoryManager.register(gpuMemory)
        }

        /// The current availability of this model in memory.
        public var availability: Availability<UnavailableReason> {
            let key = directory?.absoluteString ?? modelId
            if modelCache.contains(key) {
                return .available
            }

            if let failureDescription = modelCache.failureDescription(for: key) {
                return .unavailable(.failedToLoad(failureDescription))
            }

            return .unavailable(.notLoaded)
        }

        /// Removes this model from the shared cache and cancels any in-flight load.
        ///
        /// Call this to free memory when the model is no longer needed.
        /// The model will be reloaded automatically on the next request.
        public func removeFromCache() async {
            let key = directory?.absoluteString ?? modelId
            await modelCache.removeAndCancel(for: key)
            Self.removeSessionCaches(forModelKey: modelSessionCacheKey())
            memoryManager.evict()
        }

        /// Removes all MLX models from the shared cache and cancels in-flight loads.
        public static func removeAllFromCache() async {
            await sharedModelCache.removeAllAndCancel()
            sessionKVCache.removeAll()
            GPUMemoryManager.shared.evict()
        }

        /// Makes `context` this model's loaded context, in place of the one it would load.
        ///
        /// Tests use this to run generation with a scripted model and tokenizer.
        internal func insertIntoCache(_ context: ModelContext) {
            modelCache.insert(Self.addingTurnEndTokens(to: context), for: directory?.absoluteString ?? modelId)
        }

        /// Adds the tokens that end a turn to the end tokens in the configuration of `context`.
        ///
        /// Some copies of models, such as Gemma 3 1B and Phi-3 mini, name only the end of a text there,
        /// and would go on after their turn until the token limit.
        /// Text responses, tool calls, and structured responses all read the configuration.
        private static func addingTurnEndTokens(to context: ModelContext) -> ModelContext {
            var context = context
            let tokenizer = context.tokenizer
            context.configuration.eosTokenIds.formUnion(
                turnEndTokens { token in
                    // Some tokenizers return the unknown token's ID for a token that they don't have.
                    guard let id = tokenizer.convertTokenToId(token), tokenizer.convertIdToToken(id) == token
                    else { return nil }
                    // An `<|end|>` that isn't a control token can end a part of the turn,
                    // such as the thought, with the answer after it.
                    if token == "<|end|>", !tokenizer.decode(tokenIds: [id], skipSpecialTokens: true).isEmpty {
                        return nil
                    }
                    return id
                }
            )
            return context
        }

        /// Get or load model context with caching
        private func loadContext(modelId: String, hub: HubClient?, directory: URL?) async throws -> LoadedModelContext {
            let key = directory?.absoluteString ?? modelId

            return try await modelCache.context(for: key) {
                // mlx-swift-lm 3 requires explicit downloader and tokenizer loaders,
                // macros resolve them to be backed by HubClient, AutoTokenizer.
                let context: ModelContext
                if let directory {
                    context = try await loadModel(from: directory, using: #huggingFaceTokenizerLoader())
                } else if let hub {
                    context = try await loadModel(
                        from: #hubDownloader(hub),
                        using: #huggingFaceTokenizerLoader(),
                        id: modelId
                    )
                } else {
                    context = try await loadModel(
                        from: #hubDownloader(),
                        using: #huggingFaceTokenizerLoader(),
                        id: modelId
                    )
                }
                return Self.addingTurnEndTokens(to: context)
            }
        }

        private static func sessionKey(model: MLXLanguageModel) -> String {
            let directoryKey = model.directory?.absoluteString ?? ""
            return "\(model.modelId)|\(directoryKey)"
        }

        private func modelSessionCacheKey() -> String {
            Self.sessionKey(model: self)
        }

        private func takeSessionCache(for session: LanguageModelSession) -> SessionCacheEntry? {
            Self.sessionKVCache.take(for: session, modelKey: modelSessionCacheKey())
        }

        private func setSessionCache(_ entry: SessionCacheEntry, for session: LanguageModelSession) {
            Self.sessionKVCache.set(entry, for: session, modelKey: modelSessionCacheKey())
        }

        private static func removeSessionCaches(forModelKey modelKey: String) {
            sessionKVCache.removeEntries(forModelKey: modelKey)
        }

        private static func concurrentSessionError() -> LanguageModelSession.GenerationError {
            .concurrentRequests(
                .init(
                    debugDescription:
                        "Concurrent requests on the same LanguageModelSession are not supported for MLX due to cache and memory management constraints."
                )
            )
        }

        private static func acquireGenerationSlot(for session: LanguageModelSession) -> Bool {
            sessionGenerationGate.acquire(session: session)
        }

        private static func releaseGenerationSlot(for session: LanguageModelSession) {
            sessionGenerationGate.release(session: session)
        }

        private func cacheSignature(from parameters: MLXLMCommon.GenerateParameters) -> CacheConfigSignature {
            CacheConfigSignature(
                maxKVSize: parameters.maxKVSize,
                kvBits: parameters.kvBits,
                kvGroupSize: parameters.kvGroupSize,
                quantizedKVStart: parameters.quantizedKVStart
            )
        }

        private func tokens(from input: MLXLMCommon.LMInput) -> [Int32] {
            input.text.tokens.asArray(Int32.self)
        }

        /// Returns the number of cached tokens that can be reused, or zero for a cache miss.
        ///
        /// This is the longest common prefix of the cached and current tokens,
        /// leaving at least one current token to evaluate.
        /// Reusing less than the whole cache requires trimming it, so `canTrim` must be true.
        ///
        /// A cache whose offset doesn't match the stored prefix can't be reused.
        internal static func reusablePrefixTokenCount(
            prefixTokens: [Int32],
            prefillTokenCount: Int,
            cacheOffset: Int,
            currentTokens: [Int32],
            configurationMatches: Bool,
            hasMedia: Bool,
            canTrim: Bool
        ) -> Int {
            guard !hasMedia, configurationMatches,
                prefillTokenCount > 0, cacheOffset == prefillTokenCount,
                prefixTokens.count == prefillTokenCount
            else { return 0 }
            let commonCount = zip(prefixTokens, currentTokens).prefix { $0 == $1 }.count
            let reusableCount = min(commonCount, currentTokens.count - 1)
            guard reusableCount > 0, reusableCount == prefillTokenCount || canTrim else { return 0 }
            return reusableCount
        }

        /// Returns the tokens and mask that follow a cached prefix of `count` tokens.
        ///
        /// Tokens are rank 1 from text-only processors and `[1, length]` from some VLM processors,
        /// so this slices the last axis.
        internal static func droppingCachedPrefix(
            of text: MLXLMCommon.LMInput.Text,
            count: Int
        ) -> MLXLMCommon.LMInput.Text {
            MLXLMCommon.LMInput.Text(
                tokens: text.tokens[.ellipsis, count...],
                mask: text.mask?[.ellipsis, count...]
            )
        }

        /// Trims the last `numTokens` tokens from a cache,
        /// and returns whether it removed exactly that many.
        ///
        /// A cache can report that it's trimmable and still trim less,
        /// as LFM2's convolution layers do past their rewind limit,
        /// so the caller must not reuse the cache when this returns false.
        private static func trimPromptCache(_ cache: [MLXLMCommon.KVCache], numTokens: Int) -> Bool {
            MLXLMCommon.trimPromptCache(cache, numTokens: numTokens) == numTokens
        }

        /// Returns the cache for a request, with the part of the prompt that the cache doesn't hold.
        ///
        /// This takes the session's cache out of the store,
        /// and only a request that completes puts its cache back.
        /// A cancelled stream lets go of the session while its generation is still stopping,
        /// so the next request must not share the cache that the generation writes to,
        /// and the stream must not remove the cache that the next request stores.
        private func resolveCache(
            session: LanguageModelSession,
            lmInput: MLXLMCommon.LMInput,
            generateParameters: MLXLMCommon.GenerateParameters,
            context: ModelContext
        ) throws -> (
            cache: [MLXLMCommon.KVCache], input: MLXLMCommon.LMInput, fullTokens: [Int32], cachedTokenCount: Int,
            state: MLXLMCommon.LMOutput.State?
        ) {
            let signature = cacheSignature(from: generateParameters)
            let fullTokens = tokens(from: lmInput)
            let existingEntry = takeSessionCache(for: session)

            let cachedCount =
                existingEntry.map { entry in
                    Self.reusablePrefixTokenCount(
                        prefixTokens: entry.prefixTokens,
                        prefillTokenCount: entry.prefillTokenCount,
                        cacheOffset: entry.kvCache.first?.offset ?? 0,
                        currentTokens: fullTokens,
                        configurationMatches: entry.cacheConfigSignature == signature,
                        hasMedia: lmInput.image != nil || lmInput.video != nil,
                        canTrim: MLXLMCommon.canTrimPromptCache(entry.kvCache)
                    )
                } ?? 0
            // If the cache can't drop the tokens after the reused prefix, build a new one.
            if let existingEntry, cachedCount > 0,
                Self.trimPromptCache(
                    existingEntry.kvCache,
                    numTokens: existingEntry.prefillTokenCount - cachedCount
                )
            {
                let partialText = Self.droppingCachedPrefix(of: lmInput.text, count: cachedCount)
                return (
                    existingEntry.kvCache, MLXLMCommon.LMInput(text: partialText), fullTokens, cachedCount,
                    existingEntry.state
                )
            }

            let newCache = try context.model.newCache(parameters: generateParameters)
            return (newCache, lmInput, fullTokens, 0, nil)
        }

        /// Returns whether the prompt ends inside an open reasoning block,
        /// as when DeepSeek-R1's chat template ends the prompt with `<think>`.
        ///
        /// The model then writes its thought without an opening delimiter,
        /// so generation must start inside the block
        /// for the thought to arrive as reasoning and not as text.
        /// Pass the whole prompt: a cached prefix can hold part of the delimiter.
        private static func promptEndsInsideReasoning(_ promptTokens: [Int32], context: ModelContext) -> Bool {
            guard let config = context.configuration.reasoningConfig, !promptTokens.isEmpty else { return false }
            return MLXLMCommon.ReasoningEventEmitter.promptEndsInsideReasoning(
                promptTokens: promptTokens.map(Int.init),
                config: config,
                tokenizer: context.tokenizer
            )
        }

        /// Starts generation, reusing the session's cache when it can.
        ///
        /// Some models, such as Qwen3-VL, need model state along with a reused cache.
        /// The session cache keeps the state from the request that filled it.
        /// If a model still throws `ContinuationStateError`,
        /// start again from an empty cache.
        private func startGeneration(
            session: LanguageModelSession,
            lmInput: MLXLMCommon.LMInput,
            generateParameters: MLXLMCommon.GenerateParameters,
            context: ModelContext
        ) throws -> (
            stream: AsyncStream<MLXLMCommon.Generation>, task: Task<Void, Never>, cache: [MLXLMCommon.KVCache],
            fullTokens: [Int32], cachedTokenCount: Int, state: MLXLMCommon.LMOutput.State?
        ) {
            func start(
                _ resolved: (
                    cache: [MLXLMCommon.KVCache], input: MLXLMCommon.LMInput, fullTokens: [Int32],
                    cachedTokenCount: Int, state: MLXLMCommon.LMOutput.State?
                )
            ) throws -> (
                stream: AsyncStream<MLXLMCommon.Generation>, task: Task<Void, Never>, cache: [MLXLMCommon.KVCache],
                fullTokens: [Int32], cachedTokenCount: Int, state: MLXLMCommon.LMOutput.State?
            ) {
                // Creating the iterator evaluates the prompt.
                // Its state then anchors the next request that reuses this cache.
                let iterator = try MLXLMCommon.TokenIterator(
                    input: resolved.input,
                    model: context.model,
                    cache: resolved.cache,
                    state: resolved.state,
                    parameters: generateParameters
                )
                let state = iterator.state
                let (stream, task) = MLXLMCommon.generateTask(
                    promptTokenCount: resolved.input.text.tokens.size,
                    modelConfiguration: context.configuration,
                    tokenizer: context.tokenizer,
                    iterator: iterator,
                    toolCallPolicy: generateParameters.toolCallPolicy,
                    reasoningPrimedInside: Self.promptEndsInsideReasoning(resolved.fullTokens, context: context)
                )
                return (stream, task, resolved.cache, resolved.fullTokens, resolved.cachedTokenCount, state)
            }

            let resolved = try resolveCache(
                session: session,
                lmInput: lmInput,
                generateParameters: generateParameters,
                context: context
            )
            do {
                return try start(resolved)
            } catch is MLXLMCommon.ContinuationStateError where resolved.cachedTokenCount > 0 {
                return try start(
                    resolveCache(
                        session: session,
                        lmInput: lmInput,
                        generateParameters: generateParameters,
                        context: context
                    )
                )
            }
        }

        private func storeSessionCache(
            cache: [MLXLMCommon.KVCache],
            fullTokens: [Int32],
            state: MLXLMCommon.LMOutput.State?,
            generateParameters: MLXLMCommon.GenerateParameters,
            session: LanguageModelSession
        ) {
            // After generation, the cache also holds the response tokens.
            // The next prompt encodes the response again through the chat template,
            // so keep only the prompt, or store nothing if the cache can't be trimmed.
            let generatedCount = (cache.first?.offset ?? 0) - fullTokens.count
            if generatedCount > 0, !Self.trimPromptCache(cache, numTokens: generatedCount) {
                return
            }

            let offset = cache.first?.offset ?? 0
            let prefillCount = max(0, min(offset, fullTokens.count))
            guard prefillCount > 0 else {
                return
            }

            let prefixTokens = Array(fullTokens.prefix(prefillCount))
            let entry = SessionCacheEntry(
                kvCache: cache,
                prefillTokenCount: prefillCount,
                prefixTokens: prefixTokens,
                cacheConfigSignature: cacheSignature(from: generateParameters),
                state: state
            )
            setSessionCache(entry, for: session)
        }

        private func mlxToolSpecs(for tools: [any Tool]) -> [ToolSpec]? {
            tools.isEmpty ? nil : tools.map { convertToolToMLXSpec($0) }
        }

        private func makeUserInput(
            chat: [MLXLMCommon.Chat.Message],
            tools: [ToolSpec]?,
            processing: MLXLMCommon.UserInput.Processing = .init(resize: nil),
            additionalContext: [String: any Sendable]? = nil
        ) -> MLXLMCommon.UserInput {
            return MLXLMCommon.UserInput(
                chat: chat,
                processing: processing,
                tools: tools,
                additionalContext: additionalContext,
            )
        }

        public func respond<Content>(
            within session: LanguageModelSession,
            to prompt: Prompt,
            generating type: Content.Type,
            includeSchemaInPrompt: Bool,
            options: GenerationOptions
        ) async throws -> LanguageModelSession.Response<Content> where Content: Generable {
            try await respond(
                within: session,
                to: prompt,
                generating: type,
                schema: type.generationSchema,
                includeSchemaInPrompt: includeSchemaInPrompt,
                options: options
            )
        }

        public func respond(
            within session: LanguageModelSession,
            to prompt: Prompt,
            schema: GenerationSchema,
            includeSchemaInPrompt: Bool,
            options: GenerationOptions
        ) async throws -> LanguageModelSession.Response<GeneratedContent> {
            try await respond(
                within: session,
                to: prompt,
                generating: GeneratedContent.self,
                schema: schema,
                includeSchemaInPrompt: includeSchemaInPrompt,
                options: options
            )
        }

        private func respond<Content>(
            within session: LanguageModelSession,
            to prompt: Prompt,
            generating type: Content.Type,
            schema: GenerationSchema,
            includeSchemaInPrompt: Bool,
            options: GenerationOptions
        ) async throws -> LanguageModelSession.Response<Content> where Content: Generable {
            try validatePresencePenalty(options)
            guard Self.acquireGenerationSlot(for: session) else {
                throw Self.concurrentSessionError()
            }
            defer { Self.releaseGenerationSlot(for: session) }
            return try await respondInGenerationSlot(
                within: session,
                to: prompt,
                generating: type,
                schema: schema,
                includeSchemaInPrompt: includeSchemaInPrompt,
                options: options
            )
        }

        /// Responds to a request that has the session's generation slot.
        private func respondInGenerationSlot<Content>(
            within session: LanguageModelSession,
            to prompt: Prompt,
            generating type: Content.Type,
            schema: GenerationSchema,
            includeSchemaInPrompt: Bool,
            options: GenerationOptions
        ) async throws -> LanguageModelSession.Response<Content> where Content: Generable {
            try await Self.sessionGenerationGate.waitForPrewarm(session: session)
            // The model is released when the operation returns, before the scope ends.
            return try await memoryManager.withScope(gpuMemory) {
                try await generateResponse(
                    within: session,
                    to: prompt,
                    generating: type,
                    schema: schema,
                    includeSchemaInPrompt: includeSchemaInPrompt,
                    options: options
                )
            }
        }

        private func generateResponse<Content>(
            within session: LanguageModelSession,
            to prompt: Prompt,
            generating type: Content.Type,
            schema: GenerationSchema,
            includeSchemaInPrompt: Bool,
            options: GenerationOptions
        ) async throws -> LanguageModelSession.Response<Content> where Content: Generable {
            // Get cached or load fresh ModelContext
            let loaded = try await loadContext(modelId: modelId, hub: hub, directory: directory)
            defer { withExtendedLifetime(loaded) {} }
            let context = loaded.context

            // Map AnyLanguageModel GenerationOptions to MLX GenerateParameters
            let generateParameters = toGenerateParameters(options)

            // Extract additional context from custom options
            let additionalContext = options[custom: MLXLanguageModel.self]?.additionalContextForUserInput
            let userInputProcessing =
                options[custom: MLXLanguageModel.self]?.processingForUserInput
                ?? .init(resize: nil)

            var pendingChat: [MLXLMCommon.Chat.Message] = []

            var usage = RequestsUsage()
            var allTextChunks: [String] = []
            var allEntries: [Transcript.Entry] = []
            let toolRounds = session.toolRoundLimit(for: "MLX", options: options)
            var requestContext: LanguageModelSession.RequestContext

            // Loop until no more tool calls.
            // A structured response runs the same tool loop as a text response.
            // When the model answers without calling a tool,
            // the response generates its content from the tool calls and outputs.
            while true {
                requestContext = session.resolvedRequestContext()
                // MLX has no tool-choice setting.
                let tools = options.toolsOffered(from: requestContext.tools)
                if type != String.self, tools.isEmpty {
                    break
                }
                let toolSpecs = mlxToolSpecs(for: tools)
                let chat =
                    try convertTranscriptToMLXChat(
                        requestContext: requestContext,
                        fallbackPrompt: prompt.description,
                        readsImages: context.readsImages
                    ) + pendingChat
                // Build user input with current chat history and tools
                let userInput = makeUserInput(
                    chat: chat,
                    tools: toolSpecs,
                    processing: userInputProcessing,
                    additionalContext: additionalContext
                )
                let lmInput = try await context.processor.prepare(
                    input: context.loadingWebImages(in: userInput, for: session)
                )
                // After a stream is cancelled, such as while a tool ran,
                // the session's cache belongs to the next request.
                try Task.checkCancellation()
                // Generate
                let resolved = try startGeneration(
                    session: session,
                    lmInput: lmInput,
                    generateParameters: generateParameters,
                    context: context
                )
                let stream = resolved.stream

                var chunks: [String] = []
                var thinking = ""
                var collectedToolCalls: [MLXLMCommon.ToolCall] = []
                var rejectedToolCall: MLXLMCommon.RejectedToolCall?

                for await item in stream {
                    switch item {
                    case .chunk(let text):
                        chunks.append(text)
                    case .info(let info):
                        usage.add(
                            LocalGenerationUsage(
                                promptTokenCount: lmInput.text.tokens.size,
                                cachedTokenCount: resolved.cachedTokenCount,
                                generatedTokenCount: info.generationTokenCount
                            ).value
                        )
                    case .toolCall(let call):
                        collectedToolCalls.append(call)
                    case .rejectedToolCall(let rejection):
                        rejectedToolCall = rejectedToolCall ?? rejection
                    case .reasoning(let text):
                        thinking += text
                    case .steering:
                        // Only an MLX chat session emits steering events.
                        break
                    }
                }
                // Generation goes on for a moment after the stream ends,
                // so wait until it stops using the model and cache.
                await resolved.task.value
                // The stream ends early when the task is cancelled,
                // so the text is incomplete and stays out of the transcript.
                // The cache may hold part of the response, so it isn't stored.
                try Task.checkCancellation()
                if let rejectedToolCall {
                    throw MLXLMCommon.RejectedToolCallError(rejectedToolCall)
                }
                storeSessionCache(
                    cache: resolved.cache,
                    fullTokens: resolved.fullTokens,
                    state: resolved.state,
                    generateParameters: generateParameters,
                    session: session
                )

                let assistantText = chunks.joined()
                allTextChunks.append(assistantText)
                let reasoning = thinking.isEmpty ? nil : Transcript.Reasoning.mlx(thinking)

                // If there are tool calls, execute them and continue
                if !collectedToolCalls.isEmpty {
                    try session.recordToolRound(toolRounds, completed: allEntries)
                    if let reasoning {
                        allEntries.append(.reasoning(reasoning))
                        try await session.profileDidProduceEntries(
                            [.reasoning(reasoning)],
                            requestContext: requestContext,
                            currentRoundEntries: allEntries
                        )
                    }

                    let (callsEntry, resolution) = try await resolveToolCalls(
                        collectedToolCalls,
                        requestContext: requestContext,
                        offeredTools: tools,
                        currentRoundEntries: allEntries,
                        session: session
                    )
                    switch resolution {
                    case .stop:
                        allEntries.append(.toolCalls(callsEntry))
                        return try stoppedResponse(
                            generating: type,
                            provider: "MLX",
                            transcriptEntries: allEntries,
                            requests: usage
                        )
                    case .invocations(let invocations):
                        if !invocations.isEmpty {
                            allEntries.append(.toolCalls(callsEntry))

                            // Execute each tool and add results to chat
                            for invocation in invocations {
                                allEntries.append(.toolOutput(invocation.output))
                            }
                            pendingChat += toolCallMessages(
                                for: invocations,
                                text: assistantText,
                                reasoning: thinking,
                                reasoningConfig: context.configuration.reasoningConfig
                            )
                            for prompt in try await pendingPrompts(in: session) {
                                allEntries.append(.prompt(prompt))
                                try pendingChat.append(
                                    makeMLXChatMessage(
                                        from: prompt.segments,
                                        role: .user,
                                        readsImages: context.readsImages
                                    )
                                )
                            }

                            // Continue loop to generate with tool results
                            continue
                        }
                    }
                } else if let reasoning {
                    allEntries.append(.reasoning(reasoning))
                }

                // No more tool calls, exit loop
                break
            }

            if type == String.self {
                let text = allTextChunks.joined()
                return LanguageModelSession.Response(
                    content: text as! Content,
                    rawContent: GeneratedContent(text),
                    transcriptEntries: ArraySlice(allEntries),
                    requests: usage
                )
            }

            let (jsonString, structuredUsage) = try await generateStructuredJSON(
                context: context,
                tokenCache: loaded.tokenCache,
                requestContext: requestContext,
                pendingChat: pendingChat,
                prompt: prompt,
                schema: schema,
                options: options,
                includeSchemaInPrompt: includeSchemaInPrompt,
                session: session
            )
            try Task.checkCancellation()
            usage.add(structuredUsage)
            let generatedContent = try GeneratedContent(json: jsonString)
            let content = try type.init(generatedContent)
            return LanguageModelSession.Response(
                content: content,
                rawContent: generatedContent,
                transcriptEntries: ArraySlice(allEntries),
                requests: usage
            )
        }

        public func streamResponse<Content>(
            within session: LanguageModelSession,
            to prompt: Prompt,
            generating type: Content.Type,
            includeSchemaInPrompt: Bool,
            options: GenerationOptions
        ) -> sending LanguageModelSession.ResponseStream<Content> where Content: Generable {
            streamResponse(
                within: session,
                to: prompt,
                generating: type,
                schema: type.generationSchema,
                includeSchemaInPrompt: includeSchemaInPrompt,
                options: options
            )
        }

        public func streamResponse(
            within session: LanguageModelSession,
            to prompt: Prompt,
            schema: GenerationSchema,
            includeSchemaInPrompt: Bool,
            options: GenerationOptions
        ) -> sending LanguageModelSession.ResponseStream<GeneratedContent> {
            streamResponse(
                within: session,
                to: prompt,
                generating: GeneratedContent.self,
                schema: schema,
                includeSchemaInPrompt: includeSchemaInPrompt,
                options: options
            )
        }

        private func streamResponse<Content>(
            within session: LanguageModelSession,
            to prompt: Prompt,
            generating type: Content.Type,
            schema: GenerationSchema,
            includeSchemaInPrompt: Bool,
            options: GenerationOptions
        ) -> sending LanguageModelSession.ResponseStream<Content> where Content: Generable {
            guard type == String.self else {
                return streamStructuredResponse(within: session) {
                    try validatePresencePenalty(options)
                    try Task.checkCancellation()
                    guard Self.acquireGenerationSlot(for: session) else {
                        throw Self.concurrentSessionError()
                    }
                    let didReleaseGenerationSlot = Locked(false)
                    @Sendable func finishGenerationSlot() {
                        didReleaseGenerationSlot.withLock { done in
                            if !done {
                                Self.releaseGenerationSlot(for: session)
                                done = true
                            }
                        }
                    }
                    defer { finishGenerationSlot() }
                    // The consumer of a cancelled stream can start another request
                    // before the model stops.
                    return try await withTaskCancellationHandler {
                        try await self.respondInGenerationSlot(
                            within: session,
                            to: prompt,
                            generating: type,
                            schema: schema,
                            includeSchemaInPrompt: includeSchemaInPrompt,
                            options: options
                        )
                    } onCancel: {
                        finishGenerationSlot()
                    }
                }
            }
            do {
                try validatePresencePenalty(options)
            } catch {
                let stream: AsyncThrowingStream<LanguageModelSession.ResponseStream<Content>.Snapshot, any Error> =
                    .init { continuation in
                        continuation.finish(throwing: error)
                    }
                return LanguageModelSession.ResponseStream(stream: stream)
            }
            guard Self.acquireGenerationSlot(for: session) else {
                let error = Self.concurrentSessionError()
                let stream: AsyncThrowingStream<LanguageModelSession.ResponseStream<Content>.Snapshot, any Error> =
                    .init { continuation in
                        continuation.finish(throwing: error)
                    }
                return LanguageModelSession.ResponseStream(stream: stream)
            }

            let modelId = self.modelId
            let hub = self.hub
            let directory = self.directory
            let gpuMemory = self.gpuMemory
            let memoryManager = self.memoryManager

            let stream: AsyncThrowingStream<LanguageModelSession.ResponseStream<Content>.Snapshot, any Error> = .init {
                continuation in
                let didReleaseGenerationSlot = Locked(false)
                let generationScope = memoryManager.markActive(gpuMemory)

                let task = Task { @Sendable in
                    func finishGenerationSlot() {
                        didReleaseGenerationSlot.withLock { done in
                            if !done {
                                Self.releaseGenerationSlot(for: session)
                                done = true
                            }
                        }
                    }

                    var failure: (any Error)?
                    do {
                        // The stream can end during the wait, and another request can take the session.
                        try await Self.sessionGenerationGate.waitForPrewarm(session: session)

                        // Get cached or load fresh ModelContext
                        let loaded = try await loadContext(modelId: modelId, hub: hub, directory: directory)
                        defer { withExtendedLifetime(loaded) {} }
                        let context = loaded.context

                        // Build chat inside task to avoid Sendable issues
                        let generateParameters = toGenerateParameters(options)
                        let additionalContext = options[custom: MLXLanguageModel.self]?.additionalContextForUserInput
                        let userInputProcessing =
                            options[custom: MLXLanguageModel.self]?.processingForUserInput
                            ?? .init(resize: nil)
                        var pendingChat: [MLXLMCommon.Chat.Message] = []

                        // Accumulators live outside the tool loop so streamed snapshots stay
                        // monotonic across rounds: text never shrinks, entries only grow.
                        var usage = RequestsUsage()
                        var accumulatedText = ""
                        var accumulatedEntries: [Transcript.Entry] = []
                        let toolRounds = session.toolRoundLimit(for: "MLX", options: options)

                        // Yields a snapshot carrying the cumulative text and tool entries so far.
                        func yieldSnapshot() {
                            let raw = GeneratedContent(accumulatedText)
                            let content: Content.PartiallyGenerated = (accumulatedText as! Content)
                                .asPartiallyGenerated()
                            continuation.yield(
                                .init(
                                    content: content,
                                    rawContent: raw,
                                    transcriptEntries: ArraySlice(accumulatedEntries),
                                    requests: usage
                                )
                            )
                        }

                        // Loop until the model stops without pending tool calls (mirrors `respond()`).
                        toolLoop: while true {
                            let requestContext = session.resolvedRequestContext()
                            // MLX has no tool-choice setting.
                            let tools = options.toolsOffered(from: requestContext.tools)
                            let toolSpecs = mlxToolSpecs(for: tools)
                            let chat =
                                try convertTranscriptToMLXChat(
                                    requestContext: requestContext,
                                    fallbackPrompt: prompt.description,
                                    readsImages: context.readsImages
                                ) + pendingChat
                            let userInput = makeUserInput(
                                chat: chat,
                                tools: toolSpecs,
                                processing: userInputProcessing,
                                additionalContext: additionalContext
                            )
                            let lmInput = try await context.processor.prepare(
                                input: context.loadingWebImages(in: userInput, for: session)
                            )
                            // After cancellation, such as while a tool ran,
                            // the session's cache belongs to the next request.
                            try Task.checkCancellation()
                            let resolved = try startGeneration(
                                session: session,
                                lmInput: lmInput,
                                generateParameters: generateParameters,
                                context: context
                            )
                            let mlxStream = resolved.stream

                            let roundStartTextCount = accumulatedText.count
                            var thinking = ""
                            var collectedToolCalls: [MLXLMCommon.ToolCall] = []
                            var rejectedToolCall: MLXLMCommon.RejectedToolCall?

                            for await item in mlxStream {
                                if Task.isCancelled { break }

                                switch item {
                                case .chunk(let text):
                                    accumulatedText += text
                                    yieldSnapshot()
                                case .toolCall(let call):
                                    collectedToolCalls.append(call)
                                case .rejectedToolCall(let rejection):
                                    rejectedToolCall = rejectedToolCall ?? rejection
                                case .reasoning(let text):
                                    thinking += text
                                case .steering:
                                    // Only an MLX chat session emits steering events.
                                    break
                                case .info(let info):
                                    usage.add(
                                        LocalGenerationUsage(
                                            promptTokenCount: lmInput.text.tokens.size,
                                            cachedTokenCount: resolved.cachedTokenCount,
                                            generatedTokenCount: info.generationTokenCount
                                        ).value
                                    )
                                    yieldSnapshot()
                                }
                            }
                            // Leaving the loop at the check above doesn't end the stream,
                            // so generation would go on to its last token.
                            if Task.isCancelled { resolved.task.cancel() }
                            // As in `respond`, generation goes on for a moment after the stream ends.
                            await resolved.task.value
                            // The stream ends early when the task is cancelled,
                            // so the round is incomplete, and the cache may hold part of it.
                            try Task.checkCancellation()
                            if let rejectedToolCall {
                                throw MLXLMCommon.RejectedToolCallError(rejectedToolCall)
                            }

                            storeSessionCache(
                                cache: resolved.cache,
                                fullTokens: resolved.fullTokens,
                                state: resolved.state,
                                generateParameters: generateParameters,
                                session: session
                            )

                            let reasoning = thinking.isEmpty ? nil : Transcript.Reasoning.mlx(thinking)
                            guard !collectedToolCalls.isEmpty else {
                                // The final round's reasoning reaches the last snapshot.
                                if let reasoning {
                                    accumulatedEntries.append(.reasoning(reasoning))
                                    yieldSnapshot()
                                }
                                break
                            }

                            try session.recordToolRound(toolRounds, completed: accumulatedEntries)
                            if let reasoning {
                                accumulatedEntries.append(.reasoning(reasoning))
                                try await session.profileDidProduceEntries(
                                    [.reasoning(reasoning)],
                                    requestContext: requestContext,
                                    currentRoundEntries: accumulatedEntries
                                )
                            }

                            let (callsEntry, resolution) = try await resolveToolCalls(
                                collectedToolCalls,
                                requestContext: requestContext,
                                offeredTools: tools,
                                currentRoundEntries: accumulatedEntries,
                                session: session
                            )
                            switch resolution {
                            case .stop:
                                accumulatedEntries.append(.toolCalls(callsEntry))
                                yieldSnapshot()
                                break toolLoop
                            case .invocations(let invocations):
                                if invocations.isEmpty { break toolLoop }

                                accumulatedEntries.append(.toolCalls(callsEntry))
                                for invocation in invocations {
                                    accumulatedEntries.append(.toolOutput(invocation.output))
                                }
                                pendingChat += toolCallMessages(
                                    for: invocations,
                                    text: String(accumulatedText.dropFirst(roundStartTextCount)),
                                    reasoning: thinking,
                                    reasoningConfig: context.configuration.reasoningConfig
                                )
                                // As the transcript replays a prompt (`makeMLXChatMessage`).
                                for prompt in try await pendingPrompts(in: session) {
                                    accumulatedEntries.append(.prompt(prompt))
                                    try pendingChat.append(
                                        makeMLXChatMessage(
                                            from: prompt.segments,
                                            role: .user,
                                            readsImages: context.readsImages
                                        )
                                    )
                                }
                                yieldSnapshot()
                            }
                        }
                    } catch {
                        failure = error
                    }
                    // The model isn't in use here, even if the consumer has cancelled the stream.
                    memoryManager.markIdle(scope: generationScope)
                    finishGenerationSlot()
                    continuation.finish(throwing: failure)
                }
                continuation.onTermination = { _ in
                    // Cancel before another request can start on the session,
                    // so that the task doesn't store its cache over the request's.
                    // The task ends the memory scope when the model stops.
                    task.cancel()
                    didReleaseGenerationSlot.withLock { done in
                        if !done {
                            Self.releaseGenerationSlot(for: session)
                            done = true
                        }
                    }
                }
            }

            return LanguageModelSession.ResponseStream(stream: stream)
        }

        /// Prewarms the model
        public func prewarm(
            for session: LanguageModelSession,
            promptPrefix: Prompt?
        ) {
            Task {
                await prewarmSessionCache(for: session)
            }
        }

        /// Fills the session cache with the session's instructions, unless the session is busy.
        ///
        /// A request that starts in the meantime waits for this to finish.
        internal func prewarmSessionCache(for session: LanguageModelSession) async {
            let prewarm = Self.sessionGenerationGate.startPrewarm(session: session) {
                await fillSessionCache(for: session)
            }
            await prewarm?.value
        }

        private func fillSessionCache(for session: LanguageModelSession) async {
            let modelId = self.modelId
            let hub = self.hub
            let directory = self.directory

            let generationScope = memoryManager.markActive(gpuMemory)
            defer { memoryManager.markIdle(scope: generationScope) }

            do {
                let loaded = try await loadContext(modelId: modelId, hub: hub, directory: directory)
                defer { withExtendedLifetime(loaded) {} }
                let context = loaded.context
                let requestContext = session.resolvedRequestContext()
                guard let instructions = requestContext.instructions?.description, !instructions.isEmpty else {
                    return
                }

                let toolSpecs = mlxToolSpecs(for: requestContext.tools)

                let params = toGenerateParameters(.init())
                let newCache = try context.model.newCache(parameters: params)
                let userInput = MLXLMCommon.UserInput(
                    chat: [.init(role: .system, content: instructions)],
                    processing: .init(resize: nil),
                    tools: toolSpecs
                )
                let lmInput = try await context.processor.prepare(input: userInput)
                let prepareResult = try context.model.prepare(
                    lmInput,
                    cache: newCache,
                    state: nil,
                    prefill: params.prefill
                )
                // `prepare` can leave the last chunk for the first decoding step;
                // evaluate it so that the cache holds every token.
                var state: MLXLMCommon.LMOutput.State?
                switch prepareResult {
                case .logits(let output):
                    state = output.state
                case .tokens(let remaining):
                    if remaining.tokens.size > 0 {
                        let output = context.model(remaining[text: .newAxis], cache: newCache, state: nil)
                        eval(newCache)
                        state = output.state
                    }
                }
                storeSessionCache(
                    cache: newCache,
                    fullTokens: tokens(from: lmInput),
                    state: state,
                    generateParameters: params,
                    session: session
                )
            } catch {
                // Ignore errors during prewarm
            }
        }
    }

    // MARK: - Options Mapping

    /// Derives MLX sampler parameters from the core ``GenerationOptions/sampling`` (`SamplingMode`),
    /// so `.sampling` acts as a unified sampling surface across backends (the same one Apple
    /// FoundationModels consumes). Returns `nil` for any field the sampling mode doesn't express.
    ///
    /// Precedence at the call sites is custom-block → this (sampling) → existing default, so an
    /// explicit `CustomGenerationOptions` value always wins. The `SamplingMode` seed is forwarded
    /// to `MLXLMCommon.GenerateParameters` for reproducible sampling.
    func samplingDerivedParameters(
        from options: GenerationOptions
    ) -> (topP: Float?, topK: Int?, greedyTemperature: Float?, seed: UInt64?) {
        switch options.sampling?.mode {
        case .greedy:
            // Greedy = argmax; MLX realizes this with temperature 0.
            return (topP: nil, topK: nil, greedyTemperature: 0, seed: nil)
        case .topK(let k, let seed):
            return (topP: nil, topK: k, greedyTemperature: nil, seed: seed)
        case .nucleus(let threshold, let seed):
            return (topP: Float(threshold), topK: nil, greedyTemperature: nil, seed: seed)
        case nil:
            return (topP: nil, topK: nil, greedyTemperature: nil, seed: nil)
        }
    }

    /// Throws if the presence penalty is active
    /// and MLX can't make a token window of the requested size.
    ///
    /// MLX makes a window only for a nonzero penalty and a positive size,
    /// and converts the size to `Int32`, which stops the process if the size is larger.
    /// Both ``toGenerateParameters(_:)`` and ``toStructuredGenerateParameters(_:)``
    /// pass the same presence values, so one check covers both.
    func validatePresencePenalty(_ options: GenerationOptions) throws {
        guard let custom = options[custom: MLXLanguageModel.self],
            let penalty = custom.presencePenalty, penalty != 0,
            let size = custom.presenceContextSize, size > Int(Int32.max)
        else { return }
        throw MLXPresenceContextSizeError()
    }

    func toGenerateParameters(_ options: GenerationOptions) -> MLXLMCommon.GenerateParameters {
        let custom = options[custom: MLXLanguageModel.self]
        let derived = samplingDerivedParameters(from: options)
        return MLXLMCommon.GenerateParameters(
            maxTokens: options.maximumResponseTokens,
            maxKVSize: custom?.kvCache.maxSize,
            kvBits: custom?.kvCache.bits,
            kvGroupSize: custom?.kvCache.groupSize ?? 64,
            quantizedKVStart: custom?.kvCache.quantizedStart ?? 0,
            temperature: Float(derived.greedyTemperature.map(Double.init) ?? options.temperature ?? 0.6),
            topP: custom?.topP ?? derived.topP ?? 1.0,
            topK: custom?.topK ?? derived.topK ?? 0,
            minP: custom?.minP ?? 0.0,
            repetitionPenalty: custom?.repetitionPenalty,
            repetitionContextSize: custom?.repetitionContextSize ?? 20,
            presencePenalty: custom?.presencePenalty,
            presenceContextSize: custom?.presenceContextSize ?? 20,
            seed: derived.seed
        )
    }

    /// Builds MLX parameters tuned for structured generation.
    func toStructuredGenerateParameters(_ options: GenerationOptions) -> MLXLMCommon.GenerateParameters {
        let custom = options[custom: MLXLanguageModel.self]
        let derived = samplingDerivedParameters(from: options)
        return MLXLMCommon.GenerateParameters(
            maxTokens: options.maximumResponseTokens,
            maxKVSize: custom?.kvCache.maxSize,
            kvBits: custom?.kvCache.bits,
            kvGroupSize: custom?.kvCache.groupSize ?? 64,
            quantizedKVStart: custom?.kvCache.quantizedStart ?? 0,
            temperature: Float(derived.greedyTemperature.map(Double.init) ?? options.temperature ?? 0.2),
            topP: custom?.topP ?? derived.topP ?? 0.95,
            topK: custom?.topK ?? derived.topK ?? 0,
            minP: custom?.minP ?? 0.0,
            repetitionPenalty: custom?.repetitionPenalty ?? 1.1,
            repetitionContextSize: custom?.repetitionContextSize ?? 64,
            presencePenalty: custom?.presencePenalty,
            presenceContextSize: custom?.presenceContextSize ?? 20,
            seed: derived.seed
        )
    }

    // MARK: - Transcript Conversion

    func convertTranscriptToMLXChat(
        requestContext: LanguageModelSession.RequestContext,
        fallbackPrompt: String,
        readsImages: Bool
    ) throws -> [MLXLMCommon.Chat.Message] {
        var chat: [MLXLMCommon.Chat.Message] = []

        // Check if instructions are already in transcript
        let hasInstructionsInTranscript = requestContext.transcript.contains {
            if case .instructions = $0 { return true }
            return false
        }

        // Add instructions from session if present and not in transcript
        if !hasInstructionsInTranscript,
            let instructions = requestContext.instructions?.description,
            !instructions.isEmpty
        {
            chat.append(.init(role: .system, content: instructions))
        }

        // Convert each transcript entry. A tool call is sent with its result,
        // so calls wait here until their outputs arrive.
        var pendingCalls: [String: Transcript.ToolCall] = [:]
        for entry in requestContext.transcript {
            switch entry {
            case .instructions(let instr):
                try chat.append(makeMLXChatMessage(from: instr.segments, role: .system, readsImages: readsImages))

            case .prompt(let prompt):
                try chat.append(makeMLXChatMessage(from: prompt.segments, role: .user, readsImages: readsImages))

            case .reasoning:
                // Keep display history in the transcript without sending unsupported replay state.
                continue
            case .response(let response):
                let content = response.segments.map { extractText(from: $0) }.joined(separator: "\n")
                chat.append(.assistant(content))

            case .toolCalls(let toolCalls):
                for call in toolCalls {
                    pendingCalls[call.id] = call
                }

            case .toolOutput(let toolOutput):
                if let call = pendingCalls.removeValue(forKey: toolOutput.id) {
                    chat += toolCallMessages(for: [ToolInvocationResult(call: call, output: toolOutput)])
                } else {
                    chat.append(.tool(toolOutputToJSON(toolOutput), id: toolOutput.id, name: toolOutput.toolName))
                }
            }
        }

        // If no user message in transcript, add fallback prompt
        let hasUserMessage = chat.contains { $0.role == .user }
        if !hasUserMessage {
            chat.append(.init(role: .user, content: fallbackPrompt))
        }

        return chat
    }

    private func extractText(from segment: Transcript.Segment) -> String {
        switch segment {
        case .text(let text):
            return text.content
        case .structure(let structured):
            return structured.content.jsonString
        case .image:
            return ""
        }
    }

    /// The error for data that can't be read as an image.
    private struct UnreadableImageError: LocalizedError {
        let mimeType: String
        let byteCount: Int

        var errorDescription: String? {
            "Unable to read \(byteCount) bytes of data with the type \(mimeType) as an image."
        }
    }

    /// Throws if the model reads images and the data of one can't be read as an image,
    /// because the model would answer without it.
    ///
    /// Data that lost only its pixels can still be read, as an image that is black or gray.
    private func makeMLXChatMessage(
        from segments: [Transcript.Segment],
        role: MLXLMCommon.Chat.Message.Role,
        readsImages: Bool
    ) throws -> MLXLMCommon.Chat.Message {
        var textParts: [String] = []
        var images: [MLXLMCommon.UserInput.Image] = []

        for segment in segments {
            switch segment {
            case .image(let imageSegment):
                switch imageSegment.attachment.source {
                case .url(let url):
                    images.append(.url(url))
                case .data(let data, let mimeType):
                    guard let image = decodeImage(data) else {
                        guard readsImages else { continue }
                        throw UnreadableImageError(mimeType: mimeType, byteCount: data.count)
                    }
                    images.append(.ciImage(image))
                }
            default:
                let text = extractText(from: segment)
                if !text.isEmpty {
                    textParts.append(text)
                }
            }
        }

        let content = textParts.joined(separator: "\n")
        return MLXLMCommon.Chat.Message(role: role, content: content, images: images)
    }

    private func decodeImage(_ data: Data) -> CIImage? {
        #if canImport(UIKit)
            return CIImage(data: data, options: uprightImageOptions)
        #elseif canImport(AppKit)
            // AppKit turns the image upright itself.
            // It also reads PDF, which Core Image doesn't.
            return AppKit.NSImage(data: data)?
                .cgImage(forProposedRect: nil, context: nil, hints: nil)
                .map { CIImage(cgImage: $0) }
        #endif
    }

    // MARK: - Tool Conversion

    private func convertToolToMLXSpec(_ tool: any Tool) -> ToolSpec {
        // Convert AnyLanguageModel's GenerationSchema to JSON-compatible dictionary
        let parametersDict: [String: any Sendable]
        do {
            let resolvedSchema = tool.parameters.withResolvedRoot() ?? tool.parameters
            let encoder = JSONEncoder()
            let data = try encoder.encode(resolvedSchema)
            if let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] {
                // Inline nested `$ref`s (so nested objects keep their real type)
                // before coercing any residual typeless/array types the chat
                // template cannot render.
                let inlined = resolveToolSchemaRefs(json)
                parametersDict = try convertToSendableJSONObject(normalizeToolSchemaTypes(inlined))
            } else {
                parametersDict = makeEmptyJSONSchemaObject()
            }
        } catch {
            parametersDict = makeEmptyJSONSchemaObject()
        }

        let functionSpec: [String: any Sendable] = [
            "name": tool.name,
            "description": tool.description,
            "parameters": parametersDict,
        ]

        let toolSpec: ToolSpec = [
            "type": "function",
            "function": functionSpec,
        ]

        return toolSpec
    }

    private func makeEmptyJSONSchemaObject() -> [String: any Sendable] {
        [
            "type": "object",
            "properties": [String: any Sendable](),
            "required": [String](),
        ]
    }

    private func convertToSendableJSONObject(_ object: [String: Any]) throws -> [String: any Sendable] {
        var converted: [String: any Sendable] = [:]
        converted.reserveCapacity(object.count)

        for (key, value) in object {
            converted[key] = try convertToSendableJSONValue(value)
        }
        return converted
    }

    private func convertToSendableJSONValue(_ value: Any) throws -> any Sendable {
        if value is NSNull { return MLXLMCommon.JSONValue.null }
        if let stringValue = value as? String { return stringValue }
        if let boolValue = value as? Bool { return boolValue }
        if let intValue = value as? Int { return intValue }
        if let doubleValue = value as? Double { return doubleValue }
        if let numberValue = value as? NSNumber {
            return numberValue.doubleValue
        }
        if let arrayValue = value as? [Any] {
            return try arrayValue.map { try convertToSendableJSONValue($0) }
        }
        if let dictionaryValue = value as? [String: Any] {
            return try convertToSendableJSONObject(dictionaryValue)
        }

        throw MLXLanguageModelError.unsupportedJSONValueType
    }

    // MARK: - Tool Invocation Handling

    private struct ToolInvocationResult {
        let call: Transcript.ToolCall
        let output: Transcript.ToolOutput
    }

    private enum ToolResolutionOutcome {
        case stop(calls: [Transcript.ToolCall])
        case invocations([ToolInvocationResult])
    }

    private func makeTranscriptToolCalls(
        from toolCalls: [MLXLMCommon.ToolCall]
    ) throws -> [Transcript.ToolCall] {
        var transcriptCalls: [Transcript.ToolCall] = []
        transcriptCalls.reserveCapacity(toolCalls.count)
        for call in toolCalls {
            let args = try toGeneratedContent(call.function.arguments)
            // mlx-swift-lm formats the ID for the model's tool-call syntax, which some chat templates check.
            let callID = call.id ?? UUID().uuidString
            transcriptCalls.append(
                Transcript.ToolCall(
                    id: callID,
                    toolName: call.function.name,
                    arguments: args
                )
            )
        }
        return transcriptCalls
    }

    /// Resolves a round of tool calls.
    ///
    /// The returned entry is the one that callbacks and tools saw,
    /// so the caller records it rather than a new entry with a different ID.
    private func resolveToolCalls(
        _ toolCalls: [MLXLMCommon.ToolCall],
        requestContext: LanguageModelSession.RequestContext,
        offeredTools: [any Tool],
        currentRoundEntries: [Transcript.Entry],
        session: LanguageModelSession
    ) async throws -> (calls: Transcript.ToolCalls, outcome: ToolResolutionOutcome) {
        let transcriptCalls = try makeTranscriptToolCalls(from: toolCalls)
        let callsEntry = Transcript.ToolCalls(transcriptCalls)
        let entries = currentRoundEntries + [.toolCalls(callsEntry)]
        switch try await session.resolveProfileToolCalls(
            transcriptCalls,
            requestContext: requestContext,
            currentRoundEntries: entries,
            offeredTools: offeredTools
        ) {
        case .stop(let calls):
            return (callsEntry, .stop(calls: calls))
        case .invocations(let invocations):
            return (
                callsEntry, .invocations(invocations.map { ToolInvocationResult(call: $0.call, output: $0.output) })
            )
        }
    }

    private func toGeneratedContent(_ args: [String: MLXLMCommon.JSONValue]) throws -> GeneratedContent {
        let data = try JSONEncoder().encode(args)
        let json = String(data: data, encoding: .utf8) ?? "{}"
        return try GeneratedContent(json: json)
    }

    private func toolOutputToJSON(_ output: Transcript.ToolOutput) -> String {
        // Extract text content from segments
        var textParts: [String] = []
        for segment in output.segments {
            switch segment {
            case .text(let textSegment):
                textParts.append(textSegment.content)
            case .structure(let structuredSegment):
                // structured content already has jsonString property
                textParts.append(structuredSegment.content.jsonString)
            case .image:
                // MLX tool output is text,
                // so an image becomes a placeholder at its position.
                textParts.append("<image>")
            }
        }
        return textParts.joined(separator: "\n")
    }

    /// The messages that send a round of tool calls back to the model:
    /// for each call, the assistant message that made it, then its result.
    /// The round's text goes with the first call.
    ///
    /// The round's reasoning goes before that text, between the model's reasoning delimiters,
    /// because `Chat.Message` can't carry it apart from the content,
    /// and chat templates like Qwen3's read a thought from the text before the end delimiter.
    ///
    /// Each call gets its own assistant message,
    /// because some chat templates, like Llama 3's,
    /// reject a message with more than one tool call.
    private func toolCallMessages(
        for invocations: [ToolInvocationResult],
        text: String = "",
        reasoning: String = "",
        reasoningConfig: ReasoningConfig? = nil
    ) -> [MLXLMCommon.Chat.Message] {
        var content = text
        // A labeled channel, like Gemma 4's, needs a label after its start delimiter,
        // and Gemma 4's template doesn't read a thought from the content.
        // Muse Glimmer's start delimiter is the end of an Onyx frame's header,
        // which can't go inside the frame that holds the content.
        if !reasoning.isEmpty, let reasoningConfig, reasoningConfig.channel == nil,
            reasoningConfig.startDelimiter != OnyxReasoningProtocol.frames.startDelimiter
        {
            content = reasoningConfig.startDelimiter + reasoning + reasoningConfig.endDelimiter + text
        }
        return invocations.enumerated().flatMap { index, invocation -> [MLXLMCommon.Chat.Message] in
            let call = invocation.call
            let arguments = try? JSONDecoder().decode(
                [String: MLXLMCommon.JSONValue].self,
                from: Data(call.arguments.jsonString.utf8)
            )
            let toolCall = MLXLMCommon.ToolCall(
                function: .init(name: call.toolName, arguments: arguments ?? [:]),
                id: call.id
            )
            return [
                .assistant(index == 0 ? content : "", toolCalls: [toolCall]),
                .tool(toolOutputToJSON(invocation.output), id: call.id, name: call.toolName),
            ]
        }
    }
    // MARK: - Structured JSON Generation

    /// Errors that can occur when using MLXLanguageModel.
    ///
    /// - Note: This API is exclusive to AnyLanguageModel
    ///   and using it means your code is no longer drop-in compatible
    ///   with the Foundation Models framework.
    public enum MLXLanguageModelError: Error, LocalizedError {
        case invalidVocabSize
        case unsupportedJSONValueType

        public var errorDescription: String? {
            switch self {
            case .invalidVocabSize:
                return "Invalid vocabulary size for model output"
            case .unsupportedJSONValueType:
                return "Unsupported JSON value type for schema conversion"
            }
        }
    }

    /// The presence penalty is active, and its context size is larger than MLX supports (`Int32.max`).
    ///
    /// This isn't a case of ``MLXLanguageModelError``,
    /// because a new case would stop an exhaustive switch over that enumeration from compiling.
    struct MLXPresenceContextSizeError: LocalizedError {
        var errorDescription: String? {
            "Presence context size is larger than MLX supports (\(Int32.max) tokens)"
        }
    }

    private func generateStructuredJSON(
        context: ModelContext,
        tokenCache: StructuredGenerationTokenCache,
        requestContext: LanguageModelSession.RequestContext,
        pendingChat: [MLXLMCommon.Chat.Message],
        prompt: Prompt,
        schema: GenerationSchema,
        options: GenerationOptions,
        includeSchemaInPrompt: Bool,
        session: LanguageModelSession
    ) async throws -> (String, LanguageModelSession.Usage) {
        let maxTokens = options.maximumResponseTokens ?? 512
        let generateParameters = toStructuredGenerateParameters(options)

        let baseChat =
            try convertTranscriptToMLXChat(
                requestContext: requestContext,
                fallbackPrompt: prompt.description,
                readsImages: context.readsImages
            ) + pendingChat
        let schemaPrompt = includeSchemaInPrompt ? schema.schemaPrompt() : nil
        let chat = normalizeChatForStructuredGeneration(baseChat, schemaPrompt: schemaPrompt)

        // The generator starts with the JSON, so a model such as Qwen3 can't write its thought first.
        // Its chat template writes an empty thought instead when this variable is false.
        // A template that doesn't read the variable ignores it.
        var additionalContext: [String: any Sendable] = ["enable_thinking": false]
        if let custom = options[custom: MLXLanguageModel.self]?.additionalContextForUserInput {
            additionalContext.merge(custom) { _, appValue in appValue }
        }
        let userInputProcessing =
            options[custom: MLXLanguageModel.self]?.processingForUserInput
            ?? .init(resize: nil)

        let userInput = MLXLMCommon.UserInput(
            chat: chat,
            processing: userInputProcessing,
            tools: nil,
            additionalContext: additionalContext,
        )
        let lmInput = try await context.processor.prepare(input: context.loadingWebImages(in: userInput, for: session))

        let backend = try MLXTokenBackend(
            context: context,
            input: lmInput,
            parameters: generateParameters,
            maximumTokens: maxTokens,
            endTokens: []
        )

        var generator = try ConstrainedJSONGenerator(backend: backend, schema: schema, tokenCache: tokenCache)
        let json = try await generator.generate()
        // Ensure pending MLX operations complete before returning JSON.
        // This synchronization can be a performance cost if called frequently.
        Stream.gpu.synchronize()
        return (
            json,
            LocalGenerationUsage(
                promptTokenCount: lmInput.text.tokens.size,
                generatedTokenCount: generator.generatedTokenCount
            ).value
        )
    }

    /// Merges system prompts into the first user message, and the schema into the last one,
    /// because a model overlooks a schema in an earlier request than the one that it answers.
    /// Consecutive messages with the same role are merged to reduce prompt tokens.
    func normalizeChatForStructuredGeneration(
        _ chat: [MLXLMCommon.Chat.Message],
        schemaPrompt: String?
    ) -> [MLXLMCommon.Chat.Message] {
        guard let schemaPrompt, !schemaPrompt.isEmpty else {
            return chat
        }

        var systemMessageParts: [String] = []
        var messages: [MLXLMCommon.Chat.Message] = []
        messages.reserveCapacity(chat.count)

        for message in chat {
            if message.role == .system {
                systemMessageParts.append(message.content)
                continue
            }

            if let last = messages.last, last.role == message.role {
                let merged = MLXLMCommon.Chat.Message(
                    role: last.role,
                    content: "\(last.content)\n\(message.content)",
                    images: last.images + message.images,
                    videos: last.videos + message.videos,
                    audios: last.audios + message.audios
                )
                messages.removeLast()
                messages.append(merged)
            } else {
                messages.append(message)
            }
        }

        let systemPrefix =
            systemMessageParts
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
            .joined(separator: "\n\n")

        func prepend(_ text: String, toUserMessageAt index: Int?) {
            if let index {
                messages[index].content = "\(text)\n\n\(messages[index].content)"
            } else {
                messages.insert(.init(role: .user, content: text), at: 0)
            }
        }
        if !systemPrefix.isEmpty {
            prepend(systemPrefix, toUserMessageAt: messages.firstIndex { $0.role == .user })
        }
        prepend(
            schemaPrompt.trimmingCharacters(in: .whitespacesAndNewlines),
            toUserMessageAt: messages.lastIndex { $0.role == .user }
        )
        return messages
    }

    private struct MLXTokenBackend: TokenBackend {
        let model: any MLXLMCommon.LanguageModel
        let tokenizer: any MLXLMCommon.Tokenizer
        var state: MLXLMCommon.LMOutput.State?
        var cache: [MLXLMCommon.KVCache]
        var processor: MLXLMCommon.LogitProcessor?
        let sampler: MLXLMCommon.LogitSampler
        let tokensExcludedFromRepetitionPenalty: Set<Int>
        let endTokens: Set<Int>
        let turnEndTokens: Set<Int>

        var currentLogits: MLXArray
        let vocabSize: Int
        let eosToken: Int
        var remainingTokens: Int
        let totalTokenBudget: Int

        init(
            context: ModelContext,
            input: MLXLMCommon.LMInput,
            parameters: MLXLMCommon.GenerateParameters,
            maximumTokens: Int,
            endTokens: Set<Int>? = nil
        ) throws {
            self.model = context.model
            self.tokenizer = context.tokenizer
            self.state = nil
            self.cache = try context.model.newCache(parameters: parameters)
            self.processor = parameters.processor()
            self.sampler = parameters.sampler()
            self.remainingTokens = maximumTokens
            self.totalTokenBudget = maximumTokens
            guard let eosTokenId = context.tokenizer.eosTokenId else {
                throw MLXLanguageModelError.invalidVocabSize
            }
            self.eosToken = eosTokenId
            self.turnEndTokens = Self.buildEndTokens(
                eosTokenId: eosTokenId,
                tokenizer: context.tokenizer,
                configuration: context.configuration
            )
            self.endTokens = endTokens ?? turnEndTokens

            self.tokensExcludedFromRepetitionPenalty = Self.buildTokensExcludedFromRepetitionPenalty(
                tokenizer: context.tokenizer
            )

            processor?.prompt(input.text.tokens)

            let prepareResult = try context.model.prepare(
                input,
                cache: cache,
                state: nil,
                prefill: parameters.prefill
            )

            let output: MLXLMCommon.LMOutput
            switch prepareResult {
            case .tokens(let tokensToProcess):
                output = context.model(
                    tokensToProcess[text: .newAxis],
                    cache: cache,
                    state: state
                )
            case .logits(let logitsOutput):
                output = logitsOutput
            }

            self.state = output.state
            self.currentLogits = output.logits

            guard output.logits.shape.count >= 1 else {
                throw MLXLanguageModelError.invalidVocabSize
            }
            self.vocabSize = output.logits.shape.last ?? 0
            guard self.vocabSize > 0 else {
                throw MLXLanguageModelError.invalidVocabSize
            }
        }

        private static func buildEndTokens(
            eosTokenId: Int,
            tokenizer: any MLXLMCommon.Tokenizer,
            configuration: ModelConfiguration
        ) -> Set<Int> {
            // A chat model can name the token that ends its turns only in its configuration, like Gemma.
            var tokens = configuration.eosTokenIds.union([eosTokenId])

            // If the tokenizer declares an EOS token string, prefer treating its ID as an end token too.
            // Some chat models use a string EOS marker (e.g. "<end_of_turn>") whose ID may differ from eosTokenId.
            if let eosString = tokenizer.eosToken, let eosStringId = tokenizer.convertTokenToId(eosString) {
                tokens.insert(eosStringId)
            }

            for tokenString in configuration.extraEOSTokens {
                if let id = tokenizer.convertTokenToId(tokenString) {
                    tokens.insert(id)
                }
            }
            return tokens
        }

        func isSpecialToken(_ token: Int) -> Bool {
            // Use swift-transformers' own special token registry (skipSpecialTokens) instead of guessing.
            let raw = tokenizer.decode(tokenIds: [token], skipSpecialTokens: false)
            guard !raw.isEmpty else { return false }
            let filtered = tokenizer.decode(tokenIds: [token], skipSpecialTokens: true)
            return filtered.isEmpty
        }

        func isByteToken(_ token: Int) -> Bool {
            tokenizer.convertIdToToken(token).map(Self.isBytePiece) ?? false
        }

        private static func buildTokensExcludedFromRepetitionPenalty(tokenizer: any MLXLMCommon.Tokenizer) -> Set<Int> {
            let excludedTexts = ["{", "}", "[", "]", ",", ":", "\""]
            var excluded = Set<Int>()
            excluded.reserveCapacity(excludedTexts.count * 2)

            for text in excludedTexts {
                let tokens = tokenizer.encode(text: text, addSpecialTokens: false)
                for token in tokens {
                    excluded.insert(token)
                }
            }

            return excluded
        }

        func tokenize(_ text: String) throws -> [Int] {
            tokenizer.encode(text: text, addSpecialTokens: false)
        }

        func tokenText(_ token: Int) -> String? {
            let decoded = tokenizer.decode(tokenIds: [token], skipSpecialTokens: false)
            return Self.tokenText(decoded: decoded, piece: tokenizer.convertIdToToken(token))
        }

        func text(of tokens: [Int], after previous: Int) -> String {
            text(of: tokens, after: previous) { tokenizer.decode(tokenIds: $0, skipSpecialTokens: false) }
        }

        mutating func decode(_ token: Int) async throws {
            try Task.checkCancellation()
            let inputText = MLXLMCommon.LMInput.Text(tokens: MLXArray([Int32(token)]))
            let output = model(
                inputText[text: .newAxis],
                cache: cache.isEmpty ? nil : cache,
                state: state
            )
            state = output.state
            currentLogits = output.logits
            remainingTokens -= 1

            if !tokensExcludedFromRepetitionPenalty.contains(token) {
                let tokenArray = MLXArray(Int32(token))
                processor?.didSample(token: tokenArray)
            }
        }

        mutating func sample(from allowedTokens: Set<Int>) async throws -> Int {
            guard !allowedTokens.isEmpty else {
                throw ConstrainedGenerationError.tokenizationFailed
            }

            var logits = currentLogits[0..., -1, 0...]
            logits = processor?.process(logits: logits) ?? logits
            if logits.dtype == .bfloat16 {
                logits = logits.asType(.float32)
            }

            let allowedIndices = MLXArray(allowedTokens.map { UInt32($0) })
            let maskedLogits = full(logits.shape, values: -Float.infinity)
            maskedLogits[0..., allowedIndices] = logits[0..., allowedIndices]

            let sampledToken = sampler.sample(logits: maskedLogits)
            return sampledToken.item(Int.self)
        }
    }
    private extension Transcript.Reasoning {
        /// The model's reasoning, as it streamed, with its delimiters already removed.
        static func mlx(_ thinking: String) -> Self {
            .init(origin: .mlx, segments: [.text(.init(content: thinking))])
        }
    }

    extension AnyLanguageModel.JSONValue {
        /// Recursively converts a `JSONValue` to its primitive Swift equivalent.
        func toSendable() -> any Sendable {
            switch self {
            case .string(let s): return s
            case .int(let i): return i
            case .double(let d): return d
            case .bool(let b): return b
            case .null: return NSNull()
            case .array(let arr): return arr.map { $0.toSendable() }
            case .object(let obj): return obj.mapValues { $0.toSendable() }
            }
        }
    }
#endif  // MLX
