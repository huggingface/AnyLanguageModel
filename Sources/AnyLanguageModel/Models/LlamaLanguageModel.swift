import Foundation
#if Llama
    import JSONSchema
    import LlamaSwift

    /// The state that llama.cpp keeps for the whole process.
    enum LlamaRuntime {
        /// The minimum level of the messages that the log callback writes,
        /// which ``LlamaLanguageModel/logLevel`` changes.
        ///
        /// A C callback can't capture Swift context,
        /// so the callback reads this value.
        static let logLevel = Locked(LlamaLanguageModel.LogLevel.warn)

        /// A llama.cpp logger that the log callback serves.
        ///
        /// Each logger passes its own value as the callback's user data,
        /// so that a continuation follows a message from the same logger.
        enum Logger: Int, CaseIterable {
            /// The logger of llama.cpp and ggml.
            case llama = 1
            /// The logger of the multimodal projector.
            case projector = 2

            /// The user data that this logger passes to the callback.
            var userData: UnsafeMutableRawPointer? {
                UnsafeMutableRawPointer(bitPattern: rawValue)
            }

            /// The logger that passed `userData`.
            init(userData: UnsafeMutableRawPointer?) {
                self = Logger(rawValue: Int(bitPattern: userData)) ?? .llama
            }

            /// The bit for this logger in a thread's continuation state.
            fileprivate var bit: Int { 1 << rawValue }
        }

        /// The key of a thread-local value with one bit for each logger,
        /// set if the callback wrote that logger's last message on the thread
        /// that wasn't a continuation.
        ///
        /// llama.cpp writes a message and its continuations from one thread,
        /// and messages from other threads and the other logger
        /// can come in between.
        private static let continuationKey: pthread_key_t = {
            var key = pthread_key_t()
            precondition(pthread_key_create(&key, nil) == 0, "Failed to create a thread-local key.")
            return key
        }()

        /// Returns whether the callback writes a message,
        /// and records the decision for the message's continuations
        /// on the current thread.
        ///
        /// A continuation has no level of its own,
        /// so it follows the decision for the last message
        /// from the same logger on the same thread,
        /// even if the level changed after that message.
        /// At ``LlamaLanguageModel/LogLevel/none``, no message is written.
        static func shouldWrite(
            level: ggml_log_level,
            logger: Logger,
            minimum: LlamaLanguageModel.LogLevel
        ) -> Bool {
            var state = Int(bitPattern: pthread_getspecific(continuationKey))
            let writes: Bool
            if level == GGML_LOG_LEVEL_CONT {
                writes = state & logger.bit != 0
            } else {
                writes = minimum != .none && level.rawValue >= minimum.ggmlLevel.rawValue
                state = writes ? state | logger.bit : state & ~logger.bit
                pthread_setspecific(continuationKey, UnsafeRawPointer(bitPattern: state))
            }
            return writes && minimum != .none
        }

        /// Installs the log callback and initializes the llama.cpp backend, once.
        ///
        /// This is the only place that sets a llama.cpp logger.
        /// `llama.h` says that the logger state is global
        /// and that its functions aren't thread-safe,
        /// and llama.cpp reads the callback on every message
        /// without synchronization.
        /// So the callback is installed before any other llama.cpp call
        /// and never replaced.
        /// The projector has its own logger,
        /// so the callback is installed there too.
        static let initialized: Void = {
            llama_log_set(llamaLogCallback, Logger.llama.userData)
            mtmd_helper_log_set(llamaLogCallback, Logger.projector.userData)
            llama_backend_init()
        }()
    }

    /// Writes llama.cpp messages at or above ``LlamaLanguageModel/logLevel`` to standard error.
    ///
    /// Besides the write, each message costs one lock and unlock to read the level,
    /// and one or two reads or writes of a thread-local value.
    private func llamaLogCallback(
        level: ggml_log_level,
        text: UnsafePointer<CChar>?,
        userData: UnsafeMutableRawPointer?
    ) {
        #if DEBUG
            LlamaTestHooks.onLog.withLock { $0 }?()
        #endif
        let minimum = LlamaRuntime.logLevel.withLock { $0 }
        let logger = LlamaRuntime.Logger(userData: userData)
        guard LlamaRuntime.shouldWrite(level: level, logger: logger, minimum: minimum), let text else {
            return
        }
        fputs(String(cString: text), stderr)
    }

    /// A language model that runs llama.cpp models locally.
    ///
    /// Use this model to generate text using GGUF models running directly with llama.cpp.
    /// Load a model from a file path, or from the Hugging Face Hub
    /// with the same model ID syntax as llama.cpp's `-hf` option:
    ///
    /// ```swift
    /// let model = LlamaLanguageModel(modelPath: "/path/to/model.gguf")
    /// let hubModel = LlamaLanguageModel(modelId: "ggml-org/gemma-3-4b-it-GGUF:Q4_K_M")
    /// ```
    ///
    /// llama.cpp takes a 32-bit sampling seed.
    /// The model keeps the low 32 bits of the seed
    /// in ``GenerationOptions/SamplingMode/random(top:seed:)``
    /// and ``GenerationOptions/SamplingMode/random(probabilityThreshold:seed:)``,
    /// so a seed above `UInt32.max` doesn't cause an error.
    ///
    /// llama.cpp's Metal backend stops a process with an assertion
    /// if the process exits while a model has layers on the GPU.
    /// So the model registers an exit handler when a load ends,
    /// which stops new loads and generations,
    /// waits up to three seconds for running work,
    /// and then frees every loaded model.
    /// After the handler starts, requests throw
    /// ``LanguageModelSession/GenerationError/assetsUnavailable(_:)``.
    /// The handler can't help in these cases:
    ///
    /// - An exit during the first load.
    /// - An exit from inside a load, a generation, or the release of a model,
    ///   such as from a llama.cpp callback.
    ///   An exit from a llama.cpp callback on a thread
    ///   that runs no task and neither loads nor releases a model,
    ///   such as a thread that llama.cpp or another library owns,
    ///   makes the handler wait the full three seconds and then free nothing.
    /// - Work that is still running after three seconds.
    /// - An exit that runs no exit handlers, such as `_exit` or a crash.
    ///
    /// If freeing the models takes more than ten seconds,
    /// the handler aborts the process, so that the exit can't hang.
    /// A crash report shows `abortAfterExitCleanupTimeout()` in its backtrace,
    /// which first tries to write one line to standard error.
    /// If the cleanup ends just after the limit,
    /// the cleanup's thread can abort first, without the line,
    /// and the backtrace shows `abortAfterLateExitCleanup()`.
    ///
    /// No method unloads a model that something still references.
    /// To be certain that no model is loaded when the process exits,
    /// wait until every request returns and every response stream ends,
    /// start no new requests,
    /// and then release every reference to the model, including its sessions.
    /// A response stream's generation can keep the model for a short time
    /// after the stream ends, until the generation stops at its next token.
    /// A `prewarm` keeps the model until its download and load end,
    /// and you can't wait for it directly.
    /// A request that you await after a `prewarm` waits for that load,
    /// but the `prewarm` can keep the model for a short time after the request returns.
    ///
    /// To be certain that the assertion can't happen,
    /// set the environment variable `GGML_METAL_NO_RESIDENCY` to any value
    /// before the first model loads,
    /// in the process's environment or with `setenv` before the first request or `prewarm`,
    /// because the model starts the llama.cpp backend at the first load.
    /// llama.cpp's Metal backend then doesn't use residency sets,
    /// so a process exits normally even with a model loaded on the GPU.
    /// The cost is that the system can reclaim a model's GPU memory
    /// while the GPU is idle, and the next request waits for it again.
    /// This package doesn't set the variable.
    public final class LlamaLanguageModel: LanguageModel, @unchecked Sendable {
        /// The reason the model is unavailable.
        /// This model is always available.
        public typealias UnavailableReason = Never

        /// The verbosity level for llama.cpp logging.
        public enum LogLevel: Int, Hashable, Comparable, Sendable, CaseIterable {
            /// No logging output.
            case none = 0
            /// Debug messages and above (most verbose).
            case debug = 1
            /// Info messages and above.
            case info = 2
            /// Warning messages and above (default).
            case warn = 3
            /// Only error messages.
            case error = 4

            /// Maps to the corresponding ggml log level.
            var ggmlLevel: ggml_log_level {
                switch self {
                case .none: return GGML_LOG_LEVEL_NONE
                case .debug: return GGML_LOG_LEVEL_DEBUG
                case .info: return GGML_LOG_LEVEL_INFO
                case .warn: return GGML_LOG_LEVEL_WARN
                case .error: return GGML_LOG_LEVEL_ERROR
                }
            }

            public static func < (lhs: LogLevel, rhs: LogLevel) -> Bool {
                lhs.rawValue < rhs.rawValue
            }
        }

        /// Custom generation options specific to llama.cpp.
        ///
        /// Reached through `GenerationOptions[custom: LlamaLanguageModel.self]`,
        /// an AnyLanguageModel extension.
        ///
        /// Use this type to pass llama.cpp-specific sampling parameters that are
        /// not part of the standard ``GenerationOptions``.
        ///
        /// ```swift
        /// var options = GenerationOptions(temperature: 0.8)
        /// options[custom: LlamaLanguageModel.self] = .init(
        ///     repeatPenalty: 1.2,
        ///     repeatLastN: 128,
        ///     frequencyPenalty: 0.1,
        ///     presencePenalty: 0.1,
        ///     mirostat: .v2(tau: 5.0, eta: 0.1)
        /// )
        /// ```
        public struct CustomGenerationOptions: AnyLanguageModel.CustomGenerationOptions, Codable {
            /// Context size to allocate for the model.
            public var contextSize: UInt32?

            /// Batch size to use when evaluating tokens.
            public var batchSize: UInt32?

            /// Number of threads to use for computation.
            public var threads: Int32?

            /// Random seed for deterministic sampling.
            public var seed: UInt32?

            /// Sampling temperature.
            public var temperature: Float?

            /// Top-K sampling parameter.
            public var topK: Int32?

            /// Top-P (nucleus) sampling parameter.
            public var topP: Float?

            /// The penalty applied to repeated tokens.
            ///
            /// Values greater than 1.0 discourage repetition, while values less than 1.0
            /// encourage it. A value of 1.0 applies no penalty.
            public var repeatPenalty: Float?

            /// The number of recent tokens to consider for the repeat penalty.
            ///
            /// Only the last `repeatLastN` tokens will be checked for repetition.
            /// Set to 0 to disable repeat penalty, or -1 to consider all tokens.
            public var repeatLastN: Int32?

            /// The frequency penalty applied during sampling.
            ///
            /// Positive values penalize tokens based on their frequency in the text so far,
            /// decreasing the likelihood of repeating the same content.
            public var frequencyPenalty: Float?

            /// The presence penalty applied during sampling.
            ///
            /// Positive values penalize tokens that have appeared at all in the text so far,
            /// encouraging the model to generate novel content.
            public var presencePenalty: Float?

            /// Mirostat sampling configuration for adaptive perplexity control.
            public enum MirostatMode: Hashable, Codable, Sendable {
                /// Mirostat v1 with target entropy (tau) and learning rate (eta).
                case v1(tau: Float, eta: Float)

                /// Mirostat v2 with target entropy (tau) and learning rate (eta).
                case v2(tau: Float, eta: Float)
            }

            /// Mirostat sampling mode for adaptive perplexity control.
            public var mirostat: MirostatMode?

            /// Text appended after the assistant header of the rendered prompt.
            ///
            /// The model continues generating from this text.
            /// Use it to steer the start of the response,
            /// for example with an empty thought, so that a model such as Qwen3 answers without reasoning.
            /// The text must match the one in the model's chat template,
            /// which is `"<think>\n\n</think>\n\n"` for Qwen3. With other text, the model can still reason.
            ///
            /// If you leave this `nil`, the prompt of a structured response ends with that empty thought
            /// when the chat template has it and reads `enable_thinking`,
            /// because the model can't write a thought before the JSON.
            /// Set an empty string to leave the empty thought out.
            public var assistantPrefill: String?

            /// Creates custom generation options for llama.cpp.
            public init(
                contextSize: UInt32? = nil,
                batchSize: UInt32? = nil,
                threads: Int32? = nil,
                seed: UInt32? = nil,
                temperature: Float? = nil,
                topK: Int32? = nil,
                topP: Float? = nil,
                repeatPenalty: Float? = nil,
                repeatLastN: Int32? = nil,
                frequencyPenalty: Float? = nil,
                presencePenalty: Float? = nil,
                mirostat: MirostatMode? = nil,
                assistantPrefill: String? = nil
            ) {
                self.contextSize = contextSize
                self.batchSize = batchSize
                self.threads = threads
                self.seed = seed
                self.temperature = temperature
                self.topK = topK
                self.topP = topP
                self.repeatPenalty = repeatPenalty
                self.repeatLastN = repeatLastN
                self.frequencyPenalty = frequencyPenalty
                self.presencePenalty = presencePenalty
                self.mirostat = mirostat
                self.assistantPrefill = assistantPrefill
            }

            /// Default llama.cpp options used when none are provided at runtime.
            ///
            /// The `seed` is `nil` by default, meaning a random seed will be generated
            /// for each generation request.
            public static var `default`: Self {
                .init(
                    contextSize: 2048,
                    batchSize: 512,
                    threads: Int32(ProcessInfo.processInfo.processorCount),
                    seed: nil,
                    temperature: 0.8,
                    topK: 40,
                    topP: 0.95,
                    repeatPenalty: 1.1,
                    repeatLastN: 64,
                    frequencyPenalty: 0.0,
                    presencePenalty: 0.0,
                    mirostat: nil
                )
            }

        }

        /// The path to the GGUF model file.
        ///
        /// For a model created with ``init(modelPath:gpuLayers:mmprojPath:)``,
        /// this is the given path.
        /// For a model loaded from the Hugging Face Hub,
        /// this is an empty string until the model's files are resolved,
        /// and then the path of the model file in the cache's snapshot directory,
        /// the same value as ``localModelPath``.
        @available(
            *,
            deprecated,
            message: "Use localModelPath, which is nil for a Hub model until its files are resolved."
        )
        public var modelPath: String {
            localModelPath ?? ""
        }

        /// The local path of the GGUF model file, if it is known.
        ///
        /// For a model created with ``init(modelPath:gpuLayers:mmprojPath:)``,
        /// this is the given path.
        /// For a model loaded from the Hugging Face Hub,
        /// this is `nil` until the model's files are resolved
        /// on the first request or ``prewarm(for:promptPrefix:)``,
        /// and then the path of the model file in the cache's snapshot directory.
        /// For a split model, this is the path of the first part.
        public var localModelPath: String? {
            if let hubSource {
                return hubSource.resolvedFiles?.modelPath
            }
            return givenModelPath
        }

        /// The model path passed to ``init(modelPath:gpuLayers:mmprojPath:)``.
        private let givenModelPath: String

        /// The Hugging Face model to download, or `nil` for a model loaded from a file path.
        let hubSource: LlamaHubModelSource?

        /// The number of model layers to offload to the GPU.
        ///
        /// A negative value offloads all layers, and `0` runs entirely on the CPU.
        public let gpuLayers: Int32

        /// The path to the multimodal projector GGUF file, when the model has one.
        ///
        /// Prompts may include image segments only when a projector is loaded.
        /// For a model loaded from the Hugging Face Hub,
        /// this is `nil` until the model's files are resolved,
        /// and then the projector's path in the cache's snapshot directory,
        /// or `nil` if no projector was selected.
        public var mmprojPath: String? {
            if let hubSource {
                return hubSource.resolvedFiles?.mmprojPath
            }
            return givenMMProjPath
        }

        /// The projector path passed to ``init(modelPath:gpuLayers:mmprojPath:)``.
        private let givenMMProjPath: String?

        /// The default GPU layer count for the current platform.
        ///
        /// All layers are offloaded by default: the prebuilt llama.cpp binaries
        /// ship with Metal enabled and the shader library embedded. The simulator
        /// defaults to CPU-only execution, which remains the reliable
        /// configuration there.
        public static var defaultGPULayerCount: Int32 {
            #if targetEnvironment(simulator)
                return 0
            #else
                return -1
            #endif
        }

        /// The default options that each request's options override.
        private let defaultOptions: ResolvedGenerationOptions

        /// The minimum log level for llama.cpp output.
        ///
        /// This is a global setting that affects all `LlamaLanguageModel` instances
        /// since llama.cpp uses a single global log callback.
        /// The model installs its callback once, before its first call to llama.cpp,
        /// and setting this property changes only the level that the callback reads,
        /// so you can set it at any time, from any thread.
        /// The default is ``LogLevel/warn``.
        ///
        /// Another library in the process that uses llama.cpp,
        /// such as `LlamaEmbeddingModel` in AnyEmbeddingModel,
        /// can install its own callback.
        /// The callback that was installed last decides which messages appear,
        /// and this setting has no effect on it.
        public static var logLevel: LogLevel {
            get { LlamaRuntime.logLevel.withLock { $0 } }
            set { LlamaRuntime.logLevel.withLock { $0 = newValue } }
        }

        /// Resolved, non-optional defaults for llama.cpp runtime parameters.
        internal struct ResolvedGenerationOptions: Sendable {
            var contextSize: UInt32
            var batchSize: UInt32
            var threads: Int32
            var seed: UInt32
            var temperature: Float
            var topK: Int32
            var topP: Float
            var repeatPenalty: Float
            var repeatLastN: Int32
            var frequencyPenalty: Float
            var presencePenalty: Float
            var mirostat: CustomGenerationOptions.MirostatMode?
            var assistantPrefill: String?
            var sampling: GenerationOptions.SamplingMode?
            var maximumResponseTokens: Int?

            init(
                contextSize: UInt32 = 2048,
                batchSize: UInt32 = 512,
                threads: Int32 = Int32(ProcessInfo.processInfo.processorCount),
                seed: UInt32 = UInt32.random(in: 0 ... UInt32.max),
                temperature: Float = 0.8,
                topK: Int32 = 40,
                topP: Float = 0.95,
                repeatPenalty: Float = 1.1,
                repeatLastN: Int32 = 64,
                frequencyPenalty: Float = 0.0,
                presencePenalty: Float = 0.0,
                mirostat: CustomGenerationOptions.MirostatMode? = nil,
                assistantPrefill: String? = nil,
                sampling: GenerationOptions.SamplingMode? = nil,
                maximumResponseTokens: Int? = nil
            ) {
                self.contextSize = contextSize
                self.batchSize = batchSize
                self.threads = threads
                self.seed = seed
                self.temperature = temperature
                self.topK = topK
                self.topP = topP
                self.repeatPenalty = repeatPenalty
                self.repeatLastN = repeatLastN
                self.frequencyPenalty = frequencyPenalty
                self.presencePenalty = presencePenalty
                self.mirostat = mirostat
                self.assistantPrefill = assistantPrefill
                self.sampling = sampling
                self.maximumResponseTokens = maximumResponseTokens
            }

            init(
                from options: CustomGenerationOptions?,
                sampling: GenerationOptions.SamplingMode? = nil,
                maximumResponseTokens: Int? = nil
            ) {
                self.init(
                    base: ResolvedGenerationOptions(),
                    overrides: options,
                    sampling: sampling,
                    maximumResponseTokens: maximumResponseTokens
                )
            }

            init(
                base: ResolvedGenerationOptions = .init(),
                overrides options: CustomGenerationOptions?,
                sampling: GenerationOptions.SamplingMode? = nil,
                maximumResponseTokens: Int? = nil
            ) {
                guard let options else {
                    self = ResolvedGenerationOptions(
                        contextSize: base.contextSize,
                        batchSize: base.batchSize,
                        threads: base.threads,
                        seed: base.seed,
                        temperature: base.temperature,
                        topK: base.topK,
                        topP: base.topP,
                        repeatPenalty: base.repeatPenalty,
                        repeatLastN: base.repeatLastN,
                        frequencyPenalty: base.frequencyPenalty,
                        presencePenalty: base.presencePenalty,
                        mirostat: base.mirostat,
                        assistantPrefill: base.assistantPrefill,
                        sampling: sampling ?? base.sampling,
                        maximumResponseTokens: maximumResponseTokens ?? base.maximumResponseTokens
                    )
                    return
                }

                self.contextSize = options.contextSize ?? base.contextSize
                self.batchSize = options.batchSize ?? base.batchSize
                self.threads = options.threads ?? base.threads
                self.seed = options.seed ?? base.seed
                self.temperature = options.temperature ?? base.temperature
                self.topK = options.topK ?? base.topK
                self.topP = options.topP ?? base.topP
                self.repeatPenalty = options.repeatPenalty ?? base.repeatPenalty
                self.repeatLastN = options.repeatLastN ?? base.repeatLastN
                self.frequencyPenalty = options.frequencyPenalty ?? base.frequencyPenalty
                self.presencePenalty = options.presencePenalty ?? base.presencePenalty
                self.mirostat = options.mirostat ?? base.mirostat
                self.assistantPrefill = options.assistantPrefill ?? base.assistantPrefill
                self.sampling = sampling ?? base.sampling
                self.maximumResponseTokens = maximumResponseTokens ?? base.maximumResponseTokens
            }
        }

        /// The loaded model instance
        private(set) var model: OpaquePointer?

        /// The model's vocabulary
        private var vocab: OpaquePointer?

        /// Vocabulary-derived tokens shared across generations of this loaded model.
        private var tokenCache: StructuredGenerationTokenCache?

        /// The multimodal projector context, when a projector file was provided
        private var mtmdContext: OpaquePointer?
        /// `mtmd_helper_eval_chunks` is not thread-safe and every multimodal generation
        /// shares the one projector context, so bitmap init through eval runs under this lock.
        private let projectorLock = NSLock()

        private func projectorLocked<T>(_ body: () throws -> T) rethrows -> T {
            projectorLock.lock()
            defer { projectorLock.unlock() }
            return try body()
        }

        /// Serializes the loaded-state check, loading, and publication of the model,
        /// vocabulary, and projector so concurrent first requests cannot reload them.
        ///
        /// A load can take many seconds,
        /// because llama.cpp reads the file and can compile its Metal libraries first.
        /// On this queue, it doesn't hold a thread that Swift tasks share.
        private let modelLoadQueue = DispatchQueue(label: "AnyLanguageModel.LlamaLanguageModel.load")

        /// Whether the model is currently loaded. Used only on `modelLoadQueue`.
        private var isModelLoaded: Bool = false

        /// The session that a cached context belongs to.
        ///
        /// A new session can get the address of a session that was freed,
        /// so a session's `ObjectIdentifier` doesn't identify it after it's freed.
        /// This holds the session weakly,
        /// so that a context left by a freed session belongs to no session.
        struct SessionContextOwner {
            private weak var session: LanguageModelSession?

            init(_ session: LanguageModelSession) {
                self.session = session
            }

            /// Whether `session` is the live session that the context belongs to.
            func isOwner(_ session: LanguageModelSession) -> Bool {
                self.session === session
            }
        }

        /// A context kept alive for one session so exchanges reuse its state.
        private struct CachedSessionContext {
            let owner: SessionContextOwner
            let context: OpaquePointer
            var tokens: [llama_token]
            let contextSize: UInt32
            let batchSize: UInt32
            /// Whether a generation is currently decoding on the context.
            var isCheckedOut: Bool
            /// Whether the context should be freed once the current generation releases it.
            var discardWhenReleased: Bool
        }

        /// Guards `cachedSessionContext`. A generation checks the cached context out
        /// for its whole run, so a concurrent generation for another session never
        /// frees a context that is still decoding: it runs on a transient context
        /// instead and leaves the cache untouched.
        private let sessionContextLock = NSLock()
        private var cachedSessionContext: CachedSessionContext? {
            // The exit handler frees the cached context through the resources.
            didSet { resources?.setCachedContext(cachedSessionContext?.context) }
        }

        /// The loaded model's resources, which the exit handler can free.
        private var resources: LlamaModelResources?

        /// The number of prompt tokens reused from the cached context by the most
        /// recent chat generation.
        internal private(set) var lastReusedTokenCount: Int = 0

        /// The number of prompt tokens decoded by the most recent chat generation.
        internal private(set) var lastPrefillTokenCount: Int = 0

        /// Frees the cached per-session context and the state it holds.
        ///
        /// The cached context, including its KV state, otherwise lives as long as the
        /// model. The next chat generation prefills its full prompt again. Call this
        /// under memory pressure or when a session is discarded. If a generation is
        /// running on the cached context, it is freed as soon as that generation ends.
        ///
        /// After the exit handler starts, this method does nothing,
        /// because the handler frees the cached context.
        public func clearCachedContext() {
            // After the exit handler starts, the context may be freed already.
            try? LlamaLifecycle.shared.perform { discardCachedSessionContext() }
        }

        private func discardCachedSessionContext() {
            let unused: OpaquePointer? = sessionContextLock.withLock {
                guard var cached = cachedSessionContext else { return nil }
                if cached.isCheckedOut {
                    cached.discardWhenReleased = true
                    cachedSessionContext = cached
                    return nil
                }
                cachedSessionContext = nil
                return cached.context
            }
            // Free without the lock: llama.cpp logs while it frees a context,
            // and a log callback that calls `exit` runs the exit handler on this thread.
            if let unused {
                llama_free(unused)
            }
        }

        private func recordCachedTokens(_ tokens: [llama_token], context: OpaquePointer) {
            sessionContextLock.lock()
            defer { sessionContextLock.unlock() }
            guard var cached = cachedSessionContext, cached.context == context else { return }
            cached.tokens = tokens
            cachedSessionContext = cached
        }

        private func isCachedSessionContext(_ context: OpaquePointer) -> Bool {
            sessionContextLock.lock()
            defer { sessionContextLock.unlock() }
            return cachedSessionContext?.context == context
        }

        /// Returns a context obtained from `acquireSessionContext`. The cached
        /// context is checked back in (or freed, if a discard was requested while
        /// it was busy); a transient context is freed.
        private func releaseSessionContext(_ context: OpaquePointer) {
            let unused: OpaquePointer? = sessionContextLock.withLock {
                if var cached = cachedSessionContext, cached.context == context {
                    if cached.discardWhenReleased {
                        cachedSessionContext = nil
                        return context
                    }
                    cached.isCheckedOut = false
                    cachedSessionContext = cached
                    return nil
                }
                return context
            }
            // Free without the lock, as in `discardCachedSessionContext()`.
            if let unused {
                llama_free(unused)
            }
        }

        /// Returns a context for the session along with the index of the first
        /// prompt token that still needs to be decoded. Pair every call with
        /// `releaseSessionContext(_:)` once generation ends.
        ///
        /// A cached context whose recorded tokens share a prefix with the prompt
        /// keeps that prefix: matching state past the divergence point is removed
        /// with `llama_memory_seq_rm`, and backends whose state cannot be rewound
        /// (recurrent models) fall back to clearing the memory and decoding the
        /// full prompt. The final prompt token is always re-decoded so sampling
        /// has fresh logits.
        ///
        /// While another generation holds the cached context, the caller gets a
        /// transient context that decodes the full prompt and is not cached.
        private func acquireSessionContext(
            for session: LanguageModelSession,
            promptTokens: [llama_token],
            options: ResolvedGenerationOptions
        ) throws -> (context: OpaquePointer, startIndex: Int) {
            sessionContextLock.lock()
            defer { sessionContextLock.unlock() }

            if var cached = cachedSessionContext,
                !cached.isCheckedOut,
                cached.owner.isOwner(session),
                cached.contextSize == options.contextSize,
                cached.batchSize == options.batchSize
            {
                var common = 0
                while common < cached.tokens.count, common < promptTokens.count,
                    cached.tokens[common] == promptTokens[common]
                {
                    common += 1
                }
                if common == promptTokens.count {
                    common = max(0, promptTokens.count - 1)
                }
                if common < cached.tokens.count {
                    let memory = llama_get_memory(cached.context)
                    if !llama_memory_seq_rm(memory, 0, llama_pos(common), -1) {
                        llama_memory_clear(memory, true)
                        common = 0
                    }
                }
                cached.tokens = Array(promptTokens.prefix(common))
                cached.isCheckedOut = true
                cachedSessionContext = cached
                return (cached.context, common)
            }

            if let cached = cachedSessionContext, cached.isCheckedOut {
                return (try makeFreshContext(options: options), 0)
            }

            if let cached = cachedSessionContext {
                llama_free(cached.context)
                cachedSessionContext = nil
            }
            let contextParams = createContextParams(from: options)
            guard let context = llama_init_from_model(model!, contextParams) else {
                throw LlamaLanguageModelError.contextInitializationFailed
            }
            guard llama_get_memory(context) != nil else {
                llama_free(context)
                throw LlamaLanguageModelError.encoderOnlyModel
            }
            cachedSessionContext = CachedSessionContext(
                owner: SessionContextOwner(session),
                context: context,
                tokens: [],
                contextSize: options.contextSize,
                batchSize: options.batchSize,
                isCheckedOut: true,
                discardWhenReleased: false
            )
            return (context, 0)
        }

        /// Creates a single-use context for generations that do not reuse state.
        private func makeFreshContext(options: ResolvedGenerationOptions) throws -> OpaquePointer {
            let contextParams = createContextParams(from: options)
            guard let context = llama_init_from_model(model!, contextParams) else {
                throw LlamaLanguageModelError.contextInitializationFailed
            }
            guard llama_get_memory(context) != nil else {
                llama_free(context)
                throw LlamaLanguageModelError.encoderOnlyModel
            }
            llama_set_causal_attn(context, true)
            llama_set_n_threads(context, options.threads, options.threads)
            return context
        }

        /// Runs a chat text generation for the session, reusing the session's
        /// cached context when its state matches a prefix of the prompt.
        private func generateChatText(
            session: LanguageModelSession,
            prompt: String,
            maxTokens: Int,
            options: ResolvedGenerationOptions,
            controlPieces: Set<String>,
            onToken: (String) -> Bool
        ) throws -> LanguageModelSession.Usage {
            guard let model = self.model, let vocab = llama_model_get_vocab(model) else {
                throw LlamaLanguageModelError.contextInitializationFailed
            }

            let promptTokens = try tokenizeText(vocab: vocab, text: prompt)
            guard !promptTokens.isEmpty else {
                throw LlamaLanguageModelError.tokenizationFailed
            }

            if llama_model_has_encoder(model) {
                let context = try makeFreshContext(options: options)
                defer { llama_free(context) }
                return try performTokenGeneration(
                    context: context,
                    vocab: vocab,
                    promptTokens: promptTokens,
                    startIndex: 0,
                    maxTokens: maxTokens,
                    options: options,
                    controlPieces: controlPieces,
                    onToken: onToken
                )
            }

            let (context, startIndex) = try acquireSessionContext(
                for: session,
                promptTokens: promptTokens,
                options: options
            )
            defer { releaseSessionContext(context) }
            llama_set_causal_attn(context, true)
            llama_set_n_threads(context, options.threads, options.threads)

            do {
                return try performTokenGeneration(
                    context: context,
                    vocab: vocab,
                    promptTokens: promptTokens,
                    startIndex: startIndex,
                    maxTokens: maxTokens,
                    options: options,
                    controlPieces: controlPieces,
                    onToken: onToken
                )
            } catch {
                if isCachedSessionContext(context) {
                    discardCachedSessionContext()
                }
                throw error
            }
        }

        /// Creates a Llama language model.
        ///
        /// - Parameters:
        ///   - modelPath: The path to the GGUF model file.
        ///   - gpuLayers: The number of model layers to offload to the GPU.
        ///     Defaults to ``defaultGPULayerCount``.
        ///   - mmprojPath: The path to a multimodal projector GGUF file matching
        ///     the model. When provided, prompts may include image segments,
        ///     which are encoded through the projector. Defaults to `nil`
        ///     (text only).
        public convenience init(
            modelPath: String,
            gpuLayers: Int32 = LlamaLanguageModel.defaultGPULayerCount,
            mmprojPath: String? = nil
        ) {
            self.init(
                givenModelPath: modelPath,
                givenMMProjPath: mmprojPath,
                hubSource: nil,
                gpuLayers: gpuLayers
            )
        }

        init(
            givenModelPath: String,
            givenMMProjPath: String?,
            hubSource: LlamaHubModelSource?,
            gpuLayers: Int32
        ) {
            self.givenModelPath = givenModelPath
            self.givenMMProjPath = givenMMProjPath
            self.hubSource = hubSource
            self.gpuLayers = gpuLayers
            self.defaultOptions = ResolvedGenerationOptions()
        }

        deinit {
            // The resources free the cached context, the projector, and the model,
            // unless the exit handler freed them already.
            if let resources {
                LlamaLifecycle.shared.free(resources)
            }
        }

        // MARK: - Tool calling

        /// Prompt-side tool state for one exchange: the detected syntax, the
        /// session's tool definitions, and the tool turns produced so far in
        /// the current resolve-and-continue loop.
        struct LlamaToolPromptContext {
            let format: LlamaToolCallFormat
            let definitions: [LlamaToolDefinition]
            var pendingEntries: [Transcript.Entry] = []

            init(format: LlamaToolCallFormat, tools: [any Tool]) throws {
                self.format = format
                self.definitions = try tools.filter(\.includesSchemaInInstructions).map { tool in
                    let schema = tool.parameters.withResolvedRoot() ?? tool.parameters
                    let data = try JSONEncoder().encode(schema)
                    let parameters = try JSONDecoder().decode(JSONValue.self, from: data).objectValue
                    return LlamaToolDefinition(
                        name: tool.name,
                        description: tool.description,
                        parameters: parameters
                    )
                }
            }
        }

        private struct ToolInvocationResult {
            let call: Transcript.ToolCall
            let output: Transcript.ToolOutput
        }

        private enum ToolResolutionOutcome {
            case stop(calls: [Transcript.ToolCall])
            case invocations([ToolInvocationResult])
        }

        private func currentToolCallFormat() -> LlamaToolCallFormat {
            guard let model = self.model else { return .hermesJSON }
            let template = llama_model_chat_template(model, nil).map { String(cString: $0) }
            return LlamaToolCallFormat.detect(template: template)
        }

        private func makeToolPromptContext(
            tools: [any Tool],
            pendingEntries: [Transcript.Entry] = []
        ) throws -> LlamaToolPromptContext? {
            guard (!tools.isEmpty || !pendingEntries.isEmpty), self.model != nil else { return nil }
            var context = try LlamaToolPromptContext(format: currentToolCallFormat(), tools: tools)
            context.pendingEntries = pendingEntries
            return context
        }

        private func makeTranscriptToolCalls(
            from parsedCalls: [LlamaParsedToolCall]
        ) throws -> [Transcript.ToolCall] {
            try parsedCalls.map { parsed in
                Transcript.ToolCall(
                    id: UUID().uuidString,
                    toolName: parsed.name,
                    arguments: try GeneratedContent(json: parsed.argumentsJSON)
                )
            }
        }

        /// Resolves a round of tool calls.
        ///
        /// The returned entry is the one that callbacks and tools saw,
        /// so the caller records it rather than a new entry with a different ID.
        private func resolveToolCalls(
            _ parsedCalls: [LlamaParsedToolCall],
            requestContext: LanguageModelSession.RequestContext,
            offeredTools: [any Tool],
            currentRoundEntries: [Transcript.Entry],
            session: LanguageModelSession
        ) async throws -> (calls: Transcript.ToolCalls, outcome: ToolResolutionOutcome) {
            let transcriptCalls = try makeTranscriptToolCalls(from: parsedCalls)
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
            try await ensureModelLoaded()

            let runtimeOptions = resolvedOptions(from: options)
            let structuredOptions = resolvedStructuredOptions(from: options)

            // The exit handler waits for this request's llama.cpp work,
            // but not for its tool calls.
            let operation = try LlamaLifecycle.shared.begin()
            defer { operation.end() }

            // Structured output does not go through the projector yet.
            // Without an image marker, a prompt with an image throws
            // before any generation or tool call,
            // rather than answer about an image the model never saw.
            let imageMarker =
                type == String.self && mtmdContext != nil ? String(cString: mtmd_default_marker()) : nil

            let maxTokens = runtimeOptions.maximumResponseTokens ?? 100
            let outputFormat = currentToolCallFormat()
            let toolRounds = session.toolRoundLimit(for: "Llama", options: options)
            var allEntries: [Transcript.Entry] = []
            var text = ""
            var usage = RequestsUsage()
            var pendingEntries: [Transcript.Entry] = []
            var requestContext: LanguageModelSession.RequestContext
            var offeredTools = false

            // A structured response runs the same tool loop as a text response.
            // When the model answers without calling a tool,
            // the response generates its content from the tool calls and outputs.
            generationLoop: while true {
                requestContext = session.resolvedRequestContext()
                if mmprojPath == nil {
                    try validateNoImageSegments(in: requestContext.transcript)
                }
                // llama.cpp has no tool-choice setting.
                let tools = options.toolsOffered(from: requestContext.tools)
                if type != String.self, tools.isEmpty {
                    break generationLoop
                }
                offeredTools = true
                let toolContext = try makeToolPromptContext(
                    tools: tools,
                    pendingEntries: pendingEntries
                )
                var promptImages: [Data] = []
                let fullPrompt = try formatPrompt(
                    requestContext: requestContext,
                    schemaPrompt: nil,
                    assistantPrefill: runtimeOptions.assistantPrefill,
                    imageMarker: imageMarker,
                    images: &promptImages,
                    toolContext: toolContext
                )

                var accumulated = ""
                let callFormat = toolContext?.format
                let controlPieces = callFormat?.controlPieces ?? []
                let collectToken: (String) -> Bool = { tokenText in
                    accumulated += tokenText
                    if let callFormat, callFormat.endsCall(in: accumulated) {
                        return false
                    }
                    return true
                }

                let roundUsage: LanguageModelSession.Usage
                if promptImages.isEmpty {
                    roundUsage = try generateChatText(
                        session: session,
                        prompt: fullPrompt,
                        maxTokens: maxTokens,
                        options: runtimeOptions,
                        controlPieces: controlPieces,
                        onToken: collectToken
                    )
                } else {
                    discardCachedSessionContext()
                    let context = try makeFreshContext(options: runtimeOptions)
                    defer { llama_free(context) }
                    roundUsage = try performMultimodalGeneration(
                        context: context,
                        prompt: fullPrompt,
                        images: promptImages,
                        maxTokens: maxTokens,
                        options: runtimeOptions,
                        controlPieces: controlPieces,
                        onToken: collectToken
                    )
                }

                usage.add(roundUsage)
                // Generation stops early when the task is cancelled,
                // so the text is incomplete and stays out of the transcript.
                try Task.checkCancellation()

                guard let format = toolContext?.format else {
                    text = outputFormat.streamingVisibleText(
                        in: accumulated,
                        withholdToolCalls: false,
                        holdPartialMarkers: false
                    )
                    break generationLoop
                }
                let (visibleText, parsedCalls) = format.parseToolCalls(in: accumulated)
                // Keep the text from every round, as the streaming path does,
                // so a preamble before a tool call is not lost.
                text += visibleText
                if parsedCalls.isEmpty {
                    break generationLoop
                }

                try session.recordToolRound(toolRounds, completed: allEntries)

                operation.suspend()
                let (callsEntry, resolution) = try await resolveToolCalls(
                    parsedCalls,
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
                        provider: "Llama",
                        transcriptEntries: allEntries,
                        requests: usage
                    )
                case .invocations(let invocations):
                    guard !invocations.isEmpty else {
                        break generationLoop
                    }
                    allEntries.append(.toolCalls(callsEntry))
                    pendingEntries.append(.toolCalls(callsEntry))
                    for invocation in invocations {
                        let outputEntry = Transcript.Entry.toolOutput(invocation.output)
                        allEntries.append(outputEntry)
                        pendingEntries.append(outputEntry)
                    }
                    // `pendingEntries` go through the same conversion as history.
                    for prompt in try await pendingPrompts(in: session) {
                        allEntries.append(.prompt(prompt))
                        pendingEntries.append(.prompt(prompt))
                    }
                }
                try operation.resume()
            }
            try operation.resume()
            if type == String.self {
                return LanguageModelSession.Response(
                    content: text as! Content,
                    rawContent: GeneratedContent(text),
                    transcriptEntries: ArraySlice(allEntries),
                    requests: usage
                )
            }

            // After a tool loop, the context replays the tool calls and outputs
            // from the transcript and this response, without offering the tools.
            // Without tools, structured generation leaves tool entries out, as before.
            var toolContext: LlamaToolPromptContext?
            if offeredTools {
                toolContext = try LlamaToolPromptContext(format: currentToolCallFormat(), tools: [])
                toolContext?.pendingEntries = pendingEntries
            }
            // The generator starts with the JSON, so a model such as Qwen3 can't write its thought first.
            let template = model.flatMap { llama_model_chat_template($0, nil) }.map { String(cString: $0) }
            var promptImages: [Data] = []
            let fullPrompt = try formatPrompt(
                requestContext: requestContext,
                schemaPrompt: includeSchemaInPrompt ? schema.schemaPrompt() : nil,
                assistantPrefill: runtimeOptions.assistantPrefill ?? Self.emptyThought(in: template),
                imageMarker: imageMarker,
                images: &promptImages,
                toolContext: toolContext
            )
            let context = try makeFreshContext(options: runtimeOptions)
            defer { llama_free(context) }
            let (jsonString, structuredUsage) = try await generateStructuredJSON(
                context: context,
                prompt: fullPrompt,
                schema: schema,
                maxTokens: structuredOptions.maximumResponseTokens ?? 512,
                options: structuredOptions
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
                    try await self.respond(
                        within: session,
                        to: prompt,
                        generating: type,
                        schema: schema,
                        includeSchemaInPrompt: includeSchemaInPrompt,
                        options: options
                    )
                }
            }

            let stream: AsyncThrowingStream<LanguageModelSession.ResponseStream<Content>.Snapshot, any Error> =
                AsyncThrowingStream { continuation in
                    let task = Task {
                        do {
                            try await ensureModelLoaded()

                            let runtimeOptions = resolvedOptions(from: options)
                            let maxTokens = runtimeOptions.maximumResponseTokens ?? 100
                            // The exit handler waits for this request's llama.cpp work,
                            // but not for its tool calls.
                            let operation = try LlamaLifecycle.shared.begin()
                            defer { operation.end() }
                            let outputFormat = self.currentToolCallFormat()
                            let toolRounds = session.toolRoundLimit(for: "Llama", options: options)
                            var accumulatedEntries: [Transcript.Entry] = []
                            var emittedBase = ""
                            var usage = RequestsUsage()
                            var lastYieldedText: String?
                            var pendingEntries: [Transcript.Entry] = []
                            let imageMarker =
                                self.mtmdContext != nil ? String(cString: mtmd_default_marker()) : nil

                            func yieldSnapshot(_ text: String) {
                                lastYieldedText = text
                                let snapshot = LanguageModelSession.ResponseStream<Content>.Snapshot(
                                    content: (text as! Content).asPartiallyGenerated(),
                                    rawContent: GeneratedContent(text),
                                    transcriptEntries: ArraySlice(accumulatedEntries),
                                    requests: usage
                                )
                                continuation.yield(snapshot)
                            }

                            generationLoop: while true {
                                let requestContext = session.resolvedRequestContext()
                                if self.mmprojPath == nil {
                                    try self.validateNoImageSegments(in: requestContext.transcript)
                                }
                                // llama.cpp has no tool-choice setting.
                                let tools = options.toolsOffered(from: requestContext.tools)
                                let toolContext = try self.makeToolPromptContext(
                                    tools: tools,
                                    pendingEntries: pendingEntries
                                )
                                var promptImages: [Data] = []
                                let fullPrompt = try self.formatPrompt(
                                    requestContext: requestContext,
                                    schemaPrompt: nil,
                                    assistantPrefill: runtimeOptions.assistantPrefill,
                                    imageMarker: imageMarker,
                                    images: &promptImages,
                                    toolContext: toolContext
                                )

                                var roundRaw = ""
                                let callFormat = toolContext?.format
                                let controlPieces = callFormat?.controlPieces ?? []
                                let withholdToolCalls = toolContext != nil
                                let collectToken: (String) -> Bool = { tokenText in
                                    roundRaw += tokenText
                                    let visible = outputFormat.streamingVisibleText(
                                        in: roundRaw,
                                        withholdToolCalls: withholdToolCalls
                                    )
                                    let total = emittedBase + visible
                                    if !total.isEmpty, total != lastYieldedText {
                                        yieldSnapshot(total)
                                    }
                                    if let callFormat, callFormat.endsCall(in: roundRaw) {
                                        return false
                                    }
                                    return true
                                }

                                let roundUsage: LanguageModelSession.Usage
                                if promptImages.isEmpty {
                                    roundUsage = try self.generateChatText(
                                        session: session,
                                        prompt: fullPrompt,
                                        maxTokens: maxTokens,
                                        options: runtimeOptions,
                                        controlPieces: controlPieces,
                                        onToken: collectToken
                                    )
                                } else {
                                    self.discardCachedSessionContext()
                                    let context = try self.makeFreshContext(options: runtimeOptions)
                                    defer { llama_free(context) }
                                    roundUsage = try self.performMultimodalGeneration(
                                        context: context,
                                        prompt: fullPrompt,
                                        images: promptImages,
                                        maxTokens: maxTokens,
                                        options: runtimeOptions,
                                        controlPieces: controlPieces,
                                        onToken: collectToken
                                    )
                                }

                                usage.add(roundUsage)
                                // Publish counts before tool execution, which may stop or fail.
                                yieldSnapshot(lastYieldedText ?? emittedBase)

                                if Task.isCancelled {
                                    break generationLoop
                                }

                                let roundVisible = outputFormat.streamingVisibleText(
                                    in: roundRaw,
                                    withholdToolCalls: withholdToolCalls,
                                    holdPartialMarkers: false
                                )

                                guard let format = toolContext?.format else {
                                    emittedBase += roundVisible
                                    break generationLoop
                                }
                                let (_, parsedCalls) = format.parseToolCalls(in: roundRaw)
                                if parsedCalls.isEmpty {
                                    emittedBase += roundVisible
                                    break generationLoop
                                }

                                try session.recordToolRound(toolRounds, completed: accumulatedEntries)

                                operation.suspend()
                                let (callsEntry, resolution) = try await self.resolveToolCalls(
                                    parsedCalls,
                                    requestContext: requestContext,
                                    offeredTools: tools,
                                    currentRoundEntries: accumulatedEntries,
                                    session: session
                                )
                                switch resolution {
                                case .stop:
                                    emittedBase += roundVisible
                                    accumulatedEntries.append(.toolCalls(callsEntry))
                                    yieldSnapshot(emittedBase)
                                    break generationLoop
                                case .invocations(let invocations):
                                    guard !invocations.isEmpty else {
                                        emittedBase += roundVisible
                                        break generationLoop
                                    }
                                    accumulatedEntries.append(.toolCalls(callsEntry))
                                    pendingEntries.append(.toolCalls(callsEntry))
                                    for invocation in invocations {
                                        let outputEntry = Transcript.Entry.toolOutput(invocation.output)
                                        accumulatedEntries.append(outputEntry)
                                        pendingEntries.append(outputEntry)
                                    }
                                    for prompt in try await pendingPrompts(in: session) {
                                        accumulatedEntries.append(.prompt(prompt))
                                        pendingEntries.append(.prompt(prompt))
                                    }
                                    emittedBase += roundVisible
                                    yieldSnapshot(emittedBase)
                                }
                                try operation.resume()
                            }

                            if emittedBase != lastYieldedText {
                                yieldSnapshot(emittedBase)
                            }
                            continuation.finish()
                        } catch {
                            continuation.finish(throwing: error)
                        }
                    }

                    continuation.onTermination = { _ in
                        task.cancel()
                    }
                }

            return LanguageModelSession.ResponseStream(stream: stream)
        }

        // MARK: - Private Helpers

        /// Downloads a Hub model's files if needed, then loads the model.
        func ensureModelLoaded() async throws {
            // After the exit handler starts, don't list or download a Hub model's files.
            try LlamaLifecycle.shared.stopIfExiting()
            let files =
                if let hubSource {
                    try await hubSource.files()
                } else {
                    LlamaModelFiles(modelPath: givenModelPath, mmprojPath: givenMMProjPath)
                }
            // Don't start a load for a request that was cancelled during the download.
            try Task.checkCancellation()
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, any Error>) in
                modelLoadQueue.async {
                    continuation.resume(
                        with: Result {
                            guard !self.isModelLoaded else { return }
                            // The exit handler waits for this load.
                            // After the handler starts, this throws before the path is checked.
                            try LlamaLifecycle.shared.perform {
                                try self.loadModel(modelPath: files.modelPath, mmprojPath: files.mmprojPath)
                            }
                        }
                    )
                }
            }
        }

        /// Loads the model on `modelLoadQueue`.
        private func loadModel(modelPath: String, mmprojPath: String?) throws {
            // Check if model file exists
            guard FileManager.default.fileExists(atPath: modelPath) else {
                throw LlamaLanguageModelError.invalidModelPath
            }

            // Initialize the backend lazily, before loading the model.
            LlamaRuntime.initialized

            tokenCache = nil
            vocab = nil

            // Free any existing model before loading a new one
            discardCachedSessionContext()
            if let existingContext = mtmdContext {
                mtmd_free(existingContext)
                self.mtmdContext = nil
            }
            if let existingModel = model {
                llama_model_free(existingModel)
                self.model = nil
            }

            let modelParams = createModelParams()
            guard let loadedModel = llama_model_load_from_file(modelPath, modelParams) else {
                try LlamaLifecycle.shared.stopIfExiting()
                throw LlamaLanguageModelError.modelLoadFailed
            }

            if let mmprojPath {
                guard FileManager.default.fileExists(atPath: mmprojPath) else {
                    llama_model_free(loadedModel)
                    throw LlamaLanguageModelError.invalidModelPath
                }
                var mtmdParams = mtmd_context_params_default()
                mtmdParams.use_gpu = gpuLayers != 0
                mtmdParams.print_timings = false
                mtmdParams.n_threads = defaultOptions.threads
                guard let projector = mtmd_init_from_file(mmprojPath, loadedModel, mtmdParams) else {
                    llama_model_free(loadedModel)
                    throw LlamaLanguageModelError.modelLoadFailed
                }
                self.mtmdContext = projector
            }

            self.model = loadedModel
            self.vocab = llama_model_get_vocab(loadedModel)
            self.tokenCache = StructuredGenerationTokenCache()
            self.isModelLoaded = true
            let resources = LlamaModelResources(model: loadedModel, projector: mtmdContext)
            self.resources = resources
            LlamaLifecycle.shared.track(resources)
            LlamaRuntime.registerExitHandler()
        }

        private func createModelParams() -> llama_model_params {
            var params = llama_model_default_params()
            params.n_gpu_layers = gpuLayers

            // Try to reduce memory usage
            params.load_mode = LLAMA_LOAD_MODE_MMAP
            // Returning false stops the load, so that the exit handler doesn't wait for all of it.
            params.progress_callback = { _, _ in !LlamaLifecycle.shared.isStopping }
            return params
        }

        private func resolvedOptions(from options: GenerationOptions) -> ResolvedGenerationOptions {
            var base = defaultOptions
            if let temp = options.temperature {
                base.temperature = Float(temp)
            }

            return ResolvedGenerationOptions(
                base: base,
                overrides: options[custom: LlamaLanguageModel.self],
                sampling: options.sampling,
                maximumResponseTokens: options.maximumResponseTokens
            )
        }

        /// Builds structured-generation defaults while honoring explicit overrides.
        private func resolvedStructuredOptions(from options: GenerationOptions) -> ResolvedGenerationOptions {
            var base = defaultOptions
            if let temp = options.temperature {
                base.temperature = Float(temp)
            } else {
                base.temperature = 0.2
            }
            base.topP = 0.95
            base.repeatPenalty = 1.1
            base.repeatLastN = 64

            return ResolvedGenerationOptions(
                base: base,
                overrides: options[custom: LlamaLanguageModel.self],
                sampling: options.sampling,
                maximumResponseTokens: options.maximumResponseTokens
            )
        }

        private func createContextParams(from options: ResolvedGenerationOptions) -> llama_context_params {
            var params = llama_context_default_params()
            params.n_ctx = options.contextSize
            params.n_batch = options.batchSize
            params.n_threads = options.threads
            params.n_threads_batch = options.threads
            return params
        }

        /// Creates the sampler chain for a generation.
        ///
        /// The chain keeps state between tokens, such as the recent tokens for the penalties.
        /// Call `llama_sampler_sample`, which accepts the token that it returns,
        /// or call `llama_sampler_apply` and then `llama_sampler_accept` once.
        ///
        /// - Parameters:
        ///   - vocabularySize: The number of tokens in the model's vocabulary.
        ///   - options: The options for the generation.
        /// - Returns: The sampler chain, which the caller frees with `llama_sampler_free`.
        static func makeSamplerChain(
            vocabularySize: Int32,
            options: ResolvedGenerationOptions
        ) -> UnsafeMutablePointer<llama_sampler>? {
            guard let sampler = llama_sampler_chain_init(llama_sampler_chain_default_params()) else {
                return nil
            }
            if options.repeatPenalty != 1.0 || options.frequencyPenalty != 0.0 || options.presencePenalty != 0.0 {
                llama_sampler_chain_add(
                    sampler,
                    llama_sampler_init_penalties(
                        vocabularySize,
                        options.repeatLastN,
                        options.repeatPenalty,
                        options.frequencyPenalty,
                        options.presencePenalty
                    )
                )
            }
            addSamplers(to: sampler, vocabularySize: vocabularySize, options: options)
            return sampler
        }

        private static func addSamplers(
            to sampler: UnsafeMutablePointer<llama_sampler>,
            vocabularySize: Int32,
            options: ResolvedGenerationOptions
        ) {
            let effectiveTemperature = options.temperature
            if let mirostat = options.mirostat {
                llama_sampler_chain_add(sampler, llama_sampler_init_temp(effectiveTemperature))

                switch mirostat {
                case .v1(let tau, let eta):
                    llama_sampler_chain_add(
                        sampler,
                        llama_sampler_init_mirostat(
                            vocabularySize,
                            options.seed,
                            tau,
                            eta,
                            100
                        )
                    )
                case .v2(let tau, let eta):
                    llama_sampler_chain_add(sampler, llama_sampler_init_mirostat_v2(options.seed, tau, eta))
                }
                return
            }

            if let sampling = options.sampling {
                switch sampling.mode {
                case .greedy:
                    llama_sampler_chain_add(sampler, llama_sampler_init_top_k(1))
                    llama_sampler_chain_add(sampler, llama_sampler_init_top_p(1.0, 1))
                    llama_sampler_chain_add(sampler, llama_sampler_init_greedy())
                case .topK(let k, let seed):
                    llama_sampler_chain_add(sampler, llama_sampler_init_top_k(Int32(k)))
                    llama_sampler_chain_add(sampler, llama_sampler_init_top_p(1.0, 1))
                    llama_sampler_chain_add(sampler, llama_sampler_init_temp(effectiveTemperature))
                    let samplingSeed = seed.map { UInt32(truncatingIfNeeded: $0) } ?? options.seed
                    llama_sampler_chain_add(sampler, llama_sampler_init_dist(samplingSeed))
                case .nucleus(let threshold, let seed):
                    llama_sampler_chain_add(sampler, llama_sampler_init_top_k(0))
                    llama_sampler_chain_add(sampler, llama_sampler_init_top_p(Float(threshold), 1))
                    llama_sampler_chain_add(sampler, llama_sampler_init_temp(effectiveTemperature))
                    let samplingSeed = seed.map { UInt32(truncatingIfNeeded: $0) } ?? options.seed
                    llama_sampler_chain_add(sampler, llama_sampler_init_dist(samplingSeed))
                }
                return
            }

            if options.topK > 0 {
                llama_sampler_chain_add(sampler, llama_sampler_init_top_k(options.topK))
            }
            if options.topP < 1.0 {
                llama_sampler_chain_add(sampler, llama_sampler_init_top_p(options.topP, 1))
            }
            llama_sampler_chain_add(sampler, llama_sampler_init_temp(effectiveTemperature))
            llama_sampler_chain_add(sampler, llama_sampler_init_dist(options.seed))
        }
        // MARK: - Structured JSON Generation

        private func generateStructuredJSON(
            context: OpaquePointer,
            prompt: String,
            schema: GenerationSchema,
            maxTokens: Int,
            options: ResolvedGenerationOptions
        ) async throws -> (String, LanguageModelSession.Usage) {
            guard let vocab = llama_model_get_vocab(model!) else {
                throw LlamaLanguageModelError.contextInitializationFailed
            }

            let promptTokens = try tokenizeText(vocab: vocab, text: prompt)
            guard !promptTokens.isEmpty else {
                throw LlamaLanguageModelError.tokenizationFailed
            }

            guard let batch = llama_batch_ext_init(context) else {
                throw LlamaLanguageModelError.insufficientMemory
            }
            defer { llama_batch_ext_free(batch) }

            let hasEncoder = try prepareInitialBatch(
                batch: batch,
                promptTokens: promptTokens,
                model: model!,
                vocab: vocab,
                context: context,
                batchSize: options.batchSize,
                contextSize: options.contextSize
            )

            guard
                let samplerPointer = Self.makeSamplerChain(
                    vocabularySize: llama_vocab_n_tokens(vocab),
                    options: options
                )
            else {
                throw LlamaLanguageModelError.decodingFailed
            }
            defer { llama_sampler_free(samplerPointer) }

            let vocabSize = Int(llama_vocab_n_tokens(vocab))
            let initialPosition: Int32 = hasEncoder ? 1 : Int32(promptTokens.count)

            // A value that fills the context can't be decoded, so the context limits the response too.
            let contextRoom = Int(options.contextSize) - Int(initialPosition)
            let backend = LlamaTokenBackend(
                context: context,
                vocab: vocab,
                vocabSize: vocabSize,
                sampler: samplerPointer,
                batch: batch,
                position: initialPosition,
                maximumTokens: min(maxTokens, contextRoom),
                endTokens: [],
                tokenToTextFn: { [self] token in self.tokenToText(vocab: vocab, token: llama_token(token)) }
            )
            var generator = try ConstrainedJSONGenerator(backend: backend, schema: schema, tokenCache: tokenCache)
            let json = try await generator.generate(requestedTokens: maxTokens)
            return (
                json,
                LocalGenerationUsage(
                    promptTokenCount: promptTokens.count,
                    generatedTokenCount: generator.generatedTokenCount
                ).value
            )
        }

        /// The tokens that end a response.
        ///
        /// Some vocabularies, like Gemma 4's, name the token that ends a turn neither as EOS nor as EOT.
        static func endOfGenerationTokens(in vocab: OpaquePointer) -> Set<Int> {
            Set((0 ..< llama_vocab_n_tokens(vocab)).filter { llama_vocab_is_eog(vocab, $0) }.map(Int.init))
        }

        private struct LlamaTokenBackend: TokenBackend {
            let context: OpaquePointer
            let vocab: OpaquePointer
            let vocabSize: Int
            let sampler: UnsafeMutablePointer<llama_sampler>
            let batch: OpaquePointer
            let tokenToTextFn: (Int) -> String?
            let tokensExcludedFromRepetitionPenalty: Set<Int>
            let endTokens: Set<Int>
            let turnEndTokens: Set<Int>

            var position: Int32
            var remainingTokens: Int
            let totalTokenBudget: Int
            let eosToken: Int

            init(
                context: OpaquePointer,
                vocab: OpaquePointer,
                vocabSize: Int,
                sampler: UnsafeMutablePointer<llama_sampler>,
                batch: OpaquePointer,
                position: Int32,
                maximumTokens: Int,
                endTokens: Set<Int>? = nil,
                tokenToTextFn: @escaping (Int) -> String?
            ) {
                self.context = context
                self.vocab = vocab
                self.vocabSize = vocabSize
                self.sampler = sampler
                self.batch = batch
                self.position = position
                self.remainingTokens = maximumTokens
                self.totalTokenBudget = maximumTokens
                self.eosToken = Int(llama_vocab_eos(vocab))

                if let endTokens {
                    self.endTokens = endTokens
                } else {
                    let eotTokenValue = llama_vocab_eot(vocab)
                    let endOfTurnToken = eotTokenValue != LLAMA_TOKEN_NULL ? Int(eotTokenValue) : eosToken
                    self.endTokens = [self.eosToken, endOfTurnToken]
                }

                self.turnEndTokens = LlamaLanguageModel.endOfGenerationTokens(in: vocab)
                self.tokenToTextFn = tokenToTextFn
                self.tokensExcludedFromRepetitionPenalty = Self.buildTokensExcludedFromRepetitionPenalty(
                    vocabSize: vocabSize,
                    tokenToText: tokenToTextFn
                )
            }

            func isSpecialToken(_ token: Int) -> Bool {
                let attributes = llama_vocab_get_attr(vocab, llama_token(token))
                return (attributes.rawValue & LLAMA_TOKEN_ATTR_CONTROL.rawValue) != 0
            }

            func isByteToken(_ token: Int) -> Bool {
                let attributes = llama_vocab_get_attr(vocab, llama_token(token))
                return (attributes.rawValue & LLAMA_TOKEN_ATTR_BYTE.rawValue) != 0
            }

            private static func buildTokensExcludedFromRepetitionPenalty(
                vocabSize: Int,
                tokenToText: (Int) -> String?
            ) -> Set<Int> {
                let excludedTexts: Set<String> = ["{", "}", "[", "]", ",", ":", "\""]
                var excluded = Set<Int>()
                excluded.reserveCapacity(excludedTexts.count * 4)

                for token in 0 ..< vocabSize {
                    guard let text = tokenToText(token) else { continue }
                    let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
                    if excludedTexts.contains(trimmed) {
                        excluded.insert(token)
                    }
                }

                return excluded
            }

            func tokenize(_ text: String) throws -> [Int] {
                let utf8Count = text.utf8.count
                let capacity = Int32(max(utf8Count * 2, 8))
                let tokens = UnsafeMutablePointer<llama_token>.allocate(capacity: Int(capacity))
                defer { tokens.deallocate() }

                let tokenCount = llama_tokenize(
                    vocab,
                    text,
                    Int32(utf8Count),
                    tokens,
                    capacity,
                    false,
                    false
                )
                guard tokenCount > 0 else { return [] }
                return Array(UnsafeBufferPointer(start: tokens, count: Int(tokenCount))).map { Int($0) }
            }

            func tokenText(_ token: Int) -> String? {
                tokenToTextFn(token)
            }

            mutating func decode(_ token: Int) async throws {
                #if DEBUG
                    LlamaTestHooks.beforeEvaluation.withLock { $0 }?()
                #endif
                try LlamaLifecycle.shared.stopIfExiting()
                try Task.checkCancellation()
                let llamaToken = llama_token(token)

                let isFilled = LlamaLanguageModel.fillBatch(
                    batch,
                    with: CollectionOfOne(llamaToken),
                    at: position,
                    outputsLogits: true
                )

                position += 1
                remainingTokens -= 1

                guard isFilled, llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) == 0 else {
                    throw LlamaLanguageModelError.decodingFailed
                }

                if !tokensExcludedFromRepetitionPenalty.contains(Int(llamaToken)) {
                    llama_sampler_accept(sampler, llamaToken)
                }
            }

            mutating func sample(from allowedTokens: Set<Int>) async throws -> Int {
                // Masking llama_get_logits in place does not constrain
                // llama_sampler_sample: the context can refresh that buffer when
                // the sampler fetches logits, dropping the mask. Build a candidate
                // array holding only the allowed tokens and run the sampler chain
                // over it instead.
                guard let logits = llama_get_logits_ith(context, -1) else {
                    return eosToken
                }

                var candidates = allowedTokens.compactMap { token -> llama_token_data? in
                    guard token >= 0, token < vocabSize else { return nil }
                    return llama_token_data(id: llama_token(token), logit: logits[token], p: 0)
                }
                guard !candidates.isEmpty else {
                    return eosToken
                }

                let selectedToken = candidates.withUnsafeMutableBufferPointer { buffer -> Int in
                    var array = llama_token_data_array(
                        data: buffer.baseAddress,
                        size: buffer.count,
                        selected: -1,
                        sorted: false
                    )
                    llama_sampler_apply(sampler, &array)
                    guard array.selected >= 0, array.selected < Int64(array.size), let data = array.data else {
                        return eosToken
                    }
                    return Int(data[Int(array.selected)].id)
                }
                return selectedToken
            }
        }

        func performTokenGeneration(
            context: OpaquePointer,
            vocab: OpaquePointer,
            promptTokens: [llama_token],
            startIndex: Int,
            maxTokens: Int,
            options: ResolvedGenerationOptions,
            controlPieces: Set<String> = [],
            onToken: (String) -> Bool
        ) throws -> LanguageModelSession.Usage {
            guard let model = self.model else {
                throw LlamaLanguageModelError.modelLoadFailed
            }

            sessionContextLock.lock()
            lastReusedTokenCount = startIndex
            lastPrefillTokenCount = promptTokens.count - startIndex
            sessionContextLock.unlock()

            // Initialize batch
            guard let batch = llama_batch_ext_init(context) else {
                throw LlamaLanguageModelError.insufficientMemory
            }
            defer { llama_batch_ext_free(batch) }

            let hasEncoder = try prepareInitialBatch(
                batch: batch,
                promptTokens: promptTokens,
                model: model,
                vocab: vocab,
                context: context,
                batchSize: options.batchSize,
                contextSize: options.contextSize,
                startIndex: startIndex
            )

            guard
                let sampler = Self.makeSamplerChain(
                    vocabularySize: llama_vocab_n_tokens(vocab),
                    options: options
                )
            else {
                throw LlamaLanguageModelError.decodingFailed
            }
            defer { llama_sampler_free(sampler) }

            // Generate tokens one by one
            // Track position - for encoder-decoder models, we start from position 1 (after decoder start token)
            // For decoder-only models, we continue from the end of the prompt
            var n_cur: Int32 = hasEncoder ? 1 : Int32(promptTokens.count)
            var counts = LocalGenerationUsage(
                promptTokenCount: promptTokens.count,
                cachedTokenCount: startIndex
            )
            var decodedTokens = promptTokens
            var utf8 = UTF8PieceDecoder()

            for _ in 0 ..< maxTokens {
                #if DEBUG
                    LlamaTestHooks.beforeToken.withLock { $0 }?()
                #endif
                if Task.isCancelled {
                    break
                }
                // The exit handler waits for this generation, so stop it early.
                try LlamaLifecycle.shared.stopIfExiting()

                // Sample the next token from the logits of the last decoded token.
                // llama_sampler_sample also accepts the token into the sampler chain.
                let nextToken = llama_sampler_sample(sampler, context, -1)

                // Check for end of sequence
                if !counts.acceptToken(isEndOfGeneration: llama_vocab_is_eog(vocab, nextToken)) {
                    break
                }

                // Convert token to text and yield it
                if let piece = tokenToBytes(vocab: vocab, token: nextToken, controlPieces: controlPieces) {
                    guard utf8.append(piece, to: onToken) else { break }
                }

                // Prepare batch for next token
                let isFilled = Self.fillBatch(
                    batch,
                    with: CollectionOfOne(nextToken),
                    at: n_cur,
                    outputsLogits: true
                )

                n_cur += 1

                guard isFilled, llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) == 0 else {
                    break
                }
                decodedTokens.append(nextToken)
            }

            utf8.finish(to: onToken)
            recordCachedTokens(decodedTokens, context: context)
            return counts.value
        }

        /// Count native chunks, including images; their positional spans are not token counts.
        internal static func multimodalPromptTokenCount(
            chunkCount: Int,
            tokenCountAtIndex: (Int) -> Int
        ) -> Int {
            (0 ..< chunkCount).reduce(0) { $0 + tokenCountAtIndex($1) }
        }

        /// Evaluates a marker-annotated multimodal prompt through the projector,
        /// then generates text tokens from the resulting state.
        private func performMultimodalGeneration(
            context: OpaquePointer,
            prompt: String,
            images: [Data],
            maxTokens: Int,
            options: ResolvedGenerationOptions,
            controlPieces: Set<String>,
            onToken: (String) -> Bool
        ) throws -> LanguageModelSession.Usage {
            guard let mtmdContext, let model = self.model,
                let vocab = llama_model_get_vocab(model)
            else {
                throw LlamaLanguageModelError.contextInitializationFailed
            }

            var promptTokenCount = 0
            var pastPosition: llama_pos = 0
            try projectorLocked {
                var bitmaps: [OpaquePointer?] = []
                defer {
                    for bitmap in bitmaps {
                        if let bitmap {
                            mtmd_bitmap_free(bitmap)
                        }
                    }
                }
                for imageData in images {
                    // The options only configure video decoding,
                    // and video input is rejected below.
                    let wrapper = imageData.withUnsafeBytes { raw -> mtmd_helper_bitmap_wrapper in
                        mtmd_helper_bitmap_init_from_buf(
                            mtmdContext,
                            raw.bindMemory(to: UInt8.self).baseAddress,
                            imageData.count,
                            false,
                            mtmd_helper_init_opt_default()
                        )
                    }
                    if let videoContext = wrapper.video_ctx {
                        if let bitmap = wrapper.bitmap {
                            mtmd_bitmap_free(bitmap)
                        }
                        mtmd_helper_video_free(videoContext)
                        throw LlamaLanguageModelError.unsupportedFeature
                    }
                    guard let bitmap = wrapper.bitmap else {
                        throw LlamaLanguageModelError.encodingFailed
                    }
                    bitmaps.append(bitmap)
                }

                guard let chunks = mtmd_input_chunks_init() else {
                    throw LlamaLanguageModelError.encodingFailed
                }
                defer { mtmd_input_chunks_free(chunks) }

                let tokenizeResult = prompt.withCString { cPrompt -> Int32 in
                    var inputText = mtmd_input_text(
                        text: cPrompt,
                        text_len: strlen(cPrompt),
                        add_special: true,
                        parse_special: true
                    )
                    return bitmaps.withUnsafeMutableBufferPointer { buffer in
                        mtmd_tokenize(mtmdContext, chunks, &inputText, buffer.baseAddress, buffer.count)
                    }
                }
                guard tokenizeResult == 0 else {
                    throw LlamaLanguageModelError.tokenizationFailed
                }

                // Multimodal token counts can differ from positional offsets (e.g. M-RoPE).
                promptTokenCount = Self.multimodalPromptTokenCount(chunkCount: mtmd_input_chunks_size(chunks)) {
                    Int(mtmd_input_chunk_get_n_tokens(mtmd_input_chunks_get(chunks, $0)))
                }
                // Each token takes a context cell, whatever its position.
                try requireRoomForResponse(
                    promptTokenCount: promptTokenCount,
                    contextSize: Int(llama_n_ctx(context))
                )

                let evalResult = mtmd_helper_eval_chunks(
                    mtmdContext,
                    context,
                    chunks,
                    0,
                    0,
                    Int32(options.batchSize),
                    true,
                    &pastPosition
                )
                guard evalResult == 0 else {
                    throw LlamaLanguageModelError.decodingFailed
                }
            }

            guard
                let samplerPtr = Self.makeSamplerChain(
                    vocabularySize: llama_vocab_n_tokens(vocab),
                    options: options
                )
            else {
                throw LlamaLanguageModelError.decodingFailed
            }
            defer { llama_sampler_free(samplerPtr) }

            var utf8 = UTF8PieceDecoder()
            guard let batch = llama_batch_ext_init(context) else {
                throw LlamaLanguageModelError.insufficientMemory
            }
            defer { llama_batch_ext_free(batch) }

            var n_cur: Int32 = Int32(pastPosition)
            var sampleIndex: Int32 = -1
            var counts = LocalGenerationUsage(promptTokenCount: promptTokenCount)

            for _ in 0 ..< maxTokens {
                if Task.isCancelled {
                    break
                }
                // The exit handler waits for this generation, so stop it early.
                try LlamaLifecycle.shared.stopIfExiting()

                // llama_sampler_sample also accepts the token into the sampler chain.
                let nextToken = llama_sampler_sample(samplerPtr, context, sampleIndex)

                if !counts.acceptToken(isEndOfGeneration: llama_vocab_is_eog(vocab, nextToken)) {
                    break
                }

                if let piece = tokenToBytes(vocab: vocab, token: nextToken, controlPieces: controlPieces) {
                    guard utf8.append(piece, to: onToken) else { break }
                }

                let isFilled = Self.fillBatch(
                    batch,
                    with: CollectionOfOne(nextToken),
                    at: n_cur,
                    outputsLogits: true
                )

                n_cur += 1

                guard isFilled, llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) == 0 else {
                    break
                }
                sampleIndex = 0
            }
            utf8.finish(to: onToken)
            return counts.value
        }

        // MARK: - Image Validation

        private func validateNoImageSegments(in transcript: Transcript) throws {
            // Check for image segments in the most recent prompt from the transcript
            for entry in transcript.reversed() {
                if case .prompt(let p) = entry {
                    for segment in p.segments {
                        if case .image = segment {
                            throw LlamaLanguageModelError.unsupportedFeature
                        }
                    }
                    break
                }
            }
        }

        // MARK: - Helper Methods

        /// Prepares the initial batch for text generation, handling encoder-decoder vs decoder-only models.
        ///
        /// Decoder-only prompts longer than the batch capacity are ingested in
        /// batch-sized chunks. Encoder models must fit the prompt in one batch.
        ///
        /// - Parameters:
        ///   - batch: The batch to prepare (must be initialized with sufficient capacity).
        ///   - promptTokens: The tokenized prompt tokens.
        ///   - model: The loaded model.
        ///   - vocab: The model vocabulary.
        ///   - context: The model context.
        ///   - batchSize: The batch capacity per decode call.
        ///   - contextSize: The context window the prompt must fit within.
        ///   - startIndex: The index of the first prompt token to decode. Earlier
        ///     tokens are already present in the context's state. Defaults to `0`.
        /// - Returns: `true` if the model has an encoder (for position tracking during generation).
        /// - Throws: `exceededContextWindowSize` if the prompt cannot fit in the context window,
        ///   `insufficientMemory` if an encoder prompt exceeds the batch capacity, `encoderOnlyModel`
        ///   if the model cannot generate text, `encodingFailed` or `decodingFailed` on failure.
        func prepareInitialBatch(
            batch: OpaquePointer,
            promptTokens: [llama_token],
            model: OpaquePointer,
            vocab: OpaquePointer,
            context: OpaquePointer,
            batchSize: UInt32,
            contextSize: UInt32,
            startIndex: Int = 0
        ) throws -> Bool {
            // Leave at least one context cell free for generation.
            try requireRoomForResponse(promptTokenCount: promptTokens.count, contextSize: Int(contextSize))

            let hasEncoder = llama_model_has_encoder(model)
            let hasDecoder = llama_model_has_decoder(model)

            // Encoder models ingest the full prompt in a single encode call.
            guard !hasEncoder || (startIndex == 0 && promptTokens.count <= batchSize) else {
                throw LlamaLanguageModelError.insufficientMemory
            }

            if hasEncoder {
                // For encoder models, first encode the prompt
                guard Self.fillBatch(batch, with: promptTokens, at: 0, outputsLogits: false) else {
                    throw LlamaLanguageModelError.insufficientMemory
                }

                guard llama_process(context, LLAMA_PROCESS_TYPE_ENCODE, batch) == 0 else {
                    throw LlamaLanguageModelError.encodingFailed
                }

                if hasDecoder {
                    // For encoder-decoder models, start decoding with decoder start token
                    var decoderStartToken = llama_model_decoder_start_token(model)
                    if decoderStartToken == LLAMA_TOKEN_NULL {
                        decoderStartToken = llama_vocab_bos(vocab)
                    }

                    guard
                        Self.fillBatch(
                            batch,
                            with: CollectionOfOne(decoderStartToken),
                            at: 0,
                            outputsLogits: true
                        ),
                        llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) == 0
                    else {
                        throw LlamaLanguageModelError.decodingFailed
                    }
                } else {
                    // Encoder-only model (like BERT) - cannot generate text.
                    // This architectural check complements the earlier KV cache check,
                    // catching models by their architecture type.
                    throw LlamaLanguageModelError.encoderOnlyModel
                }
            } else {
                // Standard decoder-only model (most LLMs): feed the prompt in
                // batch-sized chunks with absolute positions, requesting logits
                // only for the final token.
                // The batch holds at most the context's own batch size.
                let capacity = min(Int(batchSize), Int(llama_n_batch(context)))
                var start = startIndex
                while start < promptTokens.count {
                    #if DEBUG
                        LlamaTestHooks.beforeEvaluation.withLock { $0 }?()
                    #endif
                    try LlamaLifecycle.shared.stopIfExiting()
                    try Task.checkCancellation()
                    let count = min(capacity, promptTokens.count - start)
                    guard
                        Self.fillBatch(
                            batch,
                            with: promptTokens[start ..< start + count],
                            at: Int32(start),
                            outputsLogits: start + count == promptTokens.count
                        ),
                        llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) == 0
                    else {
                        throw LlamaLanguageModelError.decodingFailed
                    }
                    start += count
                }
            }

            return hasEncoder
        }

        /// Refills `batch` with `tokens` at consecutive positions starting at `position`.
        ///
        /// Logits are output for the last token only, and only when `outputsLogits` is set.
        ///
        /// - Returns: `false` if `tokens` is empty or the batch cannot hold it.
        private static func fillBatch(
            _ batch: OpaquePointer,
            with tokens: some Collection<llama_token>,
            at position: llama_pos,
            outputsLogits: Bool
        ) -> Bool {
            llama_batch_ext_clear(batch)
            var position = position
            var lastIndex: Int32 = -1
            for token in tokens {
                lastIndex = llama_batch_ext_add_token(batch, 0, token)
                guard lastIndex >= 0, llama_batch_ext_set_pos(batch, lastIndex, &position) else {
                    return false
                }
                position += 1
            }
            guard lastIndex >= 0 else { return false }
            return !outputsLogits || llama_batch_ext_set_output_logits(batch, lastIndex, true)
        }

        private func formatPrompt(
            requestContext: LanguageModelSession.RequestContext,
            schemaPrompt: String? = nil,
            assistantPrefill: String? = nil,
            toolContext: LlamaToolPromptContext? = nil
        ) throws -> String {
            var images: [Data] = []
            return try formatPrompt(
                requestContext: requestContext,
                schemaPrompt: schemaPrompt,
                assistantPrefill: assistantPrefill,
                imageMarker: nil,
                images: &images,
                toolContext: toolContext
            )
        }

        private func formatPrompt(
            requestContext: LanguageModelSession.RequestContext,
            schemaPrompt: String?,
            assistantPrefill: String?,
            imageMarker: String?,
            images: inout [Data],
            toolContext: LlamaToolPromptContext? = nil
        ) throws -> String {
            guard let model = self.model else {
                throw LlamaLanguageModelError.modelLoadFailed
            }

            var messages: [(role: String, content: String)] = []

            func appendEntry(_ entry: Transcript.Entry) throws {
                switch entry {
                case .instructions(let instructions):
                    let text = try extractContent(
                        from: instructions.segments,
                        imageMarker: imageMarker,
                        images: &images
                    )
                    if !text.isEmpty {
                        messages.append(("system", text))
                    }

                case .prompt(let prompt):
                    let text = try extractContent(
                        from: prompt.segments,
                        imageMarker: imageMarker,
                        images: &images
                    )
                    if !text.isEmpty {
                        messages.append(("user", text))
                    }

                case .reasoning:
                    // Keep display history in the transcript without sending unsupported replay state.
                    return
                case .response(let response):
                    let text = try extractContent(
                        from: response.segments,
                        imageMarker: imageMarker,
                        images: &images
                    )
                    if !text.isEmpty {
                        messages.append(("assistant", text))
                    }

                case .toolCalls(let toolCalls):
                    guard let toolContext else { break }
                    let parsed = toolCalls.map {
                        LlamaParsedToolCall(name: $0.toolName, argumentsJSON: $0.arguments.jsonString)
                    }
                    if let last = messages.last, last.role == "assistant" {
                        let markup = toolContext.format.assistantText(for: parsed, precededByContent: true)
                        messages[messages.count - 1].content += markup
                    } else {
                        let markup = toolContext.format.assistantText(for: parsed, precededByContent: false)
                        messages.append(("assistant", markup))
                    }

                case .toolOutput(let output):
                    guard let toolContext else { break }
                    let message = toolContext.format.toolResponseMessage(
                        toolName: output.toolName,
                        segments: output.segments
                    )
                    if let last = messages.last, last.role == message.role, last.role == "user",
                        last.content.hasSuffix("</tool_response>")
                    {
                        messages[messages.count - 1].content += "\n" + message.content
                    } else {
                        messages.append(message)
                    }
                }
            }

            // A system message after the prompt would get lost or misplaced:
            // Gemma's template drops it, and Mistral's puts it after the user's turn.
            let entries = Array(requestContext.transcript) + (toolContext?.pendingEntries ?? [])
            for entry in Transcript(entries: entries).saying(schemaPrompt.map { "\n\n\($0)" }) {
                try appendEntry(entry)
            }
            if let schemaPrompt, !entries.contains(where: { if case .prompt = $0 { true } else { false } }) {
                messages.append(("user", schemaPrompt))
            }

            if let toolContext, !toolContext.definitions.isEmpty {
                if let systemIndex = messages.firstIndex(where: { $0.role == "system" }) {
                    messages[systemIndex].content = try toolContext.format.systemMessage(
                        existingText: messages[systemIndex].content,
                        tools: toolContext.definitions
                    )
                } else {
                    let systemText = try toolContext.format.systemMessage(
                        existingText: "",
                        tools: toolContext.definitions
                    )
                    messages.insert(("system", systemText), at: 0)
                }
            }

            // Keep C strings alive while using them
            let cRoles = messages.map { strdup($0.role) }
            let cContents = messages.map { strdup($0.content) }

            defer {
                cRoles.forEach { free($0) }
                cContents.forEach { free($0) }
            }

            var cMessages = [llama_chat_message]()
            for i in 0 ..< messages.count {
                cMessages.append(llama_chat_message(role: cRoles[i], content: cContents[i]))
            }

            // Get chat template embedded in the model's GGUF file (e.g., Llama 3, Mistral, ChatML)
            let tmpl = llama_model_chat_template(model, nil)

            // Get required buffer size
            let requiredSize = llama_chat_apply_template(
                tmpl,
                cMessages,
                cMessages.count,
                true,  // add_ass: Add assistant generation prompt
                nil,
                0
            )

            guard requiredSize > 0 else {
                if let tmpl, String(cString: tmpl).contains("<|turn>") {
                    return Self.renderGemma4Prompt(messages: messages, assistantPrefill: assistantPrefill)
                }
                throw LlamaLanguageModelError.encodingFailed
            }

            // Allocate buffer and apply template
            var buffer = [CChar](repeating: 0, count: Int(requiredSize) + 1)

            let result = llama_chat_apply_template(
                tmpl,
                cMessages,
                cMessages.count,
                true,
                &buffer,
                Int32(buffer.count)
            )

            guard result > 0 else {
                throw LlamaLanguageModelError.encodingFailed
            }

            let rendered = buffer.withUnsafeBytes { rawBuffer in
                String(decoding: rawBuffer.prefix(Int(result)), as: UTF8.self)
            }

            if let assistantPrefill, !assistantPrefill.isEmpty {
                return rendered + assistantPrefill
            }
            return rendered
        }

        /// Returns the empty thought that a chat template writes when `enable_thinking` is `false`,
        /// or `nil` when it doesn't write this one.
        ///
        /// `llama_chat_apply_template` recognizes a template and renders its turns, but it doesn't run it.
        /// So the prompt doesn't have what the template writes for a variable.
        static func emptyThought(in template: String?) -> String? {
            // The template has the line breaks as escape sequences.
            guard let template, template.contains("enable_thinking"),
                template.contains(#"<think>\n\n</think>\n\n"#)
            else { return nil }
            return "<think>\n\n</think>\n\n"
        }

        /// Renders the Gemma 4 canonical chat format, which
        /// `llama_chat_apply_template` does not recognize: turns open with
        /// `<|turn>role`, close with `<turn|>`, and the assistant role is named
        /// `model`. The BOS token is applied during tokenization.
        static func renderGemma4Prompt(
            messages: [(role: String, content: String)],
            assistantPrefill: String?
        ) -> String {
            var rendered = ""
            var openModelTurn = false
            for (index, message) in messages.enumerated() {
                if message.role == "tool" {
                    rendered += message.content
                    continue
                }
                let role = message.role == "assistant" ? "model" : message.role
                let content = message.content.trimmingCharacters(in: .whitespacesAndNewlines)
                if role == "model" && openModelTurn {
                    rendered += content
                } else {
                    if openModelTurn {
                        rendered += "<turn|>\n"
                        openModelTurn = false
                    }
                    rendered += "<|turn>\(role)\n\(content)"
                }
                if role == "model" {
                    let nextRole = index + 1 < messages.count ? messages[index + 1].role : nil
                    if nextRole == "tool" || nextRole == "assistant" {
                        openModelTurn = true
                    } else {
                        rendered += "<turn|>\n"
                        openModelTurn = false
                    }
                } else {
                    rendered += "<turn|>\n"
                }
            }
            if !openModelTurn {
                rendered += "<|turn>model\n"
            }
            if let assistantPrefill, !assistantPrefill.isEmpty {
                rendered += assistantPrefill
            }
            return rendered
        }

        private func extractText(from segments: [Transcript.Segment]) -> String {
            segments.compactMap { segment -> String? in
                if case .text(let t) = segment { return t.content }
                return nil
            }.joined()
        }

        /// Extracts message content from segments, replacing each image segment
        /// with `imageMarker` and collecting its payload in order. Image segments
        /// throw ``LlamaLanguageModelError/unsupportedFeature`` when no marker is
        /// provided.
        private func extractContent(
            from segments: [Transcript.Segment],
            imageMarker: String?,
            images: inout [Data]
        ) throws -> String {
            var parts: [String] = []
            for segment in segments {
                switch segment {
                case .text(let t):
                    parts.append(t.content)
                case .image(let image):
                    guard let imageMarker else {
                        throw LlamaLanguageModelError.unsupportedFeature
                    }
                    switch image.attachment.source {
                    case .data(let data, _):
                        images.append(data)
                        parts.append(imageMarker)
                    case .url(let url):
                        guard url.isFileURL, let data = try? Data(contentsOf: url) else {
                            throw LlamaLanguageModelError.unsupportedFeature
                        }
                        images.append(data)
                        parts.append(imageMarker)
                    }
                default:
                    break
                }
            }
            return parts.joined()
        }

        private func tokenizeText(vocab: OpaquePointer, text: String) throws -> [llama_token] {
            let utf8Count = text.utf8.count
            let maxTokens = Int32(max(utf8Count * 2, 8))  // Rough estimate, minimum capacity
            let tokens = UnsafeMutablePointer<llama_token>.allocate(capacity: Int(maxTokens))
            defer { tokens.deallocate() }

            let tokenCount = llama_tokenize(
                vocab,
                text,
                Int32(utf8Count),
                tokens,
                maxTokens,
                true,  // addSpecial
                true  // parseSpecial
            )

            guard tokenCount > 0 else {
                throw LlamaLanguageModelError.tokenizationFailed
            }

            return Array(UnsafeBufferPointer(start: tokens, count: Int(tokenCount)))
        }

        /// Returns the bytes of a token's text.
        ///
        /// Control tokens have no text, except those named in `controlPieces`.
        func tokenToBytes(
            vocab: OpaquePointer,
            token: llama_token,
            controlPieces: Set<String> = []
        ) -> [UInt8]? {
            // First attempt with a reasonable buffer
            var cap: Int32 = 64
            var buf = UnsafeMutablePointer<CChar>.allocate(capacity: Int(cap))
            defer { buf.deallocate() }

            var written = llama_token_to_piece(
                vocab,
                token,
                buf,
                cap,
                0,
                false
            )

            if written < 0 {
                // Reallocate to the required size and retry
                cap = -written
                buf.deallocate()
                buf = UnsafeMutablePointer<CChar>.allocate(capacity: Int(cap))
                written = llama_token_to_piece(
                    vocab,
                    token,
                    buf,
                    cap,
                    0,
                    false
                )
            }

            var count = Int(max(0, written))
            if count == 0 {
                guard !controlPieces.isEmpty else { return nil }
                // Some vocabularies mark tool-call markup as control tokens,
                // which render as empty text. Those pieces are needed to
                // recognize a call, so they are rendered by name.
                let specialWritten = llama_token_to_piece(vocab, token, buf, cap, 0, true)
                guard specialWritten > 0 else { return nil }
                let piece = String(
                    decoding: UnsafeRawBufferPointer(start: buf, count: Int(specialWritten)),
                    as: UTF8.self
                )
                guard controlPieces.contains(piece) else { return nil }
                count = Int(specialWritten)
            }

            // Exact byte count (no reliance on NUL termination). A piece may end mid-character.
            let rawPtr = UnsafeRawPointer(buf)
            let u8Ptr = rawPtr.assumingMemoryBound(to: UInt8.self)
            let bytes = UnsafeBufferPointer(start: u8Ptr, count: count)
            return Array(bytes)
        }

        private func tokenToText(vocab: OpaquePointer, token: llama_token) -> String? {
            tokenToBytes(vocab: vocab, token: token).map { String(decoding: $0, as: UTF8.self) }
        }
    }

    /// Errors that can occur when using LlamaLanguageModel
    ///
    /// - Note: This API is exclusive to AnyLanguageModel
    ///   and using it means your code is no longer drop-in compatible
    ///   with the Foundation Models framework.
    public enum LlamaLanguageModelError: Error, LocalizedError {
        case modelLoadFailed
        case contextInitializationFailed
        case tokenizationFailed
        case encodingFailed
        case decodingFailed
        case invalidModelPath
        case insufficientMemory
        /// The prompt doesn't fit in the context.
        @available(
            *,
            deprecated,
            message: "A long prompt throws LanguageModelSession.GenerationError.exceededContextWindowSize instead."
        )
        case promptExceedsContextWindow
        case unsupportedFeature
        case encoderOnlyModel

        public var errorDescription: String? {
            switch self {
            case .modelLoadFailed:
                return "Failed to load model from file"
            case .contextInitializationFailed:
                return "Failed to initialize context"
            case .tokenizationFailed:
                return "Failed to tokenize input text"
            case .encodingFailed:
                return "Failed to encode prompt"
            case .decodingFailed:
                return "Failed to decode response"
            case .invalidModelPath:
                return "Invalid model file path"
            case .insufficientMemory:
                return "Insufficient memory for operation"
            case .promptExceedsContextWindow:
                return "Prompt is longer than the model's context window"
            case .unsupportedFeature:
                return "This LlamaLanguageModel does not support image segments"
            case .encoderOnlyModel:
                return "This model is encoder-only (e.g., BERT) and cannot generate text"
            }
        }
    }
#endif  // Llama

/// Joins token pieces into text without splitting a multi-byte UTF-8 character across two
/// pieces, which would otherwise decode as U+FFFD (an emoji is often two tokens).
struct UTF8PieceDecoder {
    private var pending: [UInt8] = []

    mutating func append(_ bytes: [UInt8]) -> String {
        pending.append(contentsOf: bytes)
        let cut = Self.completePrefixLength(pending)
        guard cut > 0 else { return "" }
        let text = String(decoding: pending[..<cut], as: UTF8.self)
        pending.removeFirst(cut)
        return text
    }

    mutating func finish() -> String {
        defer { pending.removeAll() }
        return pending.isEmpty ? "" : String(decoding: pending, as: UTF8.self)
    }

    mutating func append(_ bytes: [UInt8], to onToken: (String) -> Bool) -> Bool {
        let text = append(bytes)
        guard text.isEmpty || onToken(text) else {
            pending.removeAll()
            return false
        }
        return true
    }

    mutating func finish(to onToken: (String) -> Bool) {
        let tail = finish()
        if !tail.isEmpty { _ = onToken(tail) }
    }

    static func completePrefixLength(_ bytes: [UInt8]) -> Int {
        let count = bytes.count
        var index = count - 1
        let floor = max(0, count - 3)
        while index >= floor {
            let byte = bytes[index]
            if byte & 0b1100_0000 == 0b1000_0000 {
                index -= 1
                continue
            }
            let needed: Int
            switch byte {
            case 0xC2 ... 0xDF: needed = 2
            case 0xE0 ... 0xEF: needed = 3
            case 0xF0 ... 0xF4: needed = 4
            default: return count
            }
            return count - index < needed ? index : count
        }
        return count
    }
}
