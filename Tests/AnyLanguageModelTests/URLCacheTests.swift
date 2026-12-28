import Foundation
import HTTPTypes
import HTTPTypesFoundation
import Testing

@testable import AnyLanguageModel

#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

extension URLSessionExtensionsTests {
    /// A URL cache can keep a request's headers and body in files, without encryption,
    /// so a model's key and prompt must not reach one.
    @Suite("URL cache", .timeLimit(.minutes(1)))
    struct URLCacheTests {
        @Test func theDefaultSessionHasNoCache() throws {
            // With the `AsyncHTTPClient` trait, the default transport isn't a URL session.
            if let session = makeDefaultTransport() as? URLSession {
                #expect(session.configuration.urlCache == nil)
            }
            #expect(URLSession.makeWithoutCache().configuration.urlCache == nil)
        }

        /// A URL session adds `no-cache` for this policy only to a request without a `Cache-Control` field.
        @Test(arguments: [(nil, "no-cache, no-store"), ("max-age=60", "max-age=60, no-store")], [true, false])
        func aRequestKeepsTheSessionsCachePolicy(field: (value: String?, sent: String), inSession: Bool) async throws {
            let server = try LoopbackServer(.partial(contentLength: 2, body: "{}"))
            defer { server.stop() }
            let configuration = URLSessionConfiguration.ephemeral
            configuration.requestCachePolicy = .reloadIgnoringLocalAndRemoteCacheData
            if inSession { configuration.httpAdditionalHeaders = field.value.map { ["Cache-Control": $0] } }
            var request = HTTPRequest(url: server.url)
            if !inSession { request.headerFields[.cacheControl] = field.value }

            _ = try await URLSession(configuration: configuration)
                .send(request: request, body: nil, timeout: .seconds(10)) { _, body in try await body.collect() }

            #expect(server.requests.first?.headerFields["cache-control"] == field.sent)
        }

        /// A gateway can read directives that the caller's session adds to each request.
        @Test(arguments: ["Cache-Control", "cache-control", "CACHE-CONTROL"], [nil, "no-cache"])
        func aRequestKeepsTheSessionsCacheControl(name: String, value: String?) async throws {
            let server = try LoopbackServer(.partial(contentLength: 2, body: "{}"))
            defer { server.stop() }
            let configuration = URLSessionConfiguration.ephemeral
            configuration.httpAdditionalHeaders = [name: "max-age=60, x-gateway=1"]
            var request = HTTPRequest(url: server.url)
            request.headerFields[.cacheControl] = value

            _ = try await URLSession(configuration: configuration)
                .send(request: request, body: nil, timeout: .seconds(10)) { _, body in try await body.collect() }

            // As in any URL session, the request's own value replaces the session's.
            let expected = "\(value ?? "max-age=60, x-gateway=1"), no-store"
            #expect(server.requests.first?.headerFields["cache-control"] == expected)
        }

        // FoundationNetworking stores none of these responses, so there's nothing to compare with.
        #if !canImport(FoundationNetworking)
            /// A URL cache with files in a temporary directory.
            private final class TemporaryCache {
                let directory = FileManager.default.temporaryDirectory
                    .appendingPathComponent("URLCacheTests-\(UUID().uuidString)")
                let cache: URLCache

                init() throws {
                    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
                    cache = URLCache(memoryCapacity: 1_000_000, diskCapacity: 10_000_000, directory: directory)
                }

                deinit { try? FileManager.default.removeItem(at: directory) }

                func makeSession(
                    delegate: (any URLSessionDelegate)? = nil,
                    protocolClasses: [AnyClass] = []
                ) -> URLSession {
                    let configuration = URLSessionConfiguration.default
                    configuration.urlCache = cache
                    configuration.protocolClasses = protocolClasses + (configuration.protocolClasses ?? [])
                    return URLSession(configuration: configuration, delegate: delegate, delegateQueue: nil)
                }

                /// Every byte in the cache's files, once a plain request that was sent last is in them.
                func contents() async throws -> Data {
                    #expect(cache.currentMemoryUsage == 0, "The cache has a response in memory.")
                    let server = try LoopbackServer(.partial(contentLength: 2, body: "{}"))
                    defer { server.stop() }
                    let marker = "control-\(UUID().uuidString)"
                    var request = URLRequest(url: server.url)
                    request.setValue(marker, forHTTPHeaderField: "Authorization")
                    _ = try await makeSession().data(for: request)
                    var contents = Data()
                    try await waitUntil {
                        contents = files()
                        return contents.range(of: Data(marker.utf8)) != nil
                    }
                    // The database can move an entry from one file to another during a read,
                    // so a second read has what the first one missed.
                    return contents + files()
                }

                private func files() -> Data {
                    let files = FileManager.default.enumerator(at: directory, includingPropertiesForKeys: nil)
                    var contents = Data()
                    while let file = files?.nextObject() as? URL {
                        // A directory has no contents, and the cache can remove a file at any time.
                        if let data = try? Data(contentsOf: file) { contents.append(data) }
                    }
                    return contents
                }
            }

            /// What a server answers a request with, in the end.
            enum Reply: CaseIterable {
                case reply, error, stream

                var answer: LoopbackServer.Answer {
                    switch self {
                    case .reply:
                        .whole(status: 200, contentType: "application/json", chunks: [#"{"a":"reply"}"#])
                    case .error:
                        .whole(status: 404, contentType: "application/json", chunks: [#"{"a":"reply"}"#])
                    case .stream:
                        .whole(
                            status: 200,
                            contentType: "text/event-stream",
                            chunks: ["data: {\"a\":\"reply\"}\n\n", "data: [DONE]\n\n"]
                        )
                    }
                }
            }

            /// A remote model.
            enum Provider: CaseIterable {
                case openAI, openResponses, anthropic, gemini, ollama

                func model(baseURL: URL, transport: any HTTPTransport) -> any LanguageModel {
                    switch self {
                    case .openAI:
                        OpenAILanguageModel(baseURL: baseURL, apiKey: "secret", model: "m", transport: transport)
                    case .openResponses:
                        OpenResponsesLanguageModel(baseURL: baseURL, apiKey: "secret", model: "m", transport: transport)
                    case .anthropic:
                        AnthropicLanguageModel(baseURL: baseURL, apiKey: "secret", model: "m", transport: transport)
                    case .gemini:
                        GeminiLanguageModel(baseURL: baseURL, apiKey: "secret", model: "m", transport: transport)
                    case .ollama:
                        OllamaLanguageModel(baseURL: baseURL, apiKey: "secret", model: "m", transport: transport)
                    }
                }
            }

            /// A redirect that a URL cache stores together with its request.
            struct PermanentRedirect: CustomTestStringConvertible {
                let status: Int
                let toAnotherOrigin: Bool

                var testDescription: String { "\(status) to \(toAnotherOrigin ? "another" : "the same") origin" }

                static let all = [301, 308].flatMap { status in
                    [false, true].map { PermanentRedirect(status: status, toAnotherOrigin: $0) }
                }
            }

            private static func expectNoSecrets(in contents: Data, _ comment: Comment) {
                for secret in ["secret", "prompt", "reply"] {
                    #expect(contents.range(of: Data(secret.utf8)) == nil, "\(comment): the cache has the \(secret).")
                }
            }

            /// Starts the server for a redirect, if any, and for the reply, which can be another one.
            private static func servers(
                _ reply: Reply,
                after redirect: PermanentRedirect?
            ) throws -> (first: LoopbackServer, other: LoopbackServer) {
                let other = try LoopbackServer(reply.answer)
                guard let redirect else { return (try LoopbackServer(reply.answer), other) }
                let location = redirect.toAnotherOrigin ? other.url.absoluteString : "/moved"
                let answer = LoopbackServer.Answer.redirectThen(
                    status: redirect.status,
                    location: location,
                    next: reply.answer
                )
                return (try LoopbackServer(answer), other)
            }

            @Test(arguments: [nil] + PermanentRedirect.all, Reply.allCases)
            func aRequestIsntStored(redirect: PermanentRedirect?, reply: Reply) async throws {
                let (server, other) = try Self.servers(reply, after: redirect)
                defer {
                    server.stop()
                    other.stop()
                }
                let cache = try TemporaryCache()

                let body = try await cache.makeSession().send(
                    request: HTTPRequest(
                        method: .post,
                        url: server.url,
                        headerFields: [.authorization: "secret", HTTPField.Name("x-api-key")!: "secret"]
                    ),
                    body: Data("prompt".utf8),
                    timeout: .seconds(10)
                ) { _, body in try await body.collect() }

                // The transport follows a redirect to another origin too.
                #expect(body.range(of: Data("reply".utf8)) != nil)
                #expect(server.requests.count == (redirect?.toAnotherOrigin == false ? 2 : 1))
                #expect(other.requests.count == (redirect?.toAnotherOrigin == true ? 1 : 0))
                Self.expectNoSecrets(in: try await cache.contents(), "The transport")
            }

            @Test(arguments: Provider.allCases, [false, true])
            func aModelsRequestIsntStored(provider: Provider, streaming: Bool) async throws {
                // The test of the transport has every combination.
                let sameOrigin = PermanentRedirect(status: 308, toAnotherOrigin: false)
                let anotherOrigin = PermanentRedirect(status: 308, toAnotherOrigin: true)
                let answers: [(PermanentRedirect?, Reply)] = [
                    (nil, .reply), (nil, .error), (nil, .stream), (sameOrigin, .stream), (anotherOrigin, .reply),
                ]
                for (redirect, reply) in answers {
                    let (server, other) = try Self.servers(reply, after: redirect)
                    defer {
                        server.stop()
                        other.stop()
                    }
                    let cache = try TemporaryCache()
                    let model = provider.model(baseURL: server.url, transport: cache.makeSession())
                    let session = LanguageModelSession(model: model)
                    // No answer here is one that a model can use.
                    if streaming {
                        _ = try? await session.streamResponse(to: "prompt").collect()
                    } else {
                        _ = try? await session.respond(to: "prompt")
                    }

                    #expect(server.requests.first?.body.contains("prompt") == true)
                    let comment: Comment = "\(redirect?.testDescription ?? "No redirect"), \(reply)"
                    Self.expectNoSecrets(in: try await cache.contents(), comment)
                }
            }

            /// Answers every request to `stored.invalid` with `{"a":"reply"}`, and lets the session store it.
            private final class StoringURLProtocol: URLProtocol {
                override class func canInit(with request: URLRequest) -> Bool { request.url?.host == "stored.invalid" }
                override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

                override func startLoading() {
                    let response = HTTPURLResponse(
                        url: request.url!,
                        statusCode: 200,
                        httpVersion: "HTTP/1.1",
                        headerFields: ["Content-Type": "application/json"]
                    )!
                    client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .allowed)
                    client?.urlProtocol(self, didLoad: Data(#"{"a":"reply"}"#.utf8))
                    client?.urlProtocolDidFinishLoading(self)
                }

                override func stopLoading() {}
            }

            @Test func aURLProtocolCantStoreAResponse() async throws {
                let cache = try TemporaryCache()
                let session = cache.makeSession(protocolClasses: [StoringURLProtocol.self])

                let body = try await session.send(
                    request: HTTPRequest(
                        method: .post,
                        url: URL(string: "https://stored.invalid/")!,
                        headerFields: [.authorization: "secret"]
                    ),
                    body: Data("prompt".utf8),
                    timeout: .seconds(10)
                ) { _, body in try await body.collect() }

                #expect(body == Data(#"{"a":"reply"}"#.utf8))
                Self.expectNoSecrets(in: try await cache.contents(), "A URL protocol")
            }

            /// A caller's delegate that sends a new request in place of a redirected one,
            /// and wants every response stored.
            private final class ReplacingDelegate: NSObject, URLSessionDataDelegate {
                /// Whether the delegate refuses every redirect instead.
                let refuses: Bool

                init(refuses: Bool = false) { self.refuses = refuses }

                func urlSession(
                    _ session: URLSession,
                    task: URLSessionTask,
                    willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest,
                    completionHandler: @escaping @Sendable (URLRequest?) -> Void
                ) {
                    guard !refuses else { return completionHandler(nil) }
                    var replacement = URLRequest(url: request.url!)
                    replacement.setValue("secret", forHTTPHeaderField: "Authorization")
                    completionHandler(replacement)
                }

                func urlSession(
                    _ session: URLSession,
                    dataTask: URLSessionDataTask,
                    willCacheResponse proposedResponse: CachedURLResponse,
                    completionHandler: @escaping @Sendable (CachedURLResponse?) -> Void
                ) {
                    completionHandler(proposedResponse)
                }
            }

            @Test func aRequestFromTheCallersDelegateIsntStored() async throws {
                let cache = try TemporaryCache()
                // It answers the second request with another redirect, which a cache would store too.
                let server = try LoopbackServer(.redirects(status: 308, location: "/moved"))
                defer { server.stop() }

                let configuration = cache.makeSession().configuration
                configuration.httpAdditionalHeaders = ["cache-control": "max-age=60"]
                let session = URLSession(
                    configuration: configuration,
                    delegate: ReplacingDelegate(),
                    delegateQueue: nil
                )

                _ = try? await session.send(
                    request: HTTPRequest(url: server.url),
                    body: nil,
                    timeout: .seconds(10)
                ) { _, body in try await body.collect() }

                #expect(server.requests.count > 1)
                #expect(server.requests.allSatisfy { $0.headerFields["cache-control"] == "max-age=60, no-store" })
                Self.expectNoSecrets(in: try await cache.contents(), "A replaced redirect")
            }

            @Test func theCallersDelegateCanRefuseARedirect() async throws {
                let server = try LoopbackServer(.redirects(status: 308, location: "/moved"))
                defer { server.stop() }

                let cache = try TemporaryCache()

                let status = try await cache.makeSession(delegate: ReplacingDelegate(refuses: true)).send(
                    request: HTTPRequest(url: server.url),
                    body: nil,
                    timeout: .seconds(10)
                ) { response, _ in response.status.code }

                #expect(status == 308)
                #expect(server.requests.count == 1)
            }

            /// A delegate that refuses redirects, but whose class doesn't declare `URLSessionTaskDelegate`.
            private final class UndeclaredDelegate: NSObject, URLSessionDelegate {
                @objc(URLSession:task:willPerformHTTPRedirection:newRequest:completionHandler:)
                func urlSession(
                    _ session: URLSession,
                    task: URLSessionTask,
                    willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest,
                    completionHandler: @escaping @Sendable (URLRequest?) -> Void
                ) {
                    completionHandler(nil)
                }
            }

            /// A delegate that forwards the messages it doesn't implement to another one.
            private final class ForwardingDelegate: NSObject, URLSessionDelegate {
                private let target = UndeclaredDelegate()

                override func responds(to selector: Selector!) -> Bool {
                    super.responds(to: selector) || target.responds(to: selector)
                }

                override func forwardingTarget(for selector: Selector!) -> Any? { target }
            }

            @Test(arguments: [true, false])
            func aDelegateIsAskedWhateverItsClassDeclares(isForwarded: Bool) async throws {
                let server = try LoopbackServer(.redirects(status: 308, location: "/moved"))
                defer { server.stop() }
                let delegate: any URLSessionDelegate = isForwarded ? ForwardingDelegate() : UndeclaredDelegate()
                let cache = try TemporaryCache()

                let status = try await cache.makeSession(delegate: delegate).send(
                    request: HTTPRequest(url: server.url),
                    body: nil,
                    timeout: .seconds(10)
                ) { response, _ in response.status.code }

                #expect(status == 308)
                #expect(server.requests.count == 1)
            }

            /// A delegate that starts or cancels each task when the session creates it.
            private final class EagerDelegate: NSObject, URLSessionTaskDelegate {
                private let cancels: Bool

                init(cancels: Bool) { self.cancels = cancels }

                func urlSession(_ session: URLSession, didCreateTask task: URLSessionTask) {
                    guard cancels else { return task.resume() }
                    task.cancel()
                    // The message that the task has ended goes out before the transport sets its own delegate.
                    Thread.sleep(forTimeInterval: 0.02)
                }
            }

            @Test(arguments: [true, false])
            func aTaskStartedOrCancelledWhenItsCreatedThrows(cancels: Bool) async throws {
                let server = try LoopbackServer(.partial(contentLength: 2, body: "{}"))
                defer { server.stop() }
                let delegate = EagerDelegate(cancels: cancels)
                let session = URLSession(configuration: .ephemeral, delegate: delegate, delegateQueue: nil)
                defer { session.invalidateAndCancel() }

                let error = await #expect(throws: (any Error).self) {
                    try await session.send(request: HTTPRequest(url: server.url), body: nil, timeout: .seconds(10)) {
                        _,
                        body in try await body.collect()
                    }
                }

                if cancels {
                    #expect((error as? URLError)?.code == .cancelled)
                } else {
                    #expect((error as? HTTPTransportError)?.kind == .invalidRequest)
                }
            }

            @Test(arguments: [nil, "no-cache", "max-age=60", "No-Store"])
            func aRequestKeepsItsOwnCacheControl(value: String?) async throws {
                let cache = try TemporaryCache()
                let server = try LoopbackServer(.partial(contentLength: 2, body: "{}"))
                defer { server.stop() }
                var request = HTTPRequest(url: server.url, headerFields: [.authorization: "secret"])
                request.headerFields[.cacheControl] = value

                _ = try await cache.makeSession().send(request: request, body: nil, timeout: .seconds(10)) {
                    _,
                    body in try await body.collect()
                }

                let sent = try #require(server.requests.first?.headerFields["cache-control"]).lowercased()
                let directives = sent.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
                #expect(directives.filter { $0 == "no-store" }.count == 1)
                if let value { #expect(directives.contains(value.lowercased())) }
                Self.expectNoSecrets(in: try await cache.contents(), "\(value ?? "No value")")
            }
        #endif
    }
}
