import Foundation
import HTTPTypes
import HTTPTypesFoundation
import Testing

#if canImport(AsyncHTTPClient)
    import AsyncHTTPClient
#endif

@testable import AnyLanguageModel

#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

/// The transports' requests run one at a time with the other tests that send through a URL session,
/// as on Linux they share one request gate.
extension URLSessionExtensionsTests {
    @Suite("Redirects", .timeLimit(.minutes(1)))
    struct RedirectTests {
        /// A transport that follows no redirect to another origin.
        struct Transport: Sendable, CustomTestStringConvertible {
            let name: String
            let transport: any HTTPTransport

            var testDescription: String { name }

            static var available: [Transport] {
                [
                    Transport(name: "URLSession", transport: URLSession(configuration: .ephemeral)),
                    Transport(name: "default", transport: makeDefaultTransport()),
                ]
            }
        }

        /// A remote model, with the header that carries its key.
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

            var keyHeader: String {
                switch self {
                case .openAI, .openResponses, .ollama: "authorization"
                case .anthropic: "x-api-key"
                case .gemini: "x-goog-api-key"
                }
            }
        }

        /// A `POST` to `url` with a key in each header that a model sends one in.
        private static func request(to url: URL) -> HTTPRequest {
            HTTPRequest(
                method: .post,
                url: url,
                headerFields: [
                    .authorization: "Bearer secret",
                    HTTPField.Name("x-api-key")!: "secret",
                    HTTPField.Name("x-goog-api-key")!: "secret",
                ]
            )
        }

        /// The other origin has another port, and with `localhost` another host too.
        @Test(arguments: Transport.available, ["127.0.0.1", "localhost"])
        func aRedirectToAnotherOriginIsntFollowed(transport: Transport, host: String) async throws {
            for status in [301, 302, 303, 307, 308] {
                let target = try LoopbackServer(.partial(contentLength: 2, body: "{}"))
                defer { target.stop() }
                let location = "http://\(host):\(target.port)/"
                let origin = try LoopbackServer(.redirect(status: status, location: location))
                defer { origin.stop() }

                let response = try await transport.transport.send(
                    request: Self.request(to: origin.url),
                    body: Data("prompt".utf8),
                    timeout: .seconds(10)
                ) { response, _ in response }

                #expect(response.status.code == status)
                #expect(response.headerFields[.location] == location)
                #expect(origin.requests.map(\.body) == ["prompt"])
                #expect(target.requests.isEmpty, "The other origin received a request after a \(status).")
            }
        }

        @Test(arguments: Provider.allCases, [false, true])
        func aModelThrowsTheRedirect(provider: Provider, streaming: Bool) async throws {
            for transport in Transport.available {
                for status in [303, 307] {
                    let target = try LoopbackServer(.partial(contentLength: 2, body: "{}"))
                    defer { target.stop() }
                    let origin = try LoopbackServer(.redirect(status: status, location: target.url.absoluteString))
                    defer { origin.stop() }

                    let model = provider.model(baseURL: origin.url, transport: transport.transport)
                    let session = LanguageModelSession(model: model)
                    let error = await #expect(throws: HTTPTransportError.self) {
                        if streaming {
                            _ = try await session.streamResponse(to: "Hi").collect()
                        } else {
                            _ = try await session.respond(to: "Hi")
                        }
                    }

                    #expect(error?.kind == .httpError)
                    #expect(error?.response?.status.code == status)
                    #expect(origin.requests.count == 1)
                    #expect(origin.requests.first?.headerFields[provider.keyHeader]?.hasSuffix("secret") == true)
                    #expect(target.requests.isEmpty, "The other origin received a request after a \(status).")
                }
            }
        }

        @Test func aURLSessionFollowsARedirectToTheSameOrigin() async throws {
            let server = try LoopbackServer(.redirect(status: 307, location: "/moved"))
            defer { server.stop() }

            var request = Self.request(to: server.url)
            request.headerFields[.authorization] = "Bearer secret"
            let body = try await URLSession(configuration: .ephemeral).send(
                request: request,
                body: Data("prompt".utf8),
                timeout: .seconds(10)
            ) { _, body in try await body.collect() }

            #expect(body == Data("{}".utf8))
            #expect(server.requests.map(\.path) == ["/", "/moved"])
            #expect(server.requests.map { $0.headerFields["authorization"] } == ["Bearer secret", "Bearer secret"])
            #expect(server.requests.map { $0.headerFields["x-api-key"] } == ["secret", "secret"])
            #if canImport(FoundationNetworking)
                // FoundationNetworking follows every redirect without the body.
                #expect(server.requests.map(\.body) == ["prompt", ""])
            #else
                #expect(server.requests.map(\.body) == ["prompt", "prompt"])
            #endif
        }

        @Test func aSessionsDelegateCantFollowARedirectToAnotherOrigin() async throws {
            let target = try LoopbackServer(.partial(contentLength: 2, body: "{}"))
            defer { target.stop() }
            let origin = try LoopbackServer(.redirect(status: 307, location: target.url.absoluteString))
            defer { origin.stop() }

            let session = URLSession(configuration: .ephemeral, delegate: Redirects { $0 }, delegateQueue: nil)
            defer { session.invalidateAndCancel() }
            let status = try await session.send(
                request: Self.request(to: origin.url),
                body: Data("prompt".utf8),
                timeout: .seconds(10)
            ) { response, _ in response.status.code }

            #expect(status == 307)
            #expect(target.requests.isEmpty)
        }

        #if !canImport(FoundationNetworking)
            /// On Linux, the session's delegate isn't used.
            @Test func aSessionsDelegateCanRefuseARedirectToTheSameOrigin() async throws {
                let server = try LoopbackServer(.redirect(status: 307, location: "/moved"))
                defer { server.stop() }

                let session = URLSession(
                    configuration: .ephemeral,
                    delegate: Redirects { _ in nil },
                    delegateQueue: nil
                )
                defer { session.invalidateAndCancel() }
                let status = try await session.send(
                    request: Self.request(to: server.url),
                    body: Data("prompt".utf8),
                    timeout: .seconds(10)
                ) { response, _ in response.status.code }

                #expect(status == 307)
                #expect(server.requests.map(\.path) == ["/"])
            }

            @Test func aSessionsDelegateCantSendARedirectToAnotherOrigin() async throws {
                let target = try LoopbackServer(.partial(contentLength: 2, body: "{}"))
                defer { target.stop() }
                let server = try LoopbackServer(.redirect(status: 307, location: "/moved"))
                defer { server.stop() }

                let delegate = Redirects { [url = target.url] request in
                    var request = request
                    request.url = url
                    return request
                }
                let session = URLSession(configuration: .ephemeral, delegate: delegate, delegateQueue: nil)
                defer { session.invalidateAndCancel() }
                let status = try await session.send(
                    request: Self.request(to: server.url),
                    body: Data("prompt".utf8),
                    timeout: .seconds(10)
                ) { response, _ in response.status.code }

                #expect(status == 307)
                #expect(target.requests.isEmpty)
            }
        #endif

        #if canImport(AsyncHTTPClient)
            /// The shared client's configuration follows redirects.
            @Test(arguments: [301, 302, 303, 307, 308])
            func theSharedClientSendsNothingToAnotherOrigin(status: Int) async throws {
                let target = try LoopbackServer(.partial(contentLength: 2, body: "{}"))
                defer { target.stop() }
                let origin = try LoopbackServer(.redirect(status: status, location: target.url.absoluteString))
                defer { origin.stop() }

                #expect(try await Self.send(through: HTTPClient.shared, to: origin.url) == status)
                #expect(target.requests.isEmpty)
                #expect(origin.requests.map(\.body) == ["prompt"])
            }

            /// A client that a caller configured to follow redirects, or that has the default configuration.
            @Test(arguments: [301, 302, 303, 307, 308])
            func aSuppliedClientNeverResendsTheBody(status: Int) async throws {
                let target = try LoopbackServer(.partial(contentLength: 2, body: "{}"))
                defer { target.stop() }
                let origin = try LoopbackServer(.redirect(status: status, location: target.url.absoluteString))
                defer { origin.stop() }

                try await HTTPClient.withHTTPClient { client in
                    if (301 ... 303).contains(status) {
                        // AsyncHTTPClient follows these as a `GET`, which the transport can't prevent.
                        let error = await #expect(throws: HTTPTransportError.self) {
                            try await Self.send(through: client, to: origin.url)
                        }
                        #expect(error?.kind == .invalidResponse)
                        #expect(target.requests.allSatisfy { $0.method == "GET" && $0.body.isEmpty })
                    } else {
                        let answered = try await Self.send(through: client, to: origin.url)
                        #expect(answered == status)
                        #expect(target.requests.isEmpty)
                    }
                }
                #expect(origin.requests.map(\.method) == ["POST"])
                #expect(origin.requests.map(\.body) == ["prompt"])
            }

            @Test(arguments: [307, 308])
            func aClientFollowsARedirectToTheSameOrigin(status: Int) async throws {
                try await HTTPClient.withHTTPClient { client in
                    for transport: any HTTPTransport in [makeDefaultTransport(), HTTPClient.shared, client] {
                        let server = try LoopbackServer(.redirect(status: status, location: "/moved"))
                        defer { server.stop() }

                        let answered = try await Self.send(through: transport, to: server.url)
                        #expect(answered == 200)
                        #expect(server.requests.map(\.path) == ["/", "/moved"])
                        #expect(server.requests.map(\.method) == ["POST", "POST"])
                        #expect(server.requests.map(\.body) == ["prompt", "prompt"])
                        #expect(server.requests.allSatisfy { $0.headerFields["x-api-key"] == "secret" })
                    }
                }
            }

            /// The client can have one connection, which the redirect's body would keep.
            @Test func aRedirectReleasesItsConnection() async throws {
                let server = try LoopbackServer(.unfinishedRedirect(status: 307, location: "/moved"))
                defer { server.stop() }

                var configuration = HTTPClient.Configuration()
                configuration.connectionPool = .init(
                    idleTimeout: .seconds(60),
                    concurrentHTTP1ConnectionsPerHostSoftLimit: 1
                )
                let status = try await HTTPClient.withHTTPClient(configuration: configuration) { client in
                    try await client.send(
                        request: Self.request(to: server.url),
                        body: Data("prompt".utf8),
                        timeout: .seconds(5)
                    ) { response, _ in response.status.code }
                }

                #expect(status == 200)
                #expect(server.requests.map(\.path) == ["/", "/moved"])
            }

            @Test func anEndlessRedirectIsReturned() async throws {
                let server = try LoopbackServer(.redirects(status: 307, location: "/"))
                defer { server.stop() }

                #expect(try await Self.send(through: makeDefaultTransport(), to: server.url) == 307)
                #expect(server.requests.count == 6)
            }

            /// A caller can't shut down the client that every model shares.
            @Test @available(*, deprecated)
            func theDefaultClientCantBeShutDown() async throws {
                await #expect(throws: HTTPClientError.self) { try await makeDefaultSession().shutdown() }
                if let client = makeDefaultTransport() as? HTTPClient {
                    await #expect(throws: HTTPClientError.self) { try await client.shutdown() }
                }

                let server = try LoopbackServer(.partial(contentLength: 2, body: "{}"))
                defer { server.stop() }
                #expect(try await Self.send(through: makeDefaultTransport(), to: server.url) == 200)
            }
        #endif

        private static func send(through transport: any HTTPTransport, to url: URL) async throws -> Int {
            try await transport.send(
                request: request(to: url),
                body: Data("prompt".utf8),
                timeout: .seconds(10)
            ) { response, _ in response.status.code }
        }

        @Test(arguments: [
            ("https://example.com/v1", "https://example.com/v2?a=b", true),
            ("https://example.com", "HTTPS://EXAMPLE.com:443/", true),
            ("http://example.com:80", "http://example.com", true),
            ("http://example.com", "https://example.com", false),
            ("https://example.com", "https://example.com:8443", false),
            ("https://example.com", "https://api.example.com", false),
            ("https://example.com", "/relative", false),
        ])
        func originsAreComparedBySchemeHostAndPort(first: String, second: String, same: Bool) throws {
            #expect(try haveSameOrigin(#require(URL(string: first)), #require(URL(string: second))) == same)
        }
    }
}

/// A session delegate that answers each redirect with what `follow` returns for its request.
private final class Redirects: NSObject, URLSessionTaskDelegate {
    private let follow: @Sendable (URLRequest) -> URLRequest?

    init(_ follow: @escaping @Sendable (URLRequest) -> URLRequest?) {
        self.follow = follow
    }

    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest,
        completionHandler: @escaping @Sendable (URLRequest?) -> Void
    ) {
        completionHandler(follow(request))
    }
}
