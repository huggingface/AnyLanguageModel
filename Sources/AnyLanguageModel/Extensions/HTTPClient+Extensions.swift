#if canImport(AsyncHTTPClient)
    import AsyncHTTPClient
    import Foundation
    import HTTPTypes
    import NIOCore
    import NIOHTTP1

    /// AsyncHTTPClient sends a model's requests, reading each response's body as it arrives.
    ///
    /// This transport follows a 307 or 308 redirect to the same origin itself, a few times,
    /// even if the client's configuration disallows redirects.
    /// It passes other redirects to the response handler.
    /// So a client configuration's `retainHTTPMethodAndBodyOn301`
    /// and `retainHTTPMethodAndBodyOn302` have no effect with this transport:
    /// it doesn't follow a 301 or 302 with the method and the body kept,
    /// even to the same origin.
    ///
    /// - Warning: A client that you make can send an API key to another origin.
    ///   A client follows redirects as its configuration says, and a request can't change that.
    ///   This transport sends a body in a way that a client doesn't send twice,
    ///   so the client returns a 307 or 308 instead of following it.
    ///   But if its configuration allows redirects, which is the default,
    ///   it follows a 301, 302, or 303 to any origin, as a `GET` without the body.
    ///   AsyncHTTPClient removes the `Authorization` header from that request,
    ///   but not the `x-api-key` or `x-goog-api-key` header
    ///   that carries an Anthropic or a Gemini key.
    ///   This transport then throws ``HTTPTransportError``
    ///   with ``HTTPTransportError/Kind/invalidResponse``,
    ///   but the other server already has the key.
    ///   To prevent that, set the configuration's `redirectConfiguration` to `.disallow`.
    ///
    /// `HTTPClient.shared` doesn't have this problem:
    /// its requests go through a client of the package's own
    /// that has the same configuration, except that it follows no redirects
    /// and has no read timeout.
    ///
    /// A client's own read timeout applies to each pause, before and after the response starts,
    /// and a request can't change it.
    /// The shared client's is 90 seconds, which is shorter than some models take to answer.
    /// Instead, this transport limits each wait for more of a response that has started,
    /// for `HTTPClient.shared` only, to 180 seconds, or to the request's timeout if that's longer.
    /// A request that waits longer ends, and throws `HTTPClientError.readTimeout`.
    /// The response as a whole has no limit.
    extension HTTPClient: HTTPTransport {
        public func send<Return>(
            request: HTTPRequest,
            body: Data?,
            timeout: Duration?,
            responseHandler: (HTTPResponse, HTTPResponseBody) async throws -> Return
        ) async throws -> Return {
            try await send(
                request: request,
                body: body,
                timeout: timeout,
                sharedPauseLimit: .seconds(180),
                responseHandler: responseHandler
            )
        }

        /// Sends `request` with `body`.
        ///
        /// If this is the shared client, it waits for each chunk of the response's body
        /// for `sharedPauseLimit`, or for `timeout` if that's longer.
        func send<Return>(
            request: HTTPRequest,
            body: Data?,
            timeout: Duration?,
            sharedPauseLimit: Duration,
            responseHandler: (HTTPResponse, HTTPResponseBody) async throws -> Return
        ) async throws -> Return {
            guard let scheme = request.scheme, let authority = request.authority, let path = request.path,
                let url = URL(string: "\(scheme)://\(authority)\(path)")
            else {
                throw HTTPTransportError(kind: .invalidRequest)
            }
            // A request waits at most 180 seconds for its response to start unless it says otherwise.
            // In nanoseconds, as far as they go: a timeout too long to count in them has no limit.
            let (seconds, attoseconds) = (timeout ?? .seconds(180)).components
            let (wholeNanoseconds, multiplicationOverflowed) = seconds.multipliedReportingOverflow(by: 1_000_000_000)
            let (nanoseconds, additionOverflowed) = wholeNanoseconds.addingReportingOverflow(
                attoseconds / 1_000_000_000
            )
            let overflowed = multiplicationOverflowed || additionOverflowed
            let startLimit = overflowed ? .max : nanoseconds
            // The deadline covers every request that a redirect adds.
            let deadline = NIODeadline.now() + .nanoseconds(startLimit)
            let isShared = self === HTTPClient.shared
            let client = isShared ? sharedModelClient : self
            var redirects = 0
            var reply = try await client.reply(to: request, body: body, at: url, deadline: deadline)
            while case .redirect(let target) = reply {
                redirects += 1
                reply = try await client.reply(
                    to: request,
                    body: body,
                    at: target,
                    deadline: deadline,
                    followsRedirect: redirects < 5
                )
            }
            guard case .response(let received) = reply else { throw HTTPTransportError(kind: .invalidResponse) }

            var fields = HTTPFields()
            for (name, value) in received.headers {
                guard let name = HTTPField.Name(name) else { continue }
                fields.append(HTTPField(name: name, value: value))
            }
            let response = HTTPResponse(
                status: HTTPResponse.Status(
                    code: Int(received.status.code),
                    reasonPhrase: received.status.reasonPhrase
                ),
                headerFields: fields
            )
            guard isShared else {
                return try await responseHandler(
                    response,
                    HTTPResponseBody(received.body.map { Data($0.readableBytesView) })
                )
            }
            let pauseLimit = timeout == nil ? sharedPauseLimit : max(sharedPauseLimit, .nanoseconds(startLimit))
            let chunks = PauseLimitedBody(body: received.body, limit: TimeAmount(pauseLimit))
            return try await responseHandler(
                response,
                HTTPResponseBody(chunks.map { Data($0.readableBytesView) })
            )
        }

        private enum Reply {
            case response(HTTPClientResponse)
            /// A redirect to follow.
            ///
            /// It doesn't have the redirect's response,
            /// which would keep its connection from the next request until its body ends.
            case redirect(URL)
        }

        /// Sends `request` with `body` to `url`.
        private func reply(
            to request: HTTPRequest,
            body: Data?,
            at url: URL,
            deadline: NIODeadline,
            followsRedirect: Bool = true
        ) async throws -> Reply {
            let response = try await execute(Self.request(request, body: body, to: url), deadline: deadline)
            if let target = try Self.redirectTarget(of: response, from: url), followsRedirect {
                return .redirect(target)
            }
            return .response(response)
        }

        /// `request` with `body`, addressed to `url`.
        private static func request(_ request: HTTPRequest, body: Data?, to url: URL) -> HTTPClientRequest {
            var sent = HTTPClientRequest(url: url.absoluteString)
            sent.method = HTTPMethod(rawValue: request.method.rawValue)
            for field in request.headerFields {
                sent.headers.add(name: field.name.rawName, value: field.value)
            }
            if let body {
                // A stream can't be sent twice, so a client returns a redirect that would resend it.
                let buffer = ByteBuffer(bytes: body)
                let chunks = AsyncStream<ByteBuffer> { continuation in
                    continuation.yield(buffer)
                    continuation.finish()
                }
                sent.body = .stream(chunks, length: .known(Int64(body.count)))
            }
            return sent
        }

        /// Where `response` redirects the request that was sent to `url`,
        /// if it's a 307 or 308 to the same origin.
        ///
        /// Throws if the client itself followed a redirect to another origin.
        private static func redirectTarget(of response: HTTPClientResponse, from url: URL) throws -> URL? {
            for hop in response.history {
                guard let hopURL = URL(string: hop.request.url), haveSameOrigin(url, hopURL) else {
                    throw HTTPTransportError(kind: .invalidResponse, underlyingError: CrossOriginRedirect())
                }
            }
            // The history starts with the request that was sent.
            // After a redirect that the client followed, the request may be a different one.
            guard response.history.count <= 1, [307, 308].contains(response.status.code),
                let location = response.headers.first(name: "Location"),
                let target = URL(string: location, relativeTo: url)?.absoluteURL,
                haveSameOrigin(url, target)
            else { return nil }
            return target
        }
    }

    /// The shared client's configuration, except that it follows no redirects and has no read timeout.
    let sharedModelClientConfiguration: HTTPClient.Configuration = {
        var configuration = HTTPClient.Configuration.singletonConfiguration
        configuration.redirectConfiguration = .disallow
        configuration.timeout.read = nil
        return configuration
    }()

    /// The client that sends the requests of `HTTPClient.shared`.
    ///
    /// It's never shut down, as it lasts as long as the process,
    /// and it stays private, so that a caller can't shut it down either.
    private let sharedModelClient = HTTPClient(
        eventLoopGroup: HTTPClient.defaultEventLoopGroup,
        configuration: sharedModelClientConfiguration
    )

    /// A response's body that throws `HTTPClientError.readTimeout`
    /// when a wait for its next chunk is longer than `limit`.
    ///
    /// Only the time that its reader waits counts, not the time that the reader takes between chunks.
    private struct PauseLimitedBody: AsyncSequence {
        let body: HTTPClientResponse.Body
        let limit: TimeAmount

        func makeAsyncIterator() -> AsyncIterator {
            AsyncIterator(chunks: body.makeAsyncIterator(), limit: limit)
        }

        struct AsyncIterator: AsyncIteratorProtocol {
            var chunks: HTTPClientResponse.Body.AsyncIterator
            let limit: TimeAmount

            mutating func next() async throws -> ByteBuffer? {
                // The iterator isn't sendable, but only one child task uses it,
                // and the group waits for that task to end.
                nonisolated(unsafe) var chunks = chunks
                defer { self.chunks = chunks }
                return try await withThrowingTaskGroup(of: ByteBuffer?.self) { group in
                    // Canceling the task that waits for the chunk ends the request.
                    defer { group.cancelAll() }
                    group.addTask { try await chunks.next() }
                    group.addTask { [limit] in
                        // A canceled `Task.sleep` leaves its timer behind until the time it was set for.
                        // An event loop removes the timer of a canceled task.
                        let timer = HTTPClient.defaultEventLoopGroup.any().scheduleTask(in: limit) {}
                        await withTaskCancellationHandler {
                            _ = try? await timer.futureResult.get()
                        } onCancel: {
                            timer.cancel()
                        }
                        try Task.checkCancellation()
                        throw HTTPClientError.readTimeout
                    }
                    return try await group.next() ?? nil
                }
            }
        }
    }

    /// The client followed a redirect to another origin.
    private struct CrossOriginRedirect: Error, CustomStringConvertible {
        var description: String {
            "The client followed a redirect to another origin, so its response wasn't read."
        }
    }
#endif
