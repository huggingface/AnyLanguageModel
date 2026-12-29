#if canImport(CoreGraphics) && canImport(ImageIO)
    import Foundation

    /// Loads images from the web without storing them in a URL cache.
    ///
    /// Image I/O and Core Image load a web URL with the shared URL cache,
    /// which can keep the image and its URL in files, without encryption.
    ///
    /// As with them, a class that the app registers with `URLProtocol` can answer a request.
    /// They follow redirects, ignore the body of an error response,
    /// and give up when nothing arrives for 60 seconds.
    enum WebImage {
        /// Whether `url` names an image on the web, and not a file, for example.
        static func isWebURL(_ url: URL) -> Bool {
            ["http", "https"].contains(url.scheme?.lowercased())
        }

        /// Returns the data at a web URL, or `nil` if it can't be loaded.
        ///
        /// Cancelling the calling task cancels the request, and this method throws `CancellationError`.
        static func data(at url: URL) async throws -> Data? {
            let (results, continuation) = AsyncStream<Data?>.makeStream()
            let cancel = start(url) {
                continuation.yield($0)
                continuation.finish()
            }
            continuation.onTermination = { _ in cancel() }
            var data: Data?
            for await result in results { data = result }
            try Task.checkCancellation()
            return data
        }

        /// Returns the data at a web URL, or `nil` if it can't be loaded, and blocks the calling thread until then.
        static func dataBlocking(at url: URL) -> Data? {
            let result = Locked<Data?>(nil)
            let semaphore = DispatchSemaphore(value: 0)
            _ = start(url) { data in
                result.withLock { $0 = data }
                semaphore.signal()
            }
            semaphore.wait()
            return result.withLock { $0 }
        }

        #if os(watchOS)
            /// A session without a delegate queue makes one that is backed by a serial Dispatch queue of its own.
            private static let session = URLSession.makeWithoutCache()
        #else
            /// Gives the results of connections.
            ///
            /// Without a Dispatch queue of its own, an operation queue takes its threads
            /// from the limited pool of the global queues.
            /// Callers that block can use up that pool, and then no result could arrive.
            private static let connectionQueue: OperationQueue = {
                let queue = OperationQueue()
                queue.underlyingQueue = dispatchQueue
                return queue
            }()

            /// An operation queue doesn't retain its underlying queue.
            private static let dispatchQueue = DispatchQueue(label: "AnyLanguageModel.WebImage")
        #endif

        /// Starts a load, and returns a function that cancels it.
        ///
        /// The shared session gives all its results on one serial queue.
        /// A completion handler of the app can hold that queue while it waits for an image,
        /// so a load needs a queue of its own.
        /// Of the ways to have one, only `NSURLConnection` asks the classes that the app registers,
        /// and watchOS doesn't have it.
        private static func start(
            _ url: URL,
            completion: @escaping @Sendable (Data?) -> Void
        ) -> @Sendable () -> Void {
            // An earlier version could leave the image in a cache, so no cache is read either.
            var request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 60)
            request.setValue("no-store", forHTTPHeaderField: "Cache-Control")
            let load = Load(completion: completion)
            #if os(watchOS)
                let task = session.dataTask(with: request)
                task.delegate = load
                task.resume()
                return { task.cancel() }
            #else
                guard let connection = NSURLConnection(request: request, delegate: load, startImmediately: false) else {
                    completion(nil)
                    return {}
                }
                connection.setDelegateQueue(connectionQueue)
                connection.start()
                nonisolated(unsafe) let started = connection
                return { connectionQueue.addOperation { started.cancel() } }
            #endif
        }

        /// Collects a response, and refuses to have it stored.
        ///
        /// The request's `no-store` directive isn't enough:
        /// a `URLProtocol` can answer with the policy `.allowed`.
        fileprivate final class Load: NSObject {
            private let received = Locked<(response: URLResponse?, data: Data)>((nil, Data()))
            private let completion: @Sendable (Data?) -> Void

            init(completion: @escaping @Sendable (Data?) -> Void) { self.completion = completion }

            fileprivate func start(_ response: URLResponse) { received.withLock { $0 = (response, Data()) } }

            fileprivate func append(_ data: Data) { received.withLock { $0.data.append(data) } }

            fileprivate func finish(_ error: (any Error)?) {
                let (response, data) = received.withLock { $0 }
                let isErrorResponse = (response as? HTTPURLResponse).map { $0.statusCode >= 400 } ?? false
                completion(error == nil && !isErrorResponse ? data : nil)
            }
        }
    }

    #if os(watchOS)
        extension WebImage.Load: URLSessionDataDelegate {
            func urlSession(
                _ session: URLSession,
                dataTask: URLSessionDataTask,
                didReceive response: URLResponse,
                completionHandler: @escaping @Sendable (URLSession.ResponseDisposition) -> Void
            ) {
                start(response)
                completionHandler(.allow)
            }

            func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
                append(data)
            }

            func urlSession(
                _ session: URLSession,
                dataTask: URLSessionDataTask,
                willCacheResponse proposedResponse: CachedURLResponse,
                completionHandler: @escaping @Sendable (CachedURLResponse?) -> Void
            ) {
                completionHandler(nil)
            }

            func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: (any Error)?) {
                finish(error)
            }
        }
    #else
        extension WebImage.Load: NSURLConnectionDataDelegate {
            func connection(_ connection: NSURLConnection, didReceive response: URLResponse) { start(response) }

            func connection(_ connection: NSURLConnection, didReceive data: Data) { append(data) }

            func connection(
                _ connection: NSURLConnection,
                willCacheResponse cachedResponse: CachedURLResponse
            ) -> CachedURLResponse? {
                nil
            }

            func connectionDidFinishLoading(_ connection: NSURLConnection) { finish(nil) }

            func connection(_ connection: NSURLConnection, didFailWithError error: any Error) { finish(error) }
        }
    #endif
#endif
