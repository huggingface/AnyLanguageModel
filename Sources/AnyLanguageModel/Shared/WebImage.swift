#if canImport(CoreGraphics) && canImport(ImageIO)
    import Foundation

    /// Loads images from the web without a URL cache.
    ///
    /// Image I/O and Core Image load a web URL with the shared URL cache,
    /// which can keep the image and its URL in files, without encryption.
    enum WebImage {
        /// Whether `url` names an image on the web, and not a file, for example.
        static func isWebURL(_ url: URL) -> Bool {
            ["http", "https"].contains(url.scheme?.lowercased())
        }

        /// Has a delegate queue of its own, so a caller that blocks its thread doesn't stop a load.
        private static let session: URLSession = {
            let configuration = URLSessionConfiguration.default
            configuration.urlCache = nil
            return URLSession(configuration: configuration)
        }()

        /// Returns the data at a web URL, or `nil` if it can't be loaded.
        ///
        /// Like Image I/O and Core Image, this method blocks the calling thread,
        /// follows redirects, ignores the body of an error response,
        /// and gives up when nothing arrives for 60 seconds.
        static func data(at url: URL) -> Data? {
            // An earlier version could leave the image in a cache, so no cache is read either.
            var request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 60)
            request.setValue("no-store", forHTTPHeaderField: "Cache-Control")

            let result = Locked<Data?>(nil)
            let semaphore = DispatchSemaphore(value: 0)
            let task = session.dataTask(with: request) { data, response, _ in
                if let status = (response as? HTTPURLResponse)?.statusCode, status < 400 {
                    result.withLock { $0 = data }
                }
                semaphore.signal()
            }
            task.resume()
            semaphore.wait()
            return result.withLock { $0 }
        }
    }
#endif
