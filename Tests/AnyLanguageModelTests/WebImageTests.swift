#if canImport(CoreGraphics) && canImport(ImageIO)
    import CoreGraphics
    import Foundation
    import ImageIO
    import Testing

    @testable import AnyLanguageModel

    #if MLX
        import CoreImage
        import MLXLMCommon
    #endif

    /// A URL cache can keep a web image and its URL in files, without encryption.
    @Suite("Web images", .timeLimit(.minutes(1)))
    struct WebImageTests {
        /// A GIF image of 1 by 1 pixel, whose bytes are all ASCII characters.
        private static let gif = String(
            decoding: Array("GIF89a".utf8) + [1, 0, 1, 0, 0, 0, 0]
                + [0x2C, 0, 0, 0, 0, 1, 0, 1, 0, 0, 2, 2, 0x44, 1, 0, 0x3B],
            as: UTF8.self
        )

        private static var found: LoopbackServer.Answer { .partial(contentLength: gif.utf8.count, body: gif) }

        /// A way in which AnyLanguageModel loads an image itself.
        enum Loader: CaseIterable {
            case attachment
            #if MLX
                case mlx
            #endif

            /// Loads the image and returns its size.
            func load(_ url: URL) async throws -> CGSize {
                switch self {
                case .attachment:
                    let segments = try Prompt { Attachment(imageURL: url, orientation: .right) }
                        .makeTranscriptSegments()
                    guard case .image(let image) = segments.first, case .data(let data, _) = image.attachment.source
                    else {
                        throw CocoaError(.coderInvalidValue)
                    }
                    let source = try #require(CGImageSourceCreateWithData(data as CFData, nil))
                    let decoded = try #require(CGImageSourceCreateImageAtIndex(source, 0, nil))
                    return CGSize(width: decoded.width, height: decoded.height)
                #if MLX
                    case .mlx:
                        let input = MLXLMCommon.UserInput(chat: [.user("Look.", images: [.url(url)])])
                        let image = try #require(try await input.loadingWebImages(keepingIn: Locked([:])).images.first)
                        guard case .ciImage(let loaded) = image.source else {
                            throw CocoaError(.coderInvalidValue)
                        }
                        return loaded.extent.size
                #endif
                }
            }
        }

        private static func cached(_ url: URL) -> Data? {
            URLCache.shared.cachedResponse(for: URLRequest(url: url))?.data
        }

        @Test(arguments: Loader.allCases, [nil, 301, 302, 308])
        func aWebImageIsntStored(loader: Loader, redirect: Int?) async throws {
            let other = try LoopbackServer(Self.found)
            let image = other.url.appendingPathComponent(UUID().uuidString)
            let server = try LoopbackServer(
                redirect.map { .redirects(status: $0, location: image.absoluteString) } ?? Self.found
            )
            defer {
                server.stop()
                other.stop()
            }
            let url = server.url.appendingPathComponent(UUID().uuidString)

            #expect(try await loader.load(url) == CGSize(width: 1, height: 1))

            // A cache can store a response a moment after the load ends.
            try await Task.sleep(for: .milliseconds(300))
            #expect(Self.cached(url) == nil)
            #expect(Self.cached(image) == nil)
            #expect(server.requests.count == 1)
            #expect(server.requests.first?.headerFields["cache-control"] == "no-store")
        }

        /// An earlier version can have left an entry for the same URL.
        @Test(arguments: Loader.allCases)
        func aStoredImageIsNeitherUsedNorReplaced(loader: Loader) async throws {
            let server = try LoopbackServer(Self.found)
            defer { server.stop() }
            let url = server.url.appendingPathComponent(UUID().uuidString)
            let response = try #require(
                HTTPURLResponse(
                    url: url,
                    statusCode: 200,
                    httpVersion: "HTTP/1.1",
                    headerFields: ["Cache-Control": "max-age=600"]
                )
            )
            let old = Data("old".utf8)
            URLCache.shared.storeCachedResponse(
                CachedURLResponse(response: response, data: old, userInfo: nil, storagePolicy: .allowedInMemoryOnly),
                for: URLRequest(url: url)
            )
            defer { URLCache.shared.removeCachedResponse(for: URLRequest(url: url)) }
            #expect(Self.cached(url) == old)

            #expect(try await loader.load(url) == CGSize(width: 1, height: 1))

            try await Task.sleep(for: .milliseconds(300))
            #expect(Self.cached(url) == old)
            #expect(server.requests.count == 1)
        }

        @Test func anAttachmentDoesNotLoadItsURL() throws {
            let server = try LoopbackServer(Self.found)
            defer { server.stop() }
            let image = Transcript.ImageAttachment(imageURL: server.url)
            let segment = Transcript.Segment.attachment(.init(content: .image(image)))
            let prompt = Prompt { Attachment(imageURL: server.url) }

            #expect(image.data == nil)
            #expect(segment.attachment?.content == .image(image))
            #expect(try prompt.makeTranscriptSegments().first?.attachment?.content == .image(image))
            #expect(server.requests.isEmpty)
        }

        @available(*, deprecated)
        @Test(arguments: Loader.allCases, [404, 500])
        func anErrorResponseIsntAnImage(loader: Loader, status: Int) async throws {
            let server = try LoopbackServer(.whole(status: status, contentType: "image/gif", chunks: [Self.gif]))
            defer { server.stop() }
            let url = server.url.appendingPathComponent("missing.gif")

            let error = await #expect(throws: (any Error).self) { try await loader.load(url) }

            switch loader {
            case .attachment:
                guard case Transcript.ImageEncodingError.imageConversionFailed? = error else {
                    Issue.record("Unexpected error: \(String(describing: error))")
                    return
                }
            #if MLX
                case .mlx:
                    #expect(error?.localizedDescription == "Unable to load image from URL: /missing.gif.")
            #endif
            }
        }

        @Test(arguments: Loader.allCases)
        func dataThatIsntAnImageThrows(loader: Loader) async throws {
            let server = try LoopbackServer(.partial(contentLength: 2, body: "{}"))
            defer { server.stop() }

            await #expect(throws: (any Error).self) { try await loader.load(server.url) }
        }

        /// Answers every request to `registered-image.invalid` with an image, and lets the session store it.
        private final class RegisteredURLProtocol: URLProtocol {
            static let urls = Locked<[URL]>([])

            override class func canInit(with request: URLRequest) -> Bool {
                request.url?.host == "registered-image.invalid"
            }

            override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

            override func startLoading() {
                Self.urls.withLock { $0.append(request.url!) }
                let response = HTTPURLResponse(
                    url: request.url!,
                    statusCode: 200,
                    httpVersion: "HTTP/1.1",
                    headerFields: ["Content-Type": "image/gif", "Cache-Control": "max-age=600"]
                )!
                client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .allowed)
                client?.urlProtocol(self, didLoad: Data(WebImageTests.gif.utf8))
                client?.urlProtocolDidFinishLoading(self)
            }

            override func stopLoading() {}
        }

        @Test(arguments: Loader.allCases)
        func aRegisteredURLProtocolAnswersButStoresNothing(loader: Loader) async throws {
            URLProtocol.registerClass(RegisteredURLProtocol.self)
            let url = try #require(URL(string: "http://registered-image.invalid/\(UUID().uuidString)"))

            #expect(try await loader.load(url) == CGSize(width: 1, height: 1))

            #expect(RegisteredURLProtocol.urls.withLock { $0.filter { $0 == url }.count } == 1)
            try await Task.sleep(for: .milliseconds(300))
            #expect(Self.cached(url) == nil)
        }

        #if os(macOS)
            /// Each load blocks a thread of the pool that runs Swift tasks, and that pool has about one for each core.
            ///
            /// If the loads stop, so does every other task of the process, so this test has a process of its own.
            @Test func moreAttachmentsLoadAtOnceThanThePoolHasThreads() async {
                await #expect(processExitsWith: .success) {
                    Thread.detachNewThread {
                        Thread.sleep(forTimeInterval: 30)
                        exit(EXIT_FAILURE)
                    }
                    // The pause lets the loads take all the threads before the first one ends.
                    let gif = WebImageTests.gif
                    let chunks = [String(gif.prefix(10)), String(gif.dropFirst(10))]
                    let server = try LoopbackServer(.slow(chunks: chunks, interval: 0.05))
                    defer { server.stop() }
                    let url = server.url
                    let count = 3 * ProcessInfo.processInfo.activeProcessorCount

                    let loaded = try await withThrowingTaskGroup(of: Int.self) { group in
                        for _ in 0 ..< count {
                            group.addTask {
                                try Prompt { Attachment(imageURL: url, orientation: .right) }
                                    .makeTranscriptSegments().count
                            }
                        }
                        return try await group.reduce(0, +)
                    }

                    #expect(loaded == count)
                }
            }
        #endif

        /// A completion handler of the shared session holds the queue of that session.
        @Test(arguments: Loader.allCases)
        func anImageLoadsWhileTheQueueOfTheSharedSessionIsBusy(loader: Loader) async throws {
            let server = try LoopbackServer(Self.found)
            defer { server.stop() }
            let url = server.url
            let size = Locked<CGSize?>(nil)
            let isLoadedInTime = Locked<Bool?>(nil)

            URLSession.shared.dataTask(with: url) { _, _, _ in
                let isLoaded = DispatchSemaphore(value: 0)
                // With the priority of the other tests, the load would wait for its turn among them,
                // and the limit below would measure that wait.
                Task.detached(priority: .high) {
                    let loaded = try? await loader.load(url)
                    size.withLock { $0 = loaded }
                    isLoaded.signal()
                }
                // A load that needs the queue can't end before this wait does.
                let result = isLoaded.wait(timeout: .now() + 10)
                isLoadedInTime.withLock { $0 = result == .success }
            }.resume()

            try await waitUntil { isLoadedInTime.withLock { $0 } != nil }
            #expect(isLoadedInTime.withLock { $0 } == true)
            #expect(size.withLock { $0 } == CGSize(width: 1, height: 1))
        }

        @Test func cancellingStopsTheRequest() async throws {
            let server = try LoopbackServer(.silence)
            defer { server.stop() }
            let url = server.url
            let load = Task { try await WebImage.download(at: url) }
            try await waitUntil { !server.requests.isEmpty }

            load.cancel()

            await #expect(throws: CancellationError.self) { try await load.value }
            try await waitUntil { server.isDisconnected }
        }

        @Test func onlyHTTPURLsAreWebURLs() throws {
            for (url, isWeb) in [
                "http://example.com/a.png": true, "HTTPS://example.com/a.png": true,
                "file:///a.png": false, "data:image/png;base64,AA==": false,
            ] {
                #expect(WebImage.isWebURL(try #require(URL(string: url))) == isWeb)
            }
        }

        #if MLX
            /// A label names an image in the prompt, and MLX throws its own error for a file that can't be read.
            @Test func otherImagesAndLabelsAreKept() async throws {
                let server = try LoopbackServer(Self.found)
                defer { server.stop() }
                let file = URL(fileURLWithPath: "/a.png")
                var input = MLXLMCommon.UserInput(chat: [.user("Look.")])
                input.images = [
                    .init(source: .url(file), label: "file"), .init(source: .url(server.url), label: "web"),
                ]

                let images = try await input.loadingWebImages(keepingIn: Locked([:])).images

                #expect(images.map(\.label) == ["file", "web"])
                guard case .url(file) = images[0].source, case .ciImage = images[1].source else {
                    Issue.record("Unexpected images: \(images)")
                    return
                }
            }

            /// A photo from a phone can have its pixels on their side, with the orientation in its metadata.
            @Test func imagesAreTurnedUpright() async throws {
                // The TIFF has 2 by 1 pixels, all of whose bytes are ASCII characters, and the orientation "right".
                let tiff = Self.sidewaysTIFF
                let file = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).tiff")
                try tiff.write(to: file)
                defer { try? FileManager.default.removeItem(at: file) }
                let body = String(decoding: tiff, as: UTF8.self)
                let server = try LoopbackServer(.partial(contentLength: tiff.count, body: body))
                defer { server.stop() }
                let input = MLXLMCommon.UserInput(chat: [.user("Look.", images: [.url(file), .url(server.url)])])

                let images = try await input.loadingWebImages(keepingIn: Locked([:])).images

                let sizes = images.map { image in
                    if case .ciImage(let loaded) = image.source { loaded.extent.size } else { CGSize.zero }
                }
                #expect(sizes == [CGSize(width: 1, height: 2), CGSize(width: 1, height: 2)])
            }

            private static let sidewaysTIFF: Data = {
                /// An entry of the directory, with a value of 16 bits.
                func entry(_ tag: UInt8, _ value: UInt8) -> [UInt8] { [tag, 1, 3, 0, 1, 0, 0, 0, value, 0, 0, 0] }
                // The width, height, bits for each sample, compression, photometric interpretation,
                // offset of the pixels, orientation, samples for each pixel, rows, and number of bytes
                let entries: [(tag: UInt8, value: UInt8)] = [
                    (0, 2), (1, 1), (2, 8), (3, 1), (6, 1), (17, 8), (18, 6), (21, 1), (22, 1), (23, 2),
                ]
                let header: [UInt8] = [0x49, 0x49, 42, 0, 10, 0, 0, 0]
                let directory = entries.flatMap { entry($0.tag, $0.value) }
                return Data(header + [0x20, 0x60] + [UInt8(entries.count), 0] + directory + [0, 0, 0, 0])
            }()

            private func load(_ urls: [URL], keepingIn store: Locked<[URL: Data]>, limit: Int = 1_000) async throws {
                let input = MLXLMCommon.UserInput(chat: [.user("Look.", images: urls.map { .url($0) })])
                let images = try await input.loadingWebImages(keepingIn: store, limit: limit).images
                #expect(images.count == urls.count)
            }

            @Test func anAddressIsLoadedOnceWhileThePromptHasIt() async throws {
                let server = try LoopbackServer(Self.found)
                defer { server.stop() }
                let (first, second) = (server.url.appendingPathComponent("1"), server.url.appendingPathComponent("2"))
                let store = Locked<[URL: Data]>([:])

                try await load([first, first], keepingIn: store)
                try await load([first, second], keepingIn: store)
                #expect(server.requests.map(\.path) == ["/1", "/2"])

                // The first image has left the conversation.
                try await load([second], keepingIn: store)
                #expect(store.withLock { Array($0.keys) } == [second])
                try await load([first, second], keepingIn: store)
                #expect(server.requests.map(\.path) == ["/1", "/2", "/1"])
            }

            @Test func anotherAttemptLoadsOnlyWhatIsMissing() async throws {
                let server = try LoopbackServer(Self.found)
                defer { server.stop() }
                let missing = try LoopbackServer(.partial(contentLength: 2, body: "{}"))
                defer { missing.stop() }
                let store = Locked<[URL: Data]>([:])

                for _ in 0 ..< 2 {
                    await #expect(throws: (any Error).self) {
                        try await load([server.url, missing.url], keepingIn: store)
                    }
                }

                #expect(server.requests.count == 1)
                #expect(missing.requests.count == 2)
            }

            private static func response(_ fields: String, _ body: Data) -> (fields: String, body: Data) {
                ("Content-Type: image/gif\r\n" + fields, body)
            }

            /// Neither response ends with an error, and an image without its last byte can be decoded.
            @Test(arguments: [false, true])
            func aCutOffImageIsLoadedAgain(isChunked: Bool) async throws {
                let gif = Data(Self.gif.utf8)
                let cut = gif.dropLast()
                let chunk = Data("\(String(cut.count, radix: 16))\r\n".utf8) + cut + Data("\r\n".utf8)
                let server = try LoopbackServer(
                    .closing([
                        isChunked ? Self.response("Transfer-Encoding: chunked\r\n", chunk) : Self.response("", cut),
                        Self.response("Content-Length: \(gif.count)\r\n", gif),
                    ])
                )
                defer { server.stop() }
                let store = Locked<[URL: Data]>([:])

                try await load([server.url, server.url], keepingIn: store)
                #expect(server.requests.count == 1)
                #expect(store.withLock { $0 }.isEmpty)

                for _ in 0 ..< 2 { try await load([server.url], keepingIn: store) }
                #expect(server.requests.count == 2)
                #expect(store.withLock { Array($0.values) } == [gif])
            }

            /// The length of a compressed response is that of the compressed data.
            @Test func aCompressedImageIsKept() async throws {
                let gif = Data(Self.gif.utf8)
                // A gzip header, one stored block, the checksum, and the size.
                let size = [UInt8(gif.count), 0]
                let checksum: [UInt8] = [0xD3, 0x2F, 0xD2, 0x49]
                let body =
                    Data([0x1F, 0x8B, 8, 0, 0, 0, 0, 0, 0, 0xFF, 1] + size + size.map { ~$0 }) + gif
                    + Data(checksum + size + [0, 0])
                let server = try LoopbackServer(
                    .closing([
                        Self.response("Content-Encoding: gzip\r\nContent-Length: \(body.count)\r\n", body)
                    ])
                )
                defer { server.stop() }
                let store = Locked<[URL: Data]>([:])

                for _ in 0 ..< 2 { try await load([server.url], keepingIn: store) }

                #expect(server.requests.count == 1)
                #expect(store.withLock { Array($0.values) } == [gif])
            }

            @Test func imagesPastTheLimitArentKept() async throws {
                let server = try LoopbackServer(Self.found)
                defer { server.stop() }
                let (first, second) = (server.url.appendingPathComponent("1"), server.url.appendingPathComponent("2"))
                let store = Locked<[URL: Data]>([:])

                for _ in 0 ..< 2 { try await load([first, second], keepingIn: store, limit: Self.gif.utf8.count) }

                #expect(store.withLock { Array($0.keys) } == [first])
                #expect(server.requests.map(\.path) == ["/1", "/2", "/2"])
            }
        #endif
    }
#endif
