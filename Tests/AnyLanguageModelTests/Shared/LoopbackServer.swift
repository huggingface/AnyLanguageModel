import Foundation

#if canImport(Glibc)
    import Glibc
#elseif canImport(Darwin)
    import Darwin
#endif

/// A server on the loopback interface that answers every connection the same way, and then says
/// nothing more: for what a client does while a provider is slow, stops partway,
/// or redirects a request.
final class LoopbackServer: @unchecked Sendable {
    enum Answer {
        /// Nothing at all: the response never starts.
        case silence
        /// A response's head, and this much of its body, out of a longer one.
        case partial(contentLength: Int, body: String)
        /// A whole response whose body is `chunks`, with a pause of `interval` seconds before each
        /// one but the first.
        case slow(chunks: [String], interval: TimeInterval)
        /// A whole response with this status and content type, whose body arrives in `chunks`.
        case whole(status: Int, contentType: String, chunks: [String])
        /// For each request, the header fields and body of its own response, and then the end of the connection.
        ///
        /// The last one is also for each request after it.
        case closing([(fields: String, body: Data)])
        /// A redirect to `location` for the first request, and `next` for each one after it.
        indirect case redirectThen(status: Int, location: String, next: Answer)
        /// A redirect to `location` for the first request, and `{}` for each one after it.
        case redirect(status: Int, location: String)
        /// A redirect like ``redirect(status:location:)``, with a body that doesn't end.
        case unfinishedRedirect(status: Int, location: String)
        /// A redirect to `location` for every request.
        case redirects(status: Int, location: String)
    }

    /// A request as the server read it, with its header names in lowercase.
    struct Request: Sendable {
        var method: String
        var path: String
        var headerFields: [String: String]
        var body: String
    }

    let port: UInt16
    private let socket: Int32
    private let answer: Answer
    private let lock = NSLock()
    private var connections: [Int32] = []
    private var received: [Request] = []
    private var isStopped = false

    init(_ answer: Answer) throws {
        self.answer = answer
        let fd = Self.makeSocket()
        socket = fd
        var address = Self.address(port: 0)
        var bound = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard bound == 0, listen(fd, 16) == 0 else { throw POSIXError(.EADDRNOTAVAIL) }
        var length = socklen_t(MemoryLayout<sockaddr_in>.size)
        bound = withUnsafeMutablePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { getsockname(fd, $0, &length) }
        }
        port = UInt16(bigEndian: address.sin_port)
        let thread = Thread { [self] in serve() }
        thread.start()
    }

    private static func makeSocket() -> Int32 {
        #if canImport(Glibc)
            Glibc.socket(AF_INET, Int32(SOCK_STREAM.rawValue), 0)
        #else
            Darwin.socket(AF_INET, SOCK_STREAM, 0)
        #endif
    }

    private static func address(port: UInt16) -> sockaddr_in {
        var address = sockaddr_in()
        #if canImport(Darwin)
            address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        #endif
        address.sin_family = sa_family_t(AF_INET)
        address.sin_addr.s_addr = inet_addr("127.0.0.1")
        address.sin_port = port.bigEndian
        return address
    }

    var url: URL { URL(string: "http://127.0.0.1:\(port)/")! }

    /// The requests read so far, in order.
    var requests: [Request] { lock.withLock { received } }

    private func serve() {
        // Only this thread closes the sockets: once one is closed, another server can get its number.
        defer {
            for connection in connections { close(connection) }
            close(socket)
        }
        while true {
            let connection = accept(socket, nil, nil)
            guard connection >= 0 else { return }
            let isStopped = lock.withLock {
                connections.append(connection)
                return self.isStopped
            }
            guard !isStopped else { return }
            let request = readRequest(from: connection)
            let count = lock.withLock {
                if let request { received.append(request) }
                return received.count
            }
            let isFirst = count <= 1
            var answer = answer
            if case .redirectThen(let status, let location, let next) = answer {
                answer = isFirst ? .redirects(status: status, location: location) : next
            }
            switch answer {
            case .silence, .redirectThen:
                break
            case .partial(let contentLength, let body):
                respond(on: connection, "200 OK", contentLength: contentLength, body: body)
            case .slow(let chunks, let interval):
                respond(
                    on: connection,
                    "200 OK",
                    contentLength: chunks.reduce(0) { $0 + $1.utf8.count },
                    body: chunks.first ?? ""
                )
                for chunk in chunks.dropFirst() {
                    Thread.sleep(forTimeInterval: interval)
                    write(chunk, to: connection)
                }
            case .whole(let status, let contentType, let chunks):
                write(
                    "HTTP/1.1 \(status) Status\r\nContent-Type: \(contentType)\r\nTransfer-Encoding: chunked\r\n\r\n",
                    to: connection
                )
                for chunk in chunks {
                    write("\(String(chunk.utf8.count, radix: 16))\r\n\(chunk)\r\n", to: connection)
                    Thread.sleep(forTimeInterval: 0.01)
                }
                write("0\r\n\r\n", to: connection)
            case .closing(let responses):
                let response = responses[min(max(count, 1), responses.count) - 1]
                write("HTTP/1.1 200 OK\r\n\(response.fields)Connection: close\r\n\r\n", to: connection)
                write(response.body, to: connection)
                shutdown(connection, Int32(SHUT_WR))
            case .redirect(let status, let location) where isFirst,
                .redirects(let status, let location):
                let fields = "Location: \(location)\r\n"
                respond(on: connection, "\(status) Redirect", fields: fields, contentLength: 0, body: "")
            case .unfinishedRedirect(let status, let location) where isFirst:
                write(
                    "HTTP/1.1 \(status) Redirect\r\nLocation: \(location)\r\n"
                        + "Transfer-Encoding: chunked\r\n\r\n5\r\nmoved\r\n",
                    to: connection
                )
            case .redirect, .unfinishedRedirect:
                respond(on: connection, "200 OK", contentLength: 2, body: "{}")
            }
        }
    }

    private func respond(
        on connection: Int32,
        _ status: String,
        fields: String = "",
        contentLength: Int,
        body: String
    ) {
        // Each request is read from a connection of its own.
        let head =
            "HTTP/1.1 \(status)\r\nContent-Type: application/json\r\nConnection: close\r\n"
            + "\(fields)Content-Length: \(contentLength)\r\n\r\n"
        write(head + body, to: connection)
    }

    /// Writes `text`, without a signal that ends the process if the client has closed the connection.
    private func write(_ text: String, to connection: Int32) {
        write(Data(text.utf8), to: connection)
    }

    private func write(_ bytes: Data, to connection: Int32) {
        #if canImport(Glibc)
            _ = bytes.withUnsafeBytes { send(connection, $0.baseAddress, $0.count, Int32(MSG_NOSIGNAL)) }
        #else
            var isOn: Int32 = 1
            setsockopt(connection, SOL_SOCKET, SO_NOSIGPIPE, &isOn, socklen_t(MemoryLayout<Int32>.size))
            _ = bytes.withUnsafeBytes { Darwin.write(connection, $0.baseAddress, $0.count) }
        #endif
    }

    /// Whether the client has closed its first connection.
    var isDisconnected: Bool {
        lock.withLock {
            guard let connection = connections.first else { return false }
            var byte: UInt8 = 0
            let count = recv(connection, &byte, 1, Int32(MSG_PEEK) | Int32(MSG_DONTWAIT))
            return count == 0 || (count < 0 && errno == ECONNRESET)
        }
    }

    /// Reads a request's head, and as much body as its `Content-Length` says,
    /// or returns `nil` when the connection ends before the head does.
    private func readRequest(from connection: Int32) -> Request? {
        var data = Data()
        var buffer = [UInt8](repeating: 0, count: 65536)
        func readMore() -> Bool {
            let count = read(connection, &buffer, buffer.count)
            guard count > 0 else { return false }
            data.append(contentsOf: buffer[..<count])
            return true
        }

        let separator = Data("\r\n\r\n".utf8)
        while data.range(of: separator) == nil {
            guard readMore() else { return nil }
        }
        guard let end = data.range(of: separator) else { return nil }
        let lines = String(decoding: data[..<end.lowerBound], as: UTF8.self).components(separatedBy: "\r\n")
        let requestLine = lines[0].split(separator: " ")
        guard requestLine.count >= 2 else { return nil }
        var headerFields: [String: String] = [:]
        for line in lines.dropFirst() {
            guard let colon = line.firstIndex(of: ":") else { continue }
            headerFields[line[..<colon].lowercased()] =
                line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
        }
        let length = headerFields["content-length"].flatMap(Int.init) ?? 0
        while data.count - end.upperBound < length, readMore() {}
        return Request(
            method: String(requestLine[0]),
            path: String(requestLine[1]),
            headerFields: headerFields,
            body: String(decoding: data[end.upperBound...], as: UTF8.self)
        )
    }

    func stop() {
        lock.withLock {
            isStopped = true
            // Ends a read that the server's thread waits in, without a signal if it writes instead.
            for connection in connections { shutdown(connection, Int32(SHUT_RD)) }
        }
        // Ends an `accept` that it waits in.
        let connection = Self.makeSocket()
        var address = Self.address(port: port)
        _ = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                connect(connection, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        close(connection)
    }
}
