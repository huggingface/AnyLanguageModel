import Foundation

/// A local image file, read so that its data goes to a hosted provider, which can't read a file URL.
struct LocalImageFile {
    let data: Data
    let mimeType: String

    /// Reads the image at `url`, whose extension gives its type.
    ///
    /// Throws if `provider` doesn't accept the type, or if the file can't be read.
    init(contentsOf url: URL, accepting mimeTypes: Set<String>, provider: String) throws {
        // `file://photo.jpg` has no path, because `photo.jpg` is the host.
        let hasPath = !["", "/"].contains(url.path)
        let fileName = hasPath ? url.lastPathComponent : url.host ?? url.absoluteString
        let pathExtension = hasPath ? url.pathExtension : URL(fileURLWithPath: fileName).pathExtension
        guard let mimeType = toolOutputImageMIMEType(forPathExtension: pathExtension),
            mimeTypes.contains(mimeType)
        else {
            throw LocalImageFileError.unsupportedType(
                fileName: fileName,
                provider: provider,
                mimeTypes: mimeTypes.sorted()
            )
        }
        self.mimeType = mimeType
        do {
            self.data = try Data(contentsOf: url)
        } catch {
            throw LocalImageFileError.unreadable(
                fileName: fileName,
                provider: provider,
                underlyingError: error
            )
        }
    }

    /// The URL to send to an OpenAI-compatible API for the image at `url`:
    /// a `data:` URL for a local file, and otherwise `url` itself.
    ///
    /// A server other than OpenAI's can read files of its own from a `file:` URL,
    /// such as `file://photo.jpg` for llama-server's `--media-path`.
    /// So if this process can't send the file's data, such a server gets the URL,
    /// and only a request to OpenAI throws an error.
    ///
    /// Call this only for an image that the request sends.
    /// A transcript can name a file that no longer exists in an entry whose images aren't sent.
    static func sendableURL(for url: String, provider: String, baseURL: URL) throws -> String {
        guard let fileURL = URL(string: url), fileURL.isFileURL else { return url }
        // OpenAI also has regional hosts, such as `eu.api.openai.com`, and a host can end with a dot.
        let isOpenAI = [".api.openai.com", ".api.openai.com."]
            .contains(where: ".\(baseURL.host ?? "")".lowercased().hasSuffix)
        // In `file://photos/house.jpg`, `photos` is the host, which Foundation ignores to read `/house.jpg`.
        if !isOpenAI, let host = fileURL.host, !["", "localhost"].contains(host) { return url }
        do {
            let file = try LocalImageFile(contentsOf: fileURL, accepting: openAITypes, provider: provider)
            return "data:\(file.mimeType);base64,\(file.data.base64EncodedString())"
        } catch {
            if isOpenAI { throw error }
            return url
        }
    }

    /// The types that OpenAI's APIs accept.
    static let openAITypes: Set<String> = ["image/png", "image/jpeg", "image/gif", "image/webp"]

    /// The types that Gemini accepts.
    static let geminiTypes: Set<String> = ["image/png", "image/jpeg", "image/webp", "image/heic", "image/heif"]
}

enum LocalImageFileError: LocalizedError {
    case unsupportedType(fileName: String, provider: String, mimeTypes: [String])
    /// The underlying error doesn't name the file on every platform.
    case unreadable(fileName: String, provider: String, underlyingError: any Error)

    var errorDescription: String? {
        switch self {
        case .unsupportedType(let fileName, let provider, let mimeTypes):
            "\(provider) accepts images of the types \(mimeTypes.joined(separator: ", ")), "
                + "and the extension of \(fileName) isn't for one of them."
        case .unreadable(let fileName, let provider, let underlyingError):
            "The image file \(fileName) can't be read to send it to \(provider): "
                + underlyingError.localizedDescription
        }
    }
}
