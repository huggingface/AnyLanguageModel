import Foundation

/// A local image file, read so that its data goes to a hosted provider, which can't read a file URL.
struct LocalImageFile {
    let data: Data
    let mimeType: String

    /// Reads the image at `url`, whose extension gives its type.
    ///
    /// Throws if `provider` doesn't accept the type, or if the file can't be read.
    init(contentsOf url: URL, accepting mimeTypes: Set<String>, provider: String) throws {
        guard let mimeType = toolOutputImageMIMEType(forPathExtension: url.pathExtension),
            mimeTypes.contains(mimeType)
        else {
            throw LocalImageFileError.unsupportedType(
                fileName: url.lastPathComponent,
                provider: provider,
                mimeTypes: mimeTypes.sorted()
            )
        }
        self.mimeType = mimeType
        self.data = try Data(contentsOf: url)
    }

    /// The image as a `data:` URL.
    var dataURL: String { "data:\(mimeType);base64,\(data.base64EncodedString())" }

    /// The types that OpenAI's APIs accept.
    static let openAITypes: Set<String> = ["image/png", "image/jpeg", "image/gif", "image/webp"]

    /// The types that Gemini accepts.
    static let geminiTypes: Set<String> = ["image/png", "image/jpeg", "image/webp", "image/heic", "image/heif"]
}

enum LocalImageFileError: LocalizedError {
    case unsupportedType(fileName: String, provider: String, mimeTypes: [String])

    var errorDescription: String? {
        switch self {
        case .unsupportedType(let fileName, let provider, let mimeTypes):
            "\(provider) accepts images of the types \(mimeTypes.joined(separator: ", ")), "
                + "and the extension of \(fileName) isn't for one of them."
        }
    }
}
