import Foundation

/// Returns the form of an image's MIME type that hosted providers accept.
///
/// The names of types have no case, and parameters can follow them, as in `Image/PNG; charset=binary`.
/// `image/jpg` isn't a registered type, but many apps and servers use it for `image/jpeg`.
/// Providers compare the type exactly, so a request sends this form.
/// The transcript keeps the type that the app gave.
func normalizedImageMIMEType(_ mimeType: String) -> String {
    let name = mimeType.prefix { $0 != ";" }.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    return name == "image/jpg" ? "image/jpeg" : name
}
