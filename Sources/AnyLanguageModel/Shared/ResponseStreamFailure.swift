import Foundation

/// The error details of a `response.failed` streaming event.
///
/// The OpenAI Responses API and Open Responses send the failed response
/// with an `error` object that has a `code` and a `message`.
struct ResponseStreamFailure: Sendable, Equatable {
    var code: String?
    var message: String?

    private enum ResponseKeys: String, CodingKey { case error }
    private enum ErrorKeys: String, CodingKey { case code, message }

    /// Reads the error details from the response under `key`.
    ///
    /// Returns `nil` when the event has no response or the response has no error object.
    /// A missing or malformed `code` or `message` becomes `nil`
    /// so the failure is still reported.
    init?<Key: CodingKey>(from container: KeyedDecodingContainer<Key>, forKey key: Key) {
        guard let response = try? container.nestedContainer(keyedBy: ResponseKeys.self, forKey: key),
            let error = try? response.nestedContainer(keyedBy: ErrorKeys.self, forKey: .error)
        else {
            return nil
        }
        self.code = try? error.decodeIfPresent(String.self, forKey: .code)
        self.message = try? error.decodeIfPresent(String.self, forKey: .message)
    }
}

/// The `incomplete_details` object of a Responses API response,
/// which is `null` unless the response is incomplete.
struct ResponsesIncompleteDetails: Decodable, Sendable {
    let reason: String?
}

/// Describes a `response.failed` event for an error description.
func streamFailureDescription(code: String?, message: String?) -> String {
    failureDescription("The response failed while streaming", code: code, message: message)
}

/// Describes a response with the status `failed` for an error description.
func responseFailureDescription(code: String?, message: String?) -> String {
    failureDescription("The response failed", code: code, message: message)
}

/// Describes a response that ended before it had any text, for an error description.
func incompleteResponseDescription(reason: String?) -> String {
    let summary = "The response ended before the model wrote an answer"
    return reason.map { "\(summary): \($0)" } ?? summary
}

private func failureDescription(_ summary: String, code: String?, message: String?) -> String {
    summary + (code.map { " (\($0))" } ?? "") + (message.map { ": \($0)" } ?? "")
}
