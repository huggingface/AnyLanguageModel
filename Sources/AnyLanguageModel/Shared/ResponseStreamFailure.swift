import Foundation

/// The `error` object of a failed response,
/// which the OpenAI Responses API and Open Responses send with a `code` and a `message`.
///
/// A missing or malformed `code` or `message` becomes `nil`
/// so the failure is still reported.
struct ResponseStreamFailure: Decodable, Sendable, Equatable {
    var code: String?
    var message: String?
    /// OpenRouter's own code, which it sends next to the error in a failed response.
    var errorType: String?

    private enum CodingKeys: String, CodingKey { case code, message }

    init(from decoder: any Decoder) throws {
        let container = try? decoder.container(keyedBy: CodingKeys.self)
        self.code = try? container?.decodeIfPresent(String.self, forKey: .code)
        self.message = try? container?.decodeIfPresent(String.self, forKey: .message)
    }
}

/// The response in a `response.failed` streaming event.
///
/// A malformed part becomes `nil` so the failure is still reported.
struct FailedResponse: Decodable, Sendable {
    let error: ResponseStreamFailure?
    let usage: ResponsesUsage?

    private enum CodingKeys: String, CodingKey {
        case error, usage
        case errorType = "error_type"
    }

    init(from decoder: any Decoder) throws {
        let container = try? decoder.container(keyedBy: CodingKeys.self)
        var error = try? container?.decodeIfPresent(ResponseStreamFailure.self, forKey: .error)
        error?.errorType = try? container?.decodeIfPresent(String.self, forKey: .errorType)
        self.error = error
        self.usage = try? container?.decodeIfPresent(ResponsesUsage.self, forKey: .usage)
    }
}

/// The `incomplete_details` object of a Responses API response,
/// which is `null` unless the response is incomplete.
struct ResponsesIncompleteDetails: Decodable, Sendable {
    let reason: String?
}

/// Why a Responses API response is incomplete, or `nil` if it doesn't say that it is.
func responsesCutOffReason(status: String?, details: ResponsesIncompleteDetails?) -> String? {
    details?.reason ?? (status == "incomplete" ? status : nil)
}

/// Describes a failed Responses API response for an error description.
func streamFailureDescription(code: String?, message: String?) -> String {
    switch (code, message) {
    case let (code?, message?): return "The response failed (\(code)): \(message)"
    case let (code?, nil): return "The response failed (\(code))"
    case let (nil, message?): return "The response failed: \(message)"
    case (nil, nil): return "The response failed"
    }
}
