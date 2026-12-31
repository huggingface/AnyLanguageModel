import Foundation
import HTTPTypes

/// The error for a request that doesn't fit in the model's context.
///
/// Every model makes its context-size error here.
///
/// - Parameters:
///   - tokenCount: The number of tokens in the prompt, if it's known.
///   - contextSize: The number of tokens that the context holds, if it's known.
///   - details: What the provider or model reported.
func contextSizeError(
    tokenCount: Int? = nil,
    contextSize: Int? = nil,
    details: String? = nil
) -> LanguageModelSession.GenerationError {
    let summary =
        if let tokenCount, let contextSize {
            "The prompt has \(tokenCount) tokens, and the model's context holds \(contextSize)."
        } else {
            "The request doesn't fit in the model's context."
        }
    return .exceededContextWindowSize(
        .init(debugDescription: [summary, details].compactMap { $0 }.joined(separator: " "))
    )
}

/// Throws a context-size error if the prompt leaves no room in the context for a response.
func requireRoomForResponse(promptTokenCount: Int, contextSize: Int) throws {
    guard promptTokenCount < contextSize else {
        throw contextSizeError(tokenCount: promptTokenCount, contextSize: contextSize)
    }
}

// MARK: - Providers

extension HTTPTransportError {
    /// A context-size error with this error's description, which has the status and the body,
    /// or `nil` if the provider doesn't say that the request is too long for the model.
    var asContextSizeError: LanguageModelSession.GenerationError? {
        guard let status = response?.status, let body,
            // An error event comes in a successful response, and Claude on Vertex AI also uses 413.
            status.kind == .successful || status.code == 400 || status.code == 413,
            let json = try? JSONDecoder().decode(JSONValue.self, from: body),
            saysRequestIsTooLong(json)
        else { return nil }
        return contextSizeError(details: description)
    }
}

extension ResponseStreamFailure {
    /// A context-size error with this failure's code and message,
    /// or `nil` if the failure doesn't say that the request is too long for the model.
    var asContextSizeError: (any Error)? {
        guard isContextSizeCode(code) || isContextSizeCode(errorType) || isContextSizeMessage(message) else {
            return nil
        }
        return contextSizeError(details: streamFailureDescription(code: code, message: message))
    }
}

/// Whether the body of a provider's error says that the request is too long for the model.
private func saysRequestIsTooLong(_ json: JSONValue) -> Bool {
    // Gemini puts the error in an array when a stream doesn't use server-sent events.
    if let first = json.arrayValue?.first { return saysRequestIsTooLong(first) }
    guard let object = json.objectValue else { return false }
    if let text = object["error"]?.stringValue {
        // Ollama 0.30 to 0.40.3 sends llama-server's body as a string.
        if text.hasPrefix("{"), let nested = try? JSONDecoder().decode(JSONValue.self, from: Data(text.utf8)) {
            return saysRequestIsTooLong(nested)
        }
        return isContextSizeMessage(text)
    }
    // vLLM before 0.11, SGLang, and Mistral send the error's fields at the top level.
    let error = object["error"]?.objectValue ?? object
    // OpenRouter gives its own code as `error_type`.
    return isContextSizeCode(error["code"]?.stringValue)
        || isContextSizeCode(error["type"]?.stringValue)
        || isContextSizeCode(error["error_type"]?.stringValue)
        || isContextSizeCode(error["metadata"]?.objectValue?["error_type"]?.stringValue)
        || isContextSizeMessage(error["message"]?.stringValue)
}

/// Whether a code says that a request is too long for the model: OpenAI's, or llama-server's.
private func isContextSizeCode(_ code: String?) -> Bool {
    code == "context_length_exceeded" || code == "exceed_context_size_error"
}

/// Whether a provider's message says that a request is too long for the model.
///
/// The message must start with a known text, because an error can quote the prompt,
/// and because other errors also name a limit, such as that of the output or of the request's bytes.
private func isContextSizeMessage(_ message: String?) -> Bool {
    guard let message else { return false }
    let words = message.lowercased().split(whereSeparator: \.isWhitespace).joined(separator: " ")
    var text = ""
    for character in words {
        let isDigit = character.isASCII && character.isNumber
        if !isDigit || text.last != "#" { text.append(isDigit ? "#" : character) }
    }
    return contextSizeMessages.contains { text.hasPrefix($0) }
}

/// The starts of the messages for a request that is too long for the model, in lowercase, with `#` for each number.
///
/// llama-server's "Context size has been exceeded." isn't one of them:
/// it goes to every request that shares a full cache, also to a short one.
private let contextSizeMessages = [
    // Anthropic, and with `max_tokens` for models before Claude 4.5
    "prompt is too long",
    "input length and `max_tokens` exceed context limit",
    // Gemini
    "the input token count exceeds the maximum number of tokens allowed",
    "the input token count (#) exceeds the maximum number of tokens allowed",
    "unable to submit request because the input token count is # but",
    // OpenAI, through a proxy that replaces the code
    "your input exceeds the context window of this model",
    // OpenAI, vLLM, and DeepSeek
    "this model's maximum context length is # tokens. however, ",
    // vLLM
    "'max_tokens' or 'max_completion_tokens' is too large: #. this model's maximum context length is # tokens",
    "the decoder prompt (length #) is longer than the maximum model length of #",
    "the decoder prompt (length #) plus the number of requested output tokens",
    "the engine prompt length # exceeds the max_model_len #",
    // SGLang
    "input length (# tokens) exceeds the maximum allowed length (# tokens)",
    "requested token count exceeds the model's maximum context length",
    "the input (# tokens) is longer than the model's context length",
    "multimodal prompt is too long after expanding multimodal tokens",
    // llama-server, and Ollama, which leaves out its code
    "request (# tokens) exceeds the available context size",
    "the request exceeds the available context size",
    // LM Studio
    "the number of tokens to keep from the initial prompt is greater than the context length",
    "<lm studio error> trying to keep the first # tokens when context the overflows",
    // Ollama
    "the prompt is longer than the context length currently available to the model",
    "the input length exceeds the context length",
    "input length (# tokens) exceeds the model's maximum context length",
    // Ollama's cloud, and Fireworks for the first one
    "the prompt is too long: #, model maximum context length: #",
    "prompt too long; exceeded max context length by # tokens",
    // OpenRouter
    "this endpoint's maximum context length is # tokens. however, ",
    // Mistral
    "prompt contains # tokens and # draft tokens, too large for model with # maximum context length",
    // xAI
    "this model's maximum prompt length is # but the request contains # tokens",
]
