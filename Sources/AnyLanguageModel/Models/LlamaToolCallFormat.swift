import Foundation

/// The tool-calling syntax a GGUF model was trained on, detected from its
/// embedded chat template.
///
/// `llama_chat_apply_template` renders chat messages but has no parameter for
/// tool definitions, so tool support is implemented at this layer: definitions
/// are rendered into the system prompt, past tool turns are replayed in the
/// model's native markup, and calls are parsed back out of generated text.
enum LlamaToolCallFormat: Sendable, Equatable {
    /// Hermes-style JSON calls, used by Qwen 2.5/3 and many community fine-tunes:
    /// `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`.
    case hermesJSON

    /// Qwen 3.5 XML calls:
    /// `<tool_call><function=name><parameter=key>value</parameter></function></tool_call>`.
    case qwenXML

    /// Gemma 4 canonical calls:
    /// `<|tool_call>call:name{key:value}<tool_call|>`, with `<|"|>`-quoted strings.
    case gemma

    /// MiniCPM5 XML calls, written without a `<tool_call>` wrapper:
    /// `<function name="name"><param name="key">value</param></function>`.
    case functionXML

    /// Detects the format from a model's embedded chat template text.
    /// Unrecognized templates fall back to the Hermes JSON convention.
    static func detect(template: String?) -> LlamaToolCallFormat {
        guard let template else { return .hermesJSON }
        if template.contains("<|turn>") { return .gemma }
        if template.contains("<function=") { return .qwenXML }
        if template.contains("<function name=") { return .functionXML }
        return .hermesJSON
    }

    /// The marker that ends a complete tool-call block in generated text.
    ///
    /// Generation stops at the first terminator, so each round of a tool
    /// exchange carries exactly one call. Models that want several calls
    /// issue them across consecutive rounds, each with its own output.
    var callTerminator: String {
        switch self {
        case .hermesJSON, .qwenXML: return "</tool_call>"
        case .gemma: return "<tool_call|>"
        case .functionXML: return "</function>"
        }
    }

    /// Whether generated text has just completed a tool call,
    /// so that generation stops.
    ///
    /// Call this method after each token. It looks for the terminator
    /// only near the end of the text.
    func endsCall(in text: String) -> Bool {
        guard text.suffix(callTerminator.count + 8).contains(callTerminator) else { return false }
        guard self == .functionXML else { return true }
        // The terminator can also be part of a CDATA value.
        return functionXMLBlock(in: text[...]) != nil
    }

    /// The marker that starts a tool-call block in generated text.
    var callStartMarker: String {
        switch self {
        case .hermesJSON, .qwenXML: return "<tool_call>"
        case .gemma: return "<|tool_call>"
        case .functionXML: return "<function"
        }
    }

    /// Finds the first marker that starts a tool-call block.
    private func callStartRange(in text: Substring) -> Range<Substring.Index>? {
        guard self == .functionXML else { return text.range(of: callStartMarker) }
        var remainder = text
        while let start = remainder.range(of: callStartMarker) {
            remainder = remainder[start.upperBound...]
            if Self.startsAtTagBoundary(remainder) { return start }
        }
        return nil
    }

    /// Whether a tag name ends where the text starts,
    /// so that `<function` doesn't match `<functional>`.
    private static func startsAtTagBoundary(_ text: Substring) -> Bool {
        guard let next = text.first else { return false }
        return next.isWhitespace || next == ">" || next == "/"
    }

    /// The call markup to keep in generated text while tools are active
    /// when a vocabulary marks it as control tokens,
    /// which llama.cpp otherwise renders as empty text.
    var controlPieces: Set<String> {
        switch self {
        case .hermesJSON, .qwenXML: return [callStartMarker, callTerminator]
        case .gemma: return []
        case .functionXML: return [callStartMarker, callTerminator, "<param", "</param>"]
        }
    }

    /// Markers that open a Gemma 4 thought channel. The canonical template
    /// writes `<|channel>`, but deployed quantizations have been observed
    /// emitting `<|channel|>`, so both spellings are recognized.
    static let gemmaChannelOpenMarkers = ["<|channel>", "<|channel|>"]

    /// The marker that closes a Gemma 4 thought channel.
    static let gemmaChannelCloseMarker = "<channel|>"

    /// Removes Gemma 4 thought-channel spans from generated text. Thinking is
    /// opt-in via `<|think|>`, but the model volunteers thought channels
    /// anyway; the canonical template ships a `strip_thinking` macro for the
    /// same reason. A span left unclosed at the end of the text is removed
    /// through the end.
    static func stripGemmaThoughtChannels(from text: String) -> String {
        var result = ""
        var remainder = Substring(text)
        while let open = earliestRange(of: gemmaChannelOpenMarkers, in: remainder) {
            result += remainder[..<open.lowerBound]
            let afterOpen = remainder[open.upperBound...]
            if let close = afterOpen.range(of: gemmaChannelCloseMarker) {
                remainder = afterOpen[close.upperBound...]
            } else {
                remainder = Substring("")
            }
        }
        result += remainder
        return result
    }

    private static func earliestRange(
        of markers: [String],
        in text: Substring
    ) -> Range<Substring.Index>? {
        var earliest: Range<Substring.Index>?
        for marker in markers {
            if let range = text.range(of: marker),
                earliest == nil || range.lowerBound < earliest!.lowerBound
            {
                earliest = range
            }
        }
        return earliest
    }

    /// The portion of partially generated text that is safe to show while
    /// streaming: completed thought channels are removed (Gemma only), text
    /// from a tool-call start onward is withheld when tools are active, and a
    /// trailing partial match of either marker is held back until the next
    /// token confirms or breaks it.
    ///
    /// At the end of a round, function XML text that turned out not to be
    /// a call is shown, as ``parseToolCalls(in:)`` returns it.
    func streamingVisibleText(
        in raw: String,
        withholdToolCalls: Bool,
        holdPartialMarkers: Bool = true
    ) -> String {
        var text = raw
        if self == .gemma {
            text = Self.stripGemmaThoughtChannels(from: text)
        }
        if withholdToolCalls, !holdPartialMarkers, self == .functionXML {
            return parseToolCalls(in: text).visibleText
        }
        if withholdToolCalls, let range = callStartRange(in: text[...]) {
            text = String(text[..<range.lowerBound])
        }
        // Once a round has ended, a trailing marker prefix is real output,
        // so release it rather than hold it back.
        guard holdPartialMarkers else { return text }
        var candidates: [String] = []
        if withholdToolCalls {
            candidates.append(callStartMarker)
        }
        if self == .gemma {
            candidates.append(contentsOf: Self.gemmaChannelOpenMarkers)
        }
        var cut = 0
        for marker in candidates {
            // A complete marker can still be here, waiting for its tag boundary.
            let maxLength = min(marker.count, text.count)
            guard maxLength > 0 else { continue }
            for length in stride(from: maxLength, through: 1, by: -1)
            where text.hasSuffix(String(marker.prefix(length))) {
                cut = max(cut, length)
                break
            }
        }
        if cut > 0 {
            text.removeLast(cut)
        }
        return text
    }
}

/// A tool definition rendered into the system prompt.
struct LlamaToolDefinition {
    let name: String
    let description: String
    let parameters: [String: JSONValue]?
}

/// A tool call parsed out of generated text.
struct LlamaParsedToolCall: Equatable {
    let name: String
    let argumentsJSON: String
}

// MARK: - System prompt rendering

extension LlamaToolCallFormat {
    /// Renders the tool section of the system prompt and merges it with any
    /// existing system text, following each template's own ordering.
    func systemMessage(existingText: String, tools: [LlamaToolDefinition]) throws -> String {
        guard !tools.isEmpty else { return existingText }
        switch self {
        case .hermesJSON:
            let block = hermesToolsBlock(tools: tools)
            return existingText.isEmpty ? block : existingText + "\n\n" + block
        case .qwenXML:
            let block = qwenXMLToolsBlock(tools: tools)
            return existingText.isEmpty ? block : block + "\n\n" + existingText
        case .gemma:
            let declarations = try tools.map { "<|tool>" + (try gemmaDeclaration(for: $0)) + "<tool|>" }.joined()
            return existingText + declarations
        case .functionXML:
            let block = functionXMLToolsBlock(tools: tools)
            return existingText.isEmpty ? block : existingText + "\n\n" + block
        }
    }

    private func functionXMLToolsBlock(tools: [LlamaToolDefinition]) -> String {
        var block = "# Tools\n\n"
        block += "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"
        for tool in tools {
            block += "\n" + toolSpecJSON(tool)
        }
        block += "\n</tools>\n\nTool usage guidelines:\n"
        block +=
            "- You may call zero or more functions. If no function calls are needed, just answer normally "
            + "and do not include any <function ... </function>.\n"
        block += "- When calling a function, return an XML object within <function ... </function> using:\n"
        block += "<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n"
        block +=
            "- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: "
            + "<param name=\"param-name\"><![CDATA[...multi-line value...]]></param>"
        return block
    }

    private func toolSpecJSON(_ tool: LlamaToolDefinition) -> String {
        var function: [String: JSONValue] = [
            "name": .string(tool.name),
            "description": .string(tool.description),
        ]
        if let parameters = tool.parameters {
            function["parameters"] = .object(parameters)
        }
        return llamaJSONString(["type": "function", "function": .object(function)]) ?? "{}"
    }

    private func hermesToolsBlock(tools: [LlamaToolDefinition]) -> String {
        var block = "# Tools\n\n"
        block += "You may call one or more functions to assist with the user query.\n\n"
        block += "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"
        for tool in tools {
            block += "\n" + toolSpecJSON(tool)
        }
        block += "\n</tools>\n\n"
        block +=
            "For each function call, return a json object with function name and arguments within "
            + "<tool_call></tool_call> XML tags:\n<tool_call>\n"
            + "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>"
        return block
    }

    private func qwenXMLToolsBlock(tools: [LlamaToolDefinition]) -> String {
        var block = "# Tools\n\n"
        block += "You have access to the following functions:\n\n<tools>"
        for tool in tools {
            block += "\n" + toolSpecJSON(tool)
        }
        block += "\n</tools>\n\n"
        block += "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
        block += "<tool_call>\n<function=example_function_name>\n"
        block += "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
        block += "<parameter=example_parameter_2>\nThis is the value for the second parameter\n"
        block += "that can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n"
        block += "<IMPORTANT>\nReminder:\n"
        block +=
            "- Function calls MUST follow the specified format: an inner <function=...></function> "
            + "block must be nested within <tool_call></tool_call> XML tags\n"
        block += "- Required parameters MUST be specified\n"
        block +=
            "- You may provide optional reasoning for your function call in natural language "
            + "BEFORE the function call, but NOT after\n"
        block +=
            "- If there is no function call available, answer the question like normal with your "
            + "current knowledge and do not tell the user about function calls\n"
        block += "</IMPORTANT>"
        return block
    }
}

// MARK: - Gemma declaration and argument notation

extension LlamaToolCallFormat {
    enum SchemaRenderingError: Error, Equatable, LocalizedError {
        case unresolvedReference(String)
        case recursiveReference(String)
        case unsupportedComposition(String)

        var errorDescription: String? {
            switch self {
            case .unresolvedReference(let reference):
                return "Gemma tool schema reference '\(reference)' could not be resolved."
            case .recursiveReference(let reference):
                return "Gemma tool schema reference '\(reference)' is recursive and cannot be expanded."
            case .unsupportedComposition(let keyword):
                return "Gemma tool declarations do not support JSON Schema '\(keyword)' compositions."
            }
        }
    }

    /// Gemma declarations cannot carry JSON Schema references. Inline them
    /// before rendering, and reject cycles and unsupported schema compositions.
    private func gemmaResolvedSchema(
        _ schema: [String: JSONValue],
        definitions: [String: [String: JSONValue]],
        resolving: Set<String> = []
    ) throws -> [String: JSONValue] {
        if let reference = schema["$ref"]?.stringValue {
            guard !resolving.contains(reference) else {
                throw SchemaRenderingError.recursiveReference(reference)
            }
            let prefix = "#/$defs/"
            let name = String(reference.dropFirst(prefix.count))
                .replacingOccurrences(of: "~1", with: "/")
                .replacingOccurrences(of: "~0", with: "~")
            guard reference.hasPrefix(prefix), let target = definitions[name] else {
                throw SchemaRenderingError.unresolvedReference(reference)
            }
            var overrides = schema
            overrides.removeValue(forKey: "$ref")
            return try gemmaResolvedSchema(
                target.merging(overrides, uniquingKeysWith: { _, override in override }),
                definitions: definitions,
                resolving: resolving.union([reference])
            )
        }

        for keyword in ["anyOf", "allOf", "oneOf"] where schema[keyword] != nil {
            throw SchemaRenderingError.unsupportedComposition(keyword)
        }

        var resolved = schema
        resolved.removeValue(forKey: "$defs")
        if let properties = schema["properties"]?.objectValue {
            resolved["properties"] = .object(
                try properties.mapValues { property in
                    guard let property = property.objectValue else { return property }
                    return .object(try gemmaResolvedSchema(property, definitions: definitions, resolving: resolving))
                }
            )
        }
        if let items = schema["items"]?.objectValue {
            resolved["items"] = .object(try gemmaResolvedSchema(items, definitions: definitions, resolving: resolving))
        }
        return resolved
    }

    /// Renders one Gemma 4 function declaration:
    /// `declaration:name{description:<|"|>...<|"|>,parameters:{...}}`.
    /// Types are uppercased and strings are quoted with the `<|"|>` token, per
    /// the canonical template's `format_function_declaration` macro.
    fileprivate func gemmaDeclaration(for tool: LlamaToolDefinition) throws -> String {
        var rendered = "declaration:\(tool.name){description:\(gemmaQuote(tool.description))"
        if let parameters = tool.parameters {
            let parameters = try gemmaResolvedSchema(
                parameters,
                definitions: parameters["$defs"]?.objectValue?.compactMapValues(\.objectValue) ?? [:]
            )
            rendered += ",parameters:{"
            var parts: [String] = []
            if let properties = parameters["properties"]?.objectValue, !properties.isEmpty {
                parts.append("properties:{" + gemmaProperties(properties) + "}")
            }
            if let required = parameters["required"]?.arrayValue, !required.isEmpty {
                let items = required.map { gemmaQuote($0.stringValue ?? llamaJSONString($0) ?? "") }.joined(
                    separator: ","
                )
                parts.append("required:[\(items)]")
            }
            if let type = parameters["type"]?.stringValue {
                parts.append("type:\(gemmaQuote(type.uppercased()))")
            }
            rendered += parts.joined(separator: ",") + "}"
        }
        rendered += "}"
        return rendered
    }

    private func gemmaProperties(_ properties: [String: JSONValue]) -> String {
        var parts: [String] = []
        for key in properties.keys.sorted() {
            guard let value = properties[key]?.objectValue else { continue }
            var fields: [String] = []
            if let description = value["description"]?.stringValue {
                fields.append("description:\(gemmaQuote(description))")
            }
            let type = value["type"]?.stringValue?.uppercased() ?? "STRING"
            if type == "STRING", let enumValues = value["enum"]?.arrayValue {
                let items = enumValues.map { gemmaArgument($0) }.joined(separator: ",")
                fields.append("enum:[\(items)]")
            }
            if type == "ARRAY", let items = value["items"]?.objectValue, !items.isEmpty {
                fields.append("items:{" + gemmaArrayItems(items) + "}")
            }
            if type == "OBJECT", let nested = value["properties"]?.objectValue {
                fields.append("properties:{" + gemmaProperties(nested) + "}")
                if let required = value["required"]?.arrayValue, !required.isEmpty {
                    let names = required.map { gemmaQuote($0.stringValue ?? llamaJSONString($0) ?? "") }.joined(
                        separator: ","
                    )
                    fields.append("required:[\(names)]")
                }
            }
            fields.append("type:\(gemmaQuote(type))")
            parts.append("\(key):{" + fields.joined(separator: ",") + "}")
        }
        return parts.joined(separator: ",")
    }

    private func gemmaArrayItems(_ items: [String: JSONValue]) -> String {
        var fields: [String] = []
        for key in items.keys.sorted() {
            guard let value = items[key] else { continue }
            if key == "type", let type = value.stringValue {
                fields.append("type:\(gemmaQuote(type.uppercased()))")
            } else if key == "properties", let nested = value.objectValue {
                fields.append("properties:{" + gemmaProperties(nested) + "}")
            } else if key == "items", let nested = value.objectValue {
                fields.append("items:{" + gemmaArrayItems(nested) + "}")
            } else {
                fields.append("\(key):\(gemmaArgument(value))")
            }
        }
        return fields.joined(separator: ",")
    }

    fileprivate func gemmaQuote(_ string: String) -> String {
        "<|\"|>\(string)<|\"|>"
    }

    /// Renders one JSON value in Gemma 4 argument notation: unquoted keys,
    /// `<|"|>`-quoted strings, and dictionary keys in sorted order.
    fileprivate func gemmaArgument(_ value: JSONValue) -> String {
        switch value {
        case .null:
            return "null"
        case .string(let string):
            return gemmaQuote(string)
        case .bool(let bool):
            return bool ? "true" : "false"
        case .int(let int):
            return "\(int)"
        case .double(let double):
            if double == double.rounded(), double.magnitude < 1e15 {
                return "\(Int64(double))"
            }
            return "\(double)"
        case .object(let object):
            let fields = object.keys.sorted().map { "\($0):\(gemmaArgument(object[$0]!))" }
            return "{" + fields.joined(separator: ",") + "}"
        case .array(let array):
            return "[" + array.map { gemmaArgument($0) }.joined(separator: ",") + "]"
        }
    }

    private func gemmaArgument(_ content: GeneratedContent) -> String {
        switch content.kind {
        case .null:
            return "null"
        case .bool(let value):
            return value ? "true" : "false"
        case .number(let value):
            return gemmaArgument(.double(value))
        case .string(let value):
            return gemmaQuote(value)
        case .array(let elements):
            return "[" + elements.map { gemmaArgument($0) }.joined(separator: ",") + "]"
        case .structure(let properties, _):
            let fields = properties.keys.sorted().map { "\($0):\(gemmaArgument(properties[$0]!))" }
            return "{" + fields.joined(separator: ",") + "}"
        }
    }

    /// Renders a JSON object string as Gemma 4 call arguments (the text between
    /// the braces of `call:name{...}`).
    fileprivate func gemmaArgumentsBody(fromJSON json: String) -> String {
        guard let object = llamaJSONValue(json)?.objectValue else {
            return ""
        }
        return object.keys.sorted().map { "\($0):\(gemmaArgument(object[$0]!))" }.joined(separator: ",")
    }
}

// MARK: - Transcript replay rendering

extension LlamaToolCallFormat {
    /// Renders past tool calls as the assistant-message text the model
    /// originally produced, so multi-turn history replays faithfully.
    func assistantText(for calls: [LlamaParsedToolCall], precededByContent: Bool) -> String {
        var parts: [String] = []
        for call in calls {
            switch self {
            case .hermesJSON:
                parts.append(
                    "<tool_call>\n{\"name\": \"\(call.name)\", \"arguments\": \(call.argumentsJSON)}\n</tool_call>"
                )
            case .qwenXML:
                var block = "<tool_call>\n<function=\(call.name)>\n"
                if let object = llamaJSONValue(call.argumentsJSON)?.objectValue {
                    for key in object.keys.sorted() {
                        block += "<parameter=\(key)>\n\(qwenXMLParameterValue(object[key]!))\n</parameter>\n"
                    }
                }
                block += "</function>\n</tool_call>"
                parts.append(block)
            case .gemma:
                parts.append(
                    "<|tool_call>call:\(call.name){\(gemmaArgumentsBody(fromJSON: call.argumentsJSON))}<tool_call|>"
                )
            case .functionXML:
                var block = "<function name=\"\(call.name)\">"
                if let object = llamaJSONValue(call.argumentsJSON)?.objectValue {
                    for key in object.keys.sorted() {
                        block += "<param name=\"\(key)\">\(functionXMLParameterValue(object[key]!))</param>"
                    }
                }
                block += "</function>"
                parts.append(block)
            }
        }
        let joined = parts.joined(separator: "\n")
        if precededByContent && self != .gemma {
            return "\n" + joined
        }
        return joined
    }

    /// Strings that contain markup or line breaks are wrapped in CDATA, as
    /// the template does; every other value is written as JSON.
    private func functionXMLParameterValue(_ value: JSONValue) -> String {
        guard let string = value.stringValue else { return llamaJSONString(value) ?? "" }
        if string.contains("<") || string.contains("&") || string.contains("\n") {
            // A section ends at the first "]]>", so split one in the value over two sections.
            return "<![CDATA[" + string.replacingOccurrences(of: "]]>", with: "]]]]><![CDATA[>") + "]]>"
        }
        return string
    }

    /// Strings are written as raw text and every other value as JSON.
    private func qwenXMLParameterValue(_ value: JSONValue) -> String {
        if let string = value.stringValue { return string }
        return llamaJSONString(value) ?? ""
    }

    /// Renders one tool output as the message that carries it back to the model.
    /// Hermes and Qwen XML formats deliver results inside a user turn; Gemma 4
    /// continues the open model turn with a `<|tool_response>` block.
    /// Gemma preserves segment types, wrapping non-object values in `value`
    /// and collecting multiple segments into an array in their original order.
    /// An image segment becomes an `<image>` placeholder at its position.
    func toolResponseMessage(
        toolName: String,
        segments: [Transcript.Segment]
    ) -> (role: String, content: String) {
        switch self {
        case .hermesJSON, .qwenXML, .functionXML:
            let content = segments.map { segment -> String in
                switch segment {
                case .text(let text): return text.content
                case .structure(let structure): return structure.content.jsonString
                case .image: return "<image>"
                }
            }.joined(separator: "\n")
            return ("user", "<tool_response>\n\(content)\n</tool_response>")
        case .gemma:
            let values = segments.map { segment -> GeneratedContent in
                switch segment {
                case .text(let text): return GeneratedContent(text.content)
                case .structure(let structure): return structure.content
                case .image: return GeneratedContent("<image>")
                }
            }
            let content: GeneratedContent
            switch values.count {
            case 0: content = GeneratedContent("")
            case 1: content = values[0]
            default: content = GeneratedContent(kind: .array(values))
            }
            let body: String
            if case .structure = content.kind {
                body = gemmaArgument(content)
            } else {
                body = "{value:\(gemmaArgument(content))}"
            }
            return ("tool", "<|tool_response>response:\(toolName)\(body)<tool_response|>")
        }
    }
}

// MARK: - Parsing generated text

extension LlamaToolCallFormat {
    /// Splits generated text into the visible response and any tool calls,
    /// removing the call markup while preserving whitespace between rounds.
    func parseToolCalls(in text: String) -> (visibleText: String, calls: [LlamaParsedToolCall]) {
        switch self {
        case .hermesJSON:
            return parseMarkedBlocks(in: text, start: "<tool_call>", end: "</tool_call>") { body in
                parseHermesCall(body)
            }
        case .qwenXML:
            return parseMarkedBlocks(in: text, start: "<tool_call>", end: "</tool_call>") { body in
                parseQwenXMLCall(body)
            }
        case .gemma:
            return parseGemmaCalls(in: text)
        case .functionXML:
            return parseFunctionXMLCalls(in: text)
        }
    }

    private func parseFunctionXMLCalls(in text: String) -> (String, [LlamaParsedToolCall]) {
        var visible = ""
        var calls: [LlamaParsedToolCall] = []
        var remainder = Substring(text)
        while let (block, body) = functionXMLBlock(in: remainder) {
            if let call = parseFunctionXMLCall(remainder[body]) {
                visible += remainder[..<block.lowerBound]
                calls.append(call)
            } else {
                visible += remainder[..<block.upperBound]
            }
            remainder = remainder[block.upperBound...]
        }
        visible += remainder
        return (visible, calls)
    }

    /// Finds the first complete call, and its body between `<function` and `</function>`.
    private func functionXMLBlock(
        in text: Substring
    ) -> (block: Range<Substring.Index>, body: Range<Substring.Index>)? {
        guard let start = callStartRange(in: text),
            let end = Self.rangeOutsideCDATA(of: "</function>", in: text[start.upperBound...])
        else { return nil }
        return (start.lowerBound ..< end.upperBound, start.upperBound ..< end.lowerBound)
    }

    /// Finds the first end tag that is not inside a CDATA section.
    /// An unclosed section contains the rest of the text.
    private static func rangeOutsideCDATA(of endTag: String, in text: Substring) -> Range<Substring.Index>? {
        var remainder = text
        while let end = remainder.range(of: endTag) {
            guard let open = remainder[..<end.lowerBound].range(of: "<![CDATA[") else { return end }
            guard let close = remainder[open.upperBound...].range(of: "]]>") else { return nil }
            remainder = remainder[close.upperBound...]
        }
        return nil
    }

    /// Parses the text between `<function` and `</function>`:
    /// ` name="name"><param name="key">value</param>`.
    private func parseFunctionXMLCall(_ body: Substring) -> LlamaParsedToolCall? {
        guard let headerEnd = body.firstIndex(of: ">"),
            let name = Self.xmlNameAttribute(in: body[..<headerEnd]), !name.isEmpty
        else { return nil }

        var arguments: [String: JSONValue] = [:]
        var remainder = body[body.index(after: headerEnd)...].drop(while: \.isWhitespace)
        while !remainder.isEmpty {
            guard remainder.hasPrefix("<param") else { return nil }
            let afterOpen = remainder.dropFirst("<param".count)
            guard Self.startsAtTagBoundary(afterOpen), let keyEnd = afterOpen.firstIndex(of: ">"),
                let key = Self.xmlNameAttribute(in: afterOpen[..<keyEnd]), !key.isEmpty
            else { return nil }
            let valueStart = afterOpen.index(after: keyEnd)
            guard let paramEnd = Self.rangeOutsideCDATA(of: "</param>", in: afterOpen[valueStart...]) else {
                return nil
            }
            let value = Self.functionXMLParameterText(afterOpen[valueStart ..< paramEnd.lowerBound])
            arguments[key] = qwenXMLDecodedValue(value)
            remainder = afterOpen[paramEnd.upperBound...].drop(while: \.isWhitespace)
        }

        guard let json = llamaJSONString(.object(arguments)) else { return nil }
        return LlamaParsedToolCall(name: name, argumentsJSON: json)
    }

    /// Joins the CDATA sections of a parameter with the text around them,
    /// and drops white space between sections and tags.
    /// Without a section, the text stays as written.
    private static func functionXMLParameterText(_ markup: Substring) -> String {
        var parts: [Substring] = []
        var remainder = markup
        while let open = remainder.range(of: "<![CDATA["),
            let close = remainder[open.upperBound...].range(of: "]]>")
        {
            let before = remainder[..<open.lowerBound]
            if !before.allSatisfy(\.isWhitespace) { parts.append(before) }
            parts.append(remainder[open.upperBound ..< close.lowerBound])
            remainder = remainder[close.upperBound...]
        }
        if parts.isEmpty || !remainder.allSatisfy(\.isWhitespace) { parts.append(remainder) }
        return parts.joined()
    }

    /// Reads the value of the `name` attribute, in double or single quotes,
    /// from a tag's attribute text.
    private static func xmlNameAttribute(in attributes: Substring) -> String? {
        var remainder = attributes
        while let equals = remainder.firstIndex(of: "=") {
            let key = remainder[..<equals].trimmingCharacters(in: .whitespacesAndNewlines)
            let quoted = remainder[remainder.index(after: equals)...].drop(while: \.isWhitespace)
            guard let quote = quoted.first, quote == "\"" || quote == "'" else { return nil }
            let value = quoted.dropFirst()
            guard let end = value.firstIndex(of: quote) else { return nil }
            if key == "name" { return String(value[..<end]) }
            remainder = value[value.index(after: end)...]
        }
        return nil
    }

    private func parseMarkedBlocks(
        in text: String,
        start: String,
        end: String,
        parse: (String) -> LlamaParsedToolCall?
    ) -> (String, [LlamaParsedToolCall]) {
        var visible = ""
        var calls: [LlamaParsedToolCall] = []
        var remainder = Substring(text)
        while let startRange = remainder.range(of: start) {
            visible += remainder[..<startRange.lowerBound]
            let afterStart = remainder[startRange.upperBound...]
            guard let endRange = afterStart.range(of: end) else {
                visible += remainder[startRange.lowerBound...]
                remainder = Substring("")
                break
            }
            let body = String(afterStart[..<endRange.lowerBound])
            if let call = parse(body) {
                calls.append(call)
            }
            remainder = afterStart[endRange.upperBound...]
        }
        visible += remainder
        return (visible, calls)
    }

    private func parseHermesCall(_ body: String) -> LlamaParsedToolCall? {
        let trimmed = body.trimmingCharacters(in: .whitespacesAndNewlines)
        guard
            let object = llamaJSONValue(trimmed)?.objectValue,
            let name = object["name"]?.stringValue
        else {
            return nil
        }
        var argumentsJSON = "{}"
        if let arguments = object["arguments"] {
            switch arguments {
            case .string(let nested):
                argumentsJSON = nested
            case .object, .array:
                argumentsJSON = llamaJSONString(arguments) ?? argumentsJSON
            default:
                break
            }
        }
        return LlamaParsedToolCall(name: name, argumentsJSON: argumentsJSON)
    }

    private func parseQwenXMLCall(_ body: String) -> LlamaParsedToolCall? {
        let trimmed = body.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasPrefix("<function=") else { return nil }
        let afterName = trimmed.dropFirst("<function=".count)
        guard let nameEnd = afterName.firstIndex(of: ">") else { return nil }
        let name = String(afterName[..<nameEnd])
        guard !name.isEmpty, !name.contains("<"),
            let functionEnd = afterName.range(of: "</function>"),
            functionEnd.upperBound == afterName.endIndex,
            nameEnd < functionEnd.lowerBound
        else { return nil }

        var arguments: [String: JSONValue] = [:]
        var remainder = afterName[afterName.index(after: nameEnd) ..< functionEnd.lowerBound]
            .drop(while: \.isWhitespace)
        while !remainder.isEmpty {
            guard remainder.hasPrefix("<parameter=") else { return nil }
            let afterParam = remainder.dropFirst("<parameter=".count)
            guard let keyEnd = afterParam.firstIndex(of: ">") else { return nil }
            let key = String(afterParam[..<keyEnd])
            guard !key.isEmpty, !key.contains("<") else { return nil }
            let valueStart = afterParam.index(after: keyEnd)
            guard let paramEnd = afterParam[valueStart...].range(of: "</parameter>") else { return nil }
            var value = String(afterParam[valueStart ..< paramEnd.lowerBound])
            guard !value.contains("<parameter="), !value.contains("<parameter>") else { return nil }
            if value.hasPrefix("\n") { value.removeFirst() }
            if value.hasSuffix("\n") { value.removeLast() }
            arguments[key] = qwenXMLDecodedValue(value)
            remainder = afterParam[paramEnd.upperBound...].drop(while: \.isWhitespace)
        }

        guard let json = llamaJSONString(.object(arguments)) else {
            return nil
        }
        return LlamaParsedToolCall(name: name, argumentsJSON: json)
    }

    /// The XML format writes objects and arrays as JSON but scalars as raw
    /// text, so structured values are decoded and everything else stays a
    /// string.
    private func qwenXMLDecodedValue(_ raw: String) -> JSONValue {
        let trimmed = raw.trimmingCharacters(in: .whitespaces)
        guard trimmed.hasPrefix("{") || trimmed.hasPrefix("[") else { return .string(raw) }
        return llamaJSONValue(trimmed) ?? .string(raw)
    }

    private func parseGemmaCalls(in text: String) -> (String, [LlamaParsedToolCall]) {
        var visible = ""
        var calls: [LlamaParsedToolCall] = []
        var remainder = Substring(text)
        while let startRange = remainder.range(of: "<|tool_call>call:") {
            visible += remainder[..<startRange.lowerBound]
            let afterStart = remainder[startRange.upperBound...]
            guard let braceIndex = afterStart.firstIndex(of: "{") else {
                visible += remainder[startRange.lowerBound...]
                remainder = Substring("")
                break
            }
            let name = String(afterStart[..<braceIndex]).trimmingCharacters(in: .whitespacesAndNewlines)
            let bodyStart = afterStart.index(after: braceIndex)
            guard let bodyEnd = gemmaBalancedBodyEnd(in: afterStart, from: bodyStart) else {
                visible += remainder[startRange.lowerBound...]
                remainder = Substring("")
                break
            }
            let body = String(afterStart[bodyStart ..< bodyEnd])
            var rest = afterStart[afterStart.index(after: bodyEnd)...]
            if let terminator = rest.range(of: "<tool_call|>"),
                rest[..<terminator.lowerBound].allSatisfy({ $0.isWhitespace })
            {
                rest = rest[terminator.upperBound...]
            }
            var parser = LlamaGemmaArgumentParser(body)
            if !name.isEmpty, let argumentsJSON = parser.parseObjectJSON() {
                calls.append(LlamaParsedToolCall(name: name, argumentsJSON: argumentsJSON))
            }
            remainder = rest
        }
        visible += remainder
        let stripped = Self.stripGemmaThoughtChannels(from: visible)
        return (stripped, calls)
    }

    /// Finds the closing brace of a Gemma call body, skipping braces inside
    /// `<|"|>`-quoted strings and counting nested structures.
    private func gemmaBalancedBodyEnd(
        in text: Substring,
        from start: Substring.Index
    ) -> Substring.Index? {
        var depth = 0
        var index = start
        while index < text.endIndex {
            if text[index...].hasPrefix("<|\"|>") {
                let afterQuote = text.index(index, offsetBy: 5)
                guard let closeQuote = text[afterQuote...].range(of: "<|\"|>") else { return nil }
                index = closeQuote.upperBound
                continue
            }
            let character = text[index]
            if character == "{" || character == "[" {
                depth += 1
            } else if character == "]" {
                depth -= 1
            } else if character == "}" {
                if depth == 0 { return index }
                depth -= 1
            }
            index = text.index(after: index)
        }
        return nil
    }
}

/// Parses Gemma 4 argument notation into canonical JSON: unquoted keys,
/// `<|"|>`-quoted strings, nested objects and arrays, and bare
/// number/boolean/null literals.
struct LlamaGemmaArgumentParser {
    private let characters: [Character]
    private var index = 0

    init(_ text: String) {
        self.characters = Array(text)
    }

    /// Parses the full input as an object body (`key:value,...`) and returns
    /// it as a JSON object string, or `nil` if the input is malformed.
    mutating func parseObjectJSON() -> String? {
        guard let object = parseObjectBody(terminators: []) else { return nil }
        guard let json = llamaJSONString(.object(object)) else { return nil }
        skipWhitespace()
        guard index >= characters.count else { return nil }
        return json
    }

    private mutating func parseObjectBody(terminators: Set<Character>) -> [String: JSONValue]? {
        var object: [String: JSONValue] = [:]
        skipWhitespace()
        while index < characters.count, !terminators.contains(characters[index]) {
            guard let key = parseKey() else { return nil }
            guard consume(":") else { return nil }
            guard let value = parseValue() else { return nil }
            object[key] = value
            skipWhitespace()
            if index < characters.count, characters[index] == "," {
                index += 1
                skipWhitespace()
            } else {
                break
            }
        }
        return object
    }

    private mutating func parseKey() -> String? {
        skipWhitespace()
        if let quoted = parseQuotedString() { return quoted }
        var key = ""
        while index < characters.count {
            let character = characters[index]
            if character == ":" || character == "," || character == "}" { break }
            key.append(character)
            index += 1
        }
        let trimmed = key.trimmingCharacters(in: .whitespaces)
        return trimmed.isEmpty ? nil : trimmed
    }

    private mutating func parseValue() -> JSONValue? {
        skipWhitespace()
        if let string = parseQuotedString() { return .string(string) }
        guard index < characters.count else { return nil }
        switch characters[index] {
        case "{":
            index += 1
            guard let object = parseObjectBody(terminators: ["}"]) else { return nil }
            guard consume("}") else { return nil }
            return .object(object)
        case "[":
            index += 1
            var array: [JSONValue] = []
            skipWhitespace()
            while index < characters.count, characters[index] != "]" {
                guard let element = parseValue() else { return nil }
                array.append(element)
                skipWhitespace()
                if index < characters.count, characters[index] == "," {
                    index += 1
                    skipWhitespace()
                }
            }
            guard consume("]") else { return nil }
            return .array(array)
        default:
            var literal = ""
            while index < characters.count {
                let character = characters[index]
                if character == "," || character == "}" || character == "]" { break }
                literal.append(character)
                index += 1
            }
            let trimmed = literal.trimmingCharacters(in: .whitespaces)
            switch trimmed {
            case "true": return .bool(true)
            case "false": return .bool(false)
            case "null": return .null
            default:
                if let integer = Int(trimmed) { return .int(integer) }
                if let double = Double(trimmed), double.isFinite { return .double(double) }
                return .string(trimmed)
            }
        }
    }

    private mutating func parseQuotedString() -> String? {
        guard remainingHasPrefix("<|\"|>") else { return nil }
        index += 5
        var value = ""
        while index < characters.count {
            if remainingHasPrefix("<|\"|>") {
                index += 5
                return value
            }
            value.append(characters[index])
            index += 1
        }
        return nil
    }

    private func remainingHasPrefix(_ prefix: String) -> Bool {
        let prefixCharacters = Array(prefix)
        guard index + prefixCharacters.count <= characters.count else { return false }
        for offset in 0 ..< prefixCharacters.count
        where characters[index + offset] != prefixCharacters[offset] {
            return false
        }
        return true
    }

    private mutating func skipWhitespace() {
        while index < characters.count, characters[index].isWhitespace {
            index += 1
        }
    }

    private mutating func consume(_ character: Character) -> Bool {
        skipWhitespace()
        guard index < characters.count, characters[index] == character else { return false }
        index += 1
        return true
    }
}

/// Decodes a JSON value, keeping string content exactly as written.
func llamaJSONValue(_ json: String) -> JSONValue? {
    try? JSONDecoder().decode(JSONValue.self, from: Data(json.utf8))
}

/// Encodes a JSON value with sorted keys and unescaped slashes,
/// so the same value always renders the same text.
///
/// Returns `nil` if the value contains a number that isn't finite.
func llamaJSONString(_ value: JSONValue) -> String? {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
    guard let data = try? encoder.encode(value) else { return nil }
    return String(decoding: data, as: UTF8.self)
}
