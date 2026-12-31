import Foundation
import JSONSchema

extension GenerationSchema {
    /// What a request says after its prompt of the schema its response must match,
    /// when `includeSchemaInPrompt` asks for it: `nil` for free text, which has no schema.
    ///
    /// A model whose server enforces a schema still benefits from reading it,
    /// and one whose server ignores it, as some OpenAI-compatible APIs and Ollama's cloud models
    /// do, only knows what to write from this.
    static func promptInstructions<Content: Generable>(
        generating type: Content.Type,
        schema: GenerationSchema,
        includeSchemaInPrompt: Bool
    ) -> String? {
        guard includeSchemaInPrompt, type != String.self else { return nil }
        return schema.schemaPrompt()
    }

    /// The schema in words. One number or Boolean without a description or range needs no more,
    /// also when it can be null. Any other schema comes with its JSON Schema.
    ///
    /// A model reads a JSON Schema best without references, so each one is replaced with its definition.
    /// That isn't possible for a type that contains itself.
    /// Its prompt has the references and their definitions, and only a reference at the root is replaced.
    func schemaPrompt() -> String {
        if let valuePrompt = valuePrompt() { return valuePrompt }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let inlined = try? inlinedJSONSchema(constantsAsEnums: false)
        let data: Data? =
            if let inlined { try? encoder.encode(inlined) } else { try? encoder.encode(withResolvedRoot() ?? self) }
        guard let data, let schemaJSON = String(data: data, encoding: .utf8) else {
            return "Respond with valid JSON only."
        }
        guard let jsonSchema = inlined ?? (try? JSONDecoder().decode(JSONSchema.self, from: data)) else {
            return "Respond with valid JSON matching this schema:\n\(schemaJSON)"
        }

        var header = "Respond with valid JSON matching this \(jsonSchema.typeName) schema"
        if let description = jsonSchema.description, !description.isEmpty {
            header += " (\(description))"
        }
        if let constValue = jsonSchema.const,
            let data = try? encoder.encode(constValue),
            let constString = String(data: data, encoding: .utf8)
        {
            header += ". Expected value: \(constString)"
        } else if let enumValues = jsonSchema.enum, !enumValues.isEmpty,
            let data = try? encoder.encode(enumValues),
            let enumString = String(data: data, encoding: .utf8)
        {
            header += ". Allowed values: \(enumString)"
        }
        return "\(header):\n\(schemaJSON)"
    }

    /// What to say of a schema for one number or Boolean: what to write, before any schema.
    ///
    /// A model that reads a schema and "valid JSON" can start its answer with a code fence.
    /// Structured generation allows only the value, so the model then writes an unlikely one.
    ///
    /// - Returns: The text, or `nil` when the root is another kind of value,
    ///   or can be null and has a description or range.
    private func valuePrompt() -> String? {
        if case .anyOf(let choices) = resolvedRoot, choices.count == 2, choices.contains(.null),
            let value = choices.first(where: { $0 != .null }),
            // A union that refers to itself can't be inlined, and this would follow it without end.
            (try? inlinedJSONSchema()) != nil,
            let prompt = GenerationSchema(root: value, defs: defs).valuePrompt(), !prompt.contains("\n")
        {
            // The value can be such a union too.
            let ending = ", or null if there is none."
            return prompt.hasSuffix(ending) ? prompt : prompt.dropLast() + ending
        }
        let header: String
        let isBare: Bool
        switch resolvedRoot {
        case .boolean:
            return "Respond with only true or false."
        case .number(.integer(let description, let bounds)):
            header = "Respond with only the integer."
            isBare = description?.isEmpty != false && bounds == .unbounded
        case .number(.floatingPoint(let description, let bounds)):
            header = "Respond with only the number."
            isBare = description?.isEmpty != false && bounds == .unbounded
        default:
            return nil
        }
        if isBare { return header }

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        guard let schema = try? inlinedJSONSchema(constantsAsEnums: false),
            let data = try? encoder.encode(schema)
        else { return header }
        return "\(header) It must match this schema:\n\(String(decoding: data, as: UTF8.self))"
    }
}

extension Transcript {
    /// The transcript with `instructions` said after the prompt being answered: the last one.
    ///
    /// Said there, next to what's asked, a model follows them even after rounds of tool calls,
    /// where it overlooks a system message; and what comes before the prompt stays as it was.
    func saying(_ instructions: String?) -> Transcript {
        guard let instructions else { return self }
        var entries = Array(self)
        guard let index = entries.lastIndex(where: { if case .prompt = $0 { true } else { false } }),
            case .prompt(var prompt) = entries[index]
        else { return self }
        prompt.segments.append(.text(Transcript.TextSegment(content: instructions)))
        entries[index] = .prompt(prompt)
        return Transcript(entries: entries)
    }
}
