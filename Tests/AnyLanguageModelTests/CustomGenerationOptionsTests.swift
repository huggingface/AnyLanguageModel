import Foundation
import Testing

@testable import AnyLanguageModel

@Suite("CustomGenerationOptions")
struct CustomGenerationOptionsTests {

    // MARK: - Protocol Conformance

    @Test func neverConformsToCustomGenerationOptions() {
        // Never should conform to CustomGenerationOptions (used as default)
        let _: any CustomGenerationOptions.Type = Never.self
    }

    // MARK: - Subscript Access

    @Test func subscriptGetReturnsNilWhenNotSet() {
        let options = GenerationOptions()
        let customOptions = options[custom: OpenAILanguageModel.self]
        #expect(customOptions == nil)
    }

    @Test func subscriptSetAndGet() {
        var options = GenerationOptions()
        let customOptions = OpenAILanguageModel.CustomGenerationOptions(
            extraBody: ["test": .string("value")]
        )

        options[custom: OpenAILanguageModel.self] = customOptions

        let retrieved = options[custom: OpenAILanguageModel.self]
        #expect(retrieved != nil)
        #expect(retrieved?.extraBody?["test"] == .string("value"))
    }

    @Test func subscriptSetToNilRemovesValue() {
        var options = GenerationOptions()
        options[custom: OpenAILanguageModel.self] = .init(extraBody: ["key": .bool(true)])

        #expect(options[custom: OpenAILanguageModel.self] != nil)

        options[custom: OpenAILanguageModel.self] = nil

        #expect(options[custom: OpenAILanguageModel.self] == nil)
    }

    @Test func subscriptIsolatesModelTypes() {
        var options = GenerationOptions()

        // Set custom options for OpenAI
        options[custom: OpenAILanguageModel.self] = .init(
            extraBody: ["openai_key": .string("openai_value")]
        )

        // MockLanguageModel uses Never as CustomGenerationOptions (default)
        // So we can't set custom options for it - this is by design
        let mockOptions: Never? = options[custom: MockLanguageModel.self]
        #expect(mockOptions == nil)

        // OpenAI options should still be accessible
        let openaiOptions = options[custom: OpenAILanguageModel.self]
        #expect(openaiOptions?.extraBody?["openai_key"] == .string("openai_value"))
    }

    // MARK: - Equality

    @Test func equalityWithNoCustomOptions() {
        let options1 = GenerationOptions(temperature: 0.7)
        let options2 = GenerationOptions(temperature: 0.7)

        #expect(options1 == options2)
    }

    @Test func equalityWithSameCustomOptions() {
        var options1 = GenerationOptions(temperature: 0.7)
        var options2 = GenerationOptions(temperature: 0.7)

        options1[custom: OpenAILanguageModel.self] = .init(extraBody: ["key": .bool(true)])
        options2[custom: OpenAILanguageModel.self] = .init(extraBody: ["key": .bool(true)])

        #expect(options1 == options2)
    }

    @Test func inequalityWithDifferentCustomOptions() {
        var options1 = GenerationOptions(temperature: 0.7)
        var options2 = GenerationOptions(temperature: 0.7)

        options1[custom: OpenAILanguageModel.self] = .init(extraBody: ["key": .bool(true)])
        options2[custom: OpenAILanguageModel.self] = .init(extraBody: ["key": .bool(false)])

        #expect(options1 != options2)
    }

    @Test func inequalityWhenOnlyOneHasCustomOptions() {
        var options1 = GenerationOptions(temperature: 0.7)
        let options2 = GenerationOptions(temperature: 0.7)

        options1[custom: OpenAILanguageModel.self] = .init(extraBody: ["key": .bool(true)])

        #expect(options1 != options2)
    }
}

@Suite("Anthropic CustomGenerationOptions")
struct AnthropicCustomOptionsTests {
    @Test func initialization() {
        let options = AnthropicLanguageModel.CustomGenerationOptions(
            topP: 0.9,
            topK: 40,
            stopSequences: ["END", "STOP"],
            metadata: .init(userID: "user-123"),
            toolChoice: .tool(name: "search"),
            thinking: .enabled(budgetTokens: 1024, display: .summarized),
            serviceTier: .priority,
            extraBody: ["custom_param": .string("value")]
        )

        #expect(options.topP == 0.9)
        #expect(options.topK == 40)
        #expect(options.stopSequences == ["END", "STOP"])
        #expect(options.metadata?.userID == "user-123")
        #expect(options.toolChoice == .tool(name: "search"))
        #expect(options.thinking?.budgetTokens == 1024)
        #expect(options.thinking?.type == .enabled)
        #expect(options.thinking?.display == .summarized)
        #expect(options.serviceTier == .priority)
        #expect(options.extraBody?["custom_param"] == .string("value"))
    }

    @Test func equality() {
        let options1 = AnthropicLanguageModel.CustomGenerationOptions(
            topP: 0.9,
            topK: 40
        )
        let options2 = AnthropicLanguageModel.CustomGenerationOptions(
            topP: 0.9,
            topK: 40
        )

        #expect(options1 == options2)
    }

    @Test func codable() throws {
        let options = AnthropicLanguageModel.CustomGenerationOptions(
            topP: 0.9,
            topK: 40,
            stopSequences: ["END"],
            metadata: .init(userID: "user-123"),
            toolChoice: .tool(name: "my_tool"),
            thinking: .enabled(budgetTokens: 2048, display: .summarized),
            serviceTier: .standard,
            effort: .extraHigh
        )

        let data = try JSONEncoder().encode(options)
        let decoded = try JSONDecoder().decode(
            AnthropicLanguageModel.CustomGenerationOptions.self,
            from: data
        )

        #expect(decoded == options)
    }

    @Test func nilProperties() {
        let options = AnthropicLanguageModel.CustomGenerationOptions()
        #expect(options.topP == nil)
        #expect(options.topK == nil)
        #expect(options.stopSequences == nil)
        #expect(options.metadata == nil)
        #expect(options.toolChoice == nil)
        #expect(options.thinking == nil)
        #expect(options.serviceTier == nil)
        #expect(options.extraBody == nil)
        #expect(options.effort == nil)
    }

    @Test func integrationWithGenerationOptions() {
        var options = GenerationOptions(temperature: 0.8)
        options[custom: AnthropicLanguageModel.self] = .init(
            topP: 0.9,
            topK: 40,
            stopSequences: ["END"],
            thinking: .enabled(budgetTokens: 4096, display: .summarized)
        )

        let retrieved = options[custom: AnthropicLanguageModel.self]
        #expect(retrieved?.topP == 0.9)
        #expect(retrieved?.topK == 40)
        #expect(retrieved?.stopSequences == ["END"])
        #expect(retrieved?.thinking?.budgetTokens == 4096)
        #expect(retrieved?.thinking?.type == .enabled)
        #expect(retrieved?.thinking?.display == .summarized)
    }

    @Test func metadataCodable() throws {
        let metadata = AnthropicLanguageModel.CustomGenerationOptions.Metadata(
            userID: "user-456"
        )

        let data = try JSONEncoder().encode(metadata)
        let json = String(data: data, encoding: .utf8)!

        // Verify the JSON uses snake_case
        #expect(json.contains("user_id"))
        #expect(json.contains("user-456"))

        let decoded = try JSONDecoder().decode(
            AnthropicLanguageModel.CustomGenerationOptions.Metadata.self,
            from: data
        )
        #expect(decoded == metadata)
    }

    @available(*, deprecated)
    @Test func toolChoiceVariants() {
        let auto = AnthropicLanguageModel.CustomGenerationOptions(toolChoice: .auto)
        let any = AnthropicLanguageModel.CustomGenerationOptions(toolChoice: .any)
        let tool = AnthropicLanguageModel.CustomGenerationOptions(toolChoice: .tool(name: "search"))
        let disabled = AnthropicLanguageModel.CustomGenerationOptions(toolChoice: .disabled)

        #expect(auto.toolChoice == .auto)
        #expect(any.toolChoice == .any)
        #expect(tool.toolChoice == .tool(name: "search"))
        #expect(disabled.toolChoice == .disabled)

        // Verify they're all different
        #expect(auto != any)
        #expect(any != tool)
        #expect(tool != disabled)
    }

    @available(*, deprecated)
    @Test func toolChoiceCodable() throws {
        typealias ToolChoice = AnthropicLanguageModel.CustomGenerationOptions.ToolChoice

        let choices: [ToolChoice] = [
            .auto,
            .any,
            .tool(name: "my_tool"),
            .disabled,
        ]

        for choice in choices {
            let data = try JSONEncoder().encode(choice)
            let decoded = try JSONDecoder().decode(ToolChoice.self, from: data)
            #expect(decoded == choice)
        }

        // An unknown type decodes as `auto`.
        let unknown = try JSONDecoder().decode(ToolChoice.self, from: Data(#"{"type":"sometimes"}"#.utf8))
        #expect(unknown == .auto)
    }

    @available(*, deprecated)
    @Test func toolChoiceDisabledEncodesToNone() throws {
        let choice = AnthropicLanguageModel.CustomGenerationOptions.ToolChoice.disabled

        let data = try JSONEncoder().encode(choice)
        let json = String(data: data, encoding: .utf8)!

        // Verify it encodes to "none" for the API
        #expect(json.contains("\"none\""))
    }

    @Test func thinkingCodable() throws {
        let thinking = AnthropicLanguageModel.CustomGenerationOptions.Thinking.enabled(
            budgetTokens: 8192,
            display: .summarized
        )

        let encoder = JSONEncoder()
        let data = try encoder.encode(thinking)
        let json = String(data: data, encoding: .utf8)!

        // Verify the JSON uses snake_case
        #expect(json.contains("budget_tokens"))
        #expect(json.contains("8192"))
        #expect(json.contains("enabled"))
        #expect(json.contains("summarized"))

        let decoded = try JSONDecoder().decode(
            AnthropicLanguageModel.CustomGenerationOptions.Thinking.self,
            from: data
        )
        #expect(decoded == thinking)
    }

    @Test func serviceTierValues() {
        #expect(AnthropicLanguageModel.CustomGenerationOptions.ServiceTier.auto.rawValue == "auto")
        #expect(AnthropicLanguageModel.CustomGenerationOptions.ServiceTier.standard.rawValue == "standard")
        #expect(AnthropicLanguageModel.CustomGenerationOptions.ServiceTier.priority.rawValue == "priority")
    }

    @Test func legacyThinkingInitializer() throws {
        let thinking = AnthropicLanguageModel.CustomGenerationOptions.Thinking(budgetTokens: 2048)
        #expect(thinking == .enabled(budgetTokens: 2048))
        let json = try JSONDecoder().decode(
            [String: JSONValue].self,
            from: JSONEncoder().encode(thinking)
        )
        #expect(json == ["type": .string("enabled"), "budget_tokens": .int(2048)])
    }

    @Test func adaptiveThinkingCodable() throws {
        typealias Thinking = AnthropicLanguageModel.CustomGenerationOptions.Thinking
        for thinking in [Thinking.adaptive(), .adaptive(display: .omitted), .adaptive(display: .summarized)] {
            let data = try JSONEncoder().encode(thinking)
            let json = try JSONDecoder().decode([String: JSONValue].self, from: data)
            #expect(json["type"] == .string("adaptive"))
            #expect(json["budget_tokens"] == nil)
            #expect(json["display"] == thinking.display.map { .string($0.rawValue) })
            #expect(try JSONDecoder().decode(Thinking.self, from: data) == thinking)
        }
    }

    @Test func mutatedThinkingRejectsInvalidEncoding() {
        typealias Thinking = AnthropicLanguageModel.CustomGenerationOptions.Thinking
        var changedToAdaptive = Thinking.enabled(budgetTokens: 2048)
        changedToAdaptive.type = .adaptive
        var changedToEnabled = Thinking.adaptive()
        changedToEnabled.type = .enabled
        var removedBudget = Thinking.enabled(budgetTokens: 2048)
        removedBudget.budgetTokens = nil
        var addedBudget = Thinking.adaptive()
        addedBudget.budgetTokens = 2048

        for thinking in [changedToAdaptive, changedToEnabled, removedBudget, addedBudget] {
            #expect(throws: EncodingError.self) {
                try JSONEncoder().encode(thinking)
            }
        }
    }

    @Test(arguments: [
        #"{"type":"enabled"}"#,
        #"{"type":"enabled","budget_tokens":null}"#,
        #"{"type":"adaptive","budget_tokens":2048}"#,
    ])
    func decodedThinkingRejectsInvalidEncoding(json: String) throws {
        let thinking = try JSONDecoder().decode(
            AnthropicLanguageModel.CustomGenerationOptions.Thinking.self,
            from: Data(json.utf8)
        )
        let options = AnthropicLanguageModel.CustomGenerationOptions(thinking: thinking)
        do {
            _ = try JSONEncoder().encode(options)
            Issue.record("Expected invalid thinking configuration to fail encoding")
        } catch EncodingError.invalidValue(_, let context) {
            #expect(context.codingPath.map(\.stringValue) == ["thinking"])
            #expect(context.debugDescription.contains("token budget"))
        }
    }

    @Test func thinkingDisplayValues() {
        #expect(AnthropicLanguageModel.CustomGenerationOptions.Thinking.ThinkingDisplay.omitted.rawValue == "omitted")
        #expect(
            AnthropicLanguageModel.CustomGenerationOptions.Thinking.ThinkingDisplay.summarized.rawValue == "summarized"
        )
    }

    @Test func thinkingTypeValues() {
        #expect(AnthropicLanguageModel.CustomGenerationOptions.Thinking.ThinkingType.enabled.rawValue == "enabled")
        #expect(AnthropicLanguageModel.CustomGenerationOptions.Thinking.ThinkingType.adaptive.rawValue == "adaptive")
    }

    @Test func thinkingAdaptiveConvenience() {
        let thinking = AnthropicLanguageModel.CustomGenerationOptions.Thinking.adaptive(display: .omitted)
        #expect(thinking.budgetTokens == nil)
        #expect(thinking.display == .omitted)
        #expect(thinking.type == .adaptive)
    }

    @Test func thinkingEnabledConvenience() {
        let thinking = AnthropicLanguageModel.CustomGenerationOptions.Thinking.enabled(
            budgetTokens: 1024,
            display: .summarized
        )
        #expect(thinking.budgetTokens == 1024)
        #expect(thinking.display == .summarized)
        #expect(thinking.type == .enabled)
    }
}

@Suite("OpenAI CustomGenerationOptions")
struct OpenAICustomOptionsTests {
    @Test func initialization() {
        let options = OpenAILanguageModel.CustomGenerationOptions(
            topP: 0.9,
            frequencyPenalty: 0.5,
            presencePenalty: 0.3,
            stopSequences: ["END", "STOP"],
            logitBias: [123: 50, 456: -50],
            seed: 42,
            logprobs: true,
            topLogprobs: 5,
            numberOfCompletions: 2,
            verbosity: .medium,
            reasoningEffort: .high,
            reasoning: .init(effort: .medium, summary: "concise"),
            parallelToolCalls: false,
            maxToolCalls: 10,
            serviceTier: .priority,
            store: true,
            metadata: ["key": "value"],
            safetyIdentifier: "user-123",
            promptCacheKey: "cache-key",
            promptCacheRetention: "24h",
            truncation: .auto,
            extraBody: ["custom_param": .string("value")]
        )

        #expect(options.topP == 0.9)
        #expect(options.frequencyPenalty == 0.5)
        #expect(options.presencePenalty == 0.3)
        #expect(options.stopSequences == ["END", "STOP"])
        #expect(options.logitBias == [123: 50, 456: -50])
        #expect(options.seed == 42)
        #expect(options.logprobs == true)
        #expect(options.topLogprobs == 5)
        #expect(options.numberOfCompletions == 2)
        #expect(options.verbosity == .medium)
        #expect(options.reasoningEffort == .high)
        #expect(options.reasoning?.effort == .medium)
        #expect(options.reasoning?.summary == "concise")
        #expect(options.parallelToolCalls == false)
        #expect(options.maxToolCalls == 10)
        #expect(options.serviceTier == .priority)
        #expect(options.store == true)
        #expect(options.metadata == ["key": "value"])
        #expect(options.safetyIdentifier == "user-123")
        #expect(options.promptCacheKey == "cache-key")
        #expect(options.promptCacheRetention == "24h")
        #expect(options.truncation == .auto)
        #expect(options.extraBody?["custom_param"] == .string("value"))
    }

    @Test func equality() {
        let options1 = OpenAILanguageModel.CustomGenerationOptions(
            topP: 0.9,
            frequencyPenalty: 0.5,
            stopSequences: ["END"]
        )
        let options2 = OpenAILanguageModel.CustomGenerationOptions(
            topP: 0.9,
            frequencyPenalty: 0.5,
            stopSequences: ["END"]
        )

        #expect(options1 == options2)
    }

    @Test func codable() throws {
        let options = OpenAILanguageModel.CustomGenerationOptions(
            topP: 0.9,
            frequencyPenalty: 0.5,
            presencePenalty: 0.3,
            stopSequences: ["END"],
            seed: 42,
            logprobs: true,
            topLogprobs: 5,
            reasoningEffort: .high,
            serviceTier: .priority,
            store: true,
            metadata: ["key": "value"],
            truncation: .auto
        )

        let data = try JSONEncoder().encode(options)
        let decoded = try JSONDecoder().decode(
            OpenAILanguageModel.CustomGenerationOptions.self,
            from: data
        )

        #expect(decoded == options)
    }

    @Test func codableUsesSnakeCase() throws {
        let options = OpenAILanguageModel.CustomGenerationOptions(
            topP: 0.9,
            frequencyPenalty: 0.5,
            topLogprobs: 5,
            reasoningEffort: .medium,
            parallelToolCalls: true
        )

        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        let data = try encoder.encode(options)
        let json = String(data: data, encoding: .utf8)!

        #expect(json.contains("\"top_p\""))
        #expect(json.contains("\"frequency_penalty\""))
        #expect(json.contains("\"top_logprobs\""))
        #expect(json.contains("\"reasoning_effort\""))
        #expect(json.contains("\"parallel_tool_calls\""))
    }

    @Test func nilProperties() {
        let options = OpenAILanguageModel.CustomGenerationOptions()
        #expect(options.topP == nil)
        #expect(options.frequencyPenalty == nil)
        #expect(options.presencePenalty == nil)
        #expect(options.stopSequences == nil)
        #expect(options.logitBias == nil)
        #expect(options.seed == nil)
        #expect(options.logprobs == nil)
        #expect(options.topLogprobs == nil)
        #expect(options.numberOfCompletions == nil)
        #expect(options.verbosity == nil)
        #expect(options.reasoningEffort == nil)
        #expect(options.reasoning == nil)
        #expect(options.parallelToolCalls == nil)
        #expect(options.maxToolCalls == nil)
        #expect(options.serviceTier == nil)
        #expect(options.store == nil)
        #expect(options.metadata == nil)
        #expect(options.safetyIdentifier == nil)
        #expect(options.promptCacheKey == nil)
        #expect(options.promptCacheRetention == nil)
        #expect(options.truncation == nil)
        #expect(options.extraBody == nil)
    }

    @Test func integrationWithGenerationOptions() {
        var options = GenerationOptions(temperature: 0.8)
        options[custom: OpenAILanguageModel.self] = .init(
            topP: 0.9,
            frequencyPenalty: 0.5,
            presencePenalty: 0.3,
            stopSequences: ["END"],
            seed: 42,
            reasoningEffort: .high,
            serviceTier: .priority
        )

        let retrieved = options[custom: OpenAILanguageModel.self]
        #expect(retrieved?.topP == 0.9)
        #expect(retrieved?.frequencyPenalty == 0.5)
        #expect(retrieved?.presencePenalty == 0.3)
        #expect(retrieved?.stopSequences == ["END"])
        #expect(retrieved?.seed == 42)
        #expect(retrieved?.reasoningEffort == .high)
        #expect(retrieved?.serviceTier == .priority)
    }

    @Test func verbosityValues() {
        #expect(OpenAILanguageModel.CustomGenerationOptions.Verbosity.low.rawValue == "low")
        #expect(OpenAILanguageModel.CustomGenerationOptions.Verbosity.medium.rawValue == "medium")
        #expect(OpenAILanguageModel.CustomGenerationOptions.Verbosity.high.rawValue == "high")
    }

    @Test func reasoningEffortValues() {
        #expect(OpenAILanguageModel.CustomGenerationOptions.ReasoningEffort.none.rawValue == "none")
        #expect(OpenAILanguageModel.CustomGenerationOptions.ReasoningEffort.minimal.rawValue == "minimal")
        #expect(OpenAILanguageModel.CustomGenerationOptions.ReasoningEffort.low.rawValue == "low")
        #expect(OpenAILanguageModel.CustomGenerationOptions.ReasoningEffort.medium.rawValue == "medium")
        #expect(OpenAILanguageModel.CustomGenerationOptions.ReasoningEffort.high.rawValue == "high")
    }

    @Test func serviceTierValues() {
        #expect(OpenAILanguageModel.CustomGenerationOptions.ServiceTier.auto.rawValue == "auto")
        #expect(OpenAILanguageModel.CustomGenerationOptions.ServiceTier.default.rawValue == "default")
        #expect(OpenAILanguageModel.CustomGenerationOptions.ServiceTier.flex.rawValue == "flex")
        #expect(OpenAILanguageModel.CustomGenerationOptions.ServiceTier.priority.rawValue == "priority")
    }

    @Test func truncationValues() {
        #expect(OpenAILanguageModel.CustomGenerationOptions.Truncation.auto.rawValue == "auto")
        #expect(OpenAILanguageModel.CustomGenerationOptions.Truncation.disabled.rawValue == "disabled")
    }

    @Test func reasoningConfigurationCodable() throws {
        let config = OpenAILanguageModel.CustomGenerationOptions.ReasoningConfiguration(
            effort: .high,
            summary: "detailed"
        )

        let data = try JSONEncoder().encode(config)
        let decoded = try JSONDecoder().decode(
            OpenAILanguageModel.CustomGenerationOptions.ReasoningConfiguration.self,
            from: data
        )

        #expect(decoded == config)
    }

    @Test func extraBodyStillWorks() {
        let options = OpenAILanguageModel.CustomGenerationOptions(
            extraBody: [
                "reasoning": .object(["enabled": .bool(true)]),
                "custom_param": .string("value"),
            ]
        )

        #expect(options.extraBody?.count == 2)
        #expect(options.extraBody?["reasoning"] == .object(["enabled": .bool(true)]))
    }
}

@Suite("OpenResponses CustomGenerationOptions")
struct OpenResponsesCustomOptionsTests {
    @Test func initialization() {
        let options = OpenResponsesLanguageModel.CustomGenerationOptions(
            toolChoice: .function(name: "getWeather"),
            allowedTools: ["getWeather", "sendEmail"],
            topP: 0.9,
            presencePenalty: 0.3,
            frequencyPenalty: 0.5,
            parallelToolCalls: false,
            maxToolCalls: 10,
            reasoningEffort: .high,
            reasoning: .init(effort: .medium, summary: "concise"),
            verbosity: .medium,
            maxOutputTokens: 100,
            store: true,
            metadata: ["key": "value"],
            safetyIdentifier: "user-123",
            truncation: .auto,
            extraBody: ["custom_param": .string("value")]
        )
        #expect(options.toolChoice != nil)
        if case .function(name: let n) = options.toolChoice! {
            #expect(n == "getWeather")
        }
        #expect(options.allowedTools?.count == 2)
        #expect(options.topP == 0.9)
        #expect(options.presencePenalty == 0.3)
        #expect(options.frequencyPenalty == 0.5)
        #expect(options.parallelToolCalls == false)
        #expect(options.maxToolCalls == 10)
        #expect(options.reasoningEffort == .high)
        #expect(options.reasoning?.effort == .medium)
        #expect(options.reasoning?.summary == "concise")
        #expect(options.verbosity == .medium)
        #expect(options.maxOutputTokens == 100)
        #expect(options.store == true)
        #expect(options.metadata?["key"] == "value")
        #expect(options.safetyIdentifier == "user-123")
        #expect(options.truncation == .auto)
        #expect(options.extraBody?["custom_param"] == .string("value"))
    }

    @Test func equality() {
        let options1 = OpenResponsesLanguageModel.CustomGenerationOptions(
            toolChoice: .function(name: "getWeather"),
            topP: 0.9
        )
        let options2 = OpenResponsesLanguageModel.CustomGenerationOptions(
            toolChoice: .function(name: "getWeather"),
            topP: 0.9
        )
        #expect(options1 == options2)
    }

    @Test func codable() throws {
        let options = OpenResponsesLanguageModel.CustomGenerationOptions(
            toolChoice: .allowedTools(tools: ["getWeather"], mode: .required),
            topP: 0.9,
            truncation: .auto,
            extraBody: ["k": .string("v")]
        )
        let data = try JSONEncoder().encode(options)
        let decoded = try JSONDecoder().decode(
            OpenResponsesLanguageModel.CustomGenerationOptions.self,
            from: data
        )
        #expect(decoded == options)
    }

    @Test func codableUsesSnakeCase() throws {
        let options = OpenResponsesLanguageModel.CustomGenerationOptions(
            toolChoice: .function(name: "getWeather"),
            topP: 0.9,
            parallelToolCalls: true
        )
        let data = try JSONEncoder().encode(options)
        let json = String(data: data, encoding: .utf8)!
        #expect(json.contains("\"top_p\""))
        #expect(json.contains("\"parallel_tool_calls\""))
        #expect(json.contains("\"tool_choice\""))
    }

    @available(*, deprecated)
    @Test func toolChoiceVariants() {
        typealias ToolChoice = OpenResponsesLanguageModel.CustomGenerationOptions.ToolChoice
        let none = OpenResponsesLanguageModel.CustomGenerationOptions(toolChoice: ToolChoice.none)
        let auto = OpenResponsesLanguageModel.CustomGenerationOptions(toolChoice: .auto)
        let required = OpenResponsesLanguageModel.CustomGenerationOptions(toolChoice: .required)
        let fn = OpenResponsesLanguageModel.CustomGenerationOptions(toolChoice: .function(name: "x"))
        let allowed = OpenResponsesLanguageModel.CustomGenerationOptions(
            toolChoice: .allowedTools(tools: ["a"], mode: .auto)
        )
        #expect(none.toolChoice != auto.toolChoice)
        #expect(auto.toolChoice != required.toolChoice)
        #expect(required.toolChoice != fn.toolChoice)
        #expect(fn.toolChoice != allowed.toolChoice)
    }

    @available(*, deprecated)
    @Test func toolChoiceStringValuesCodable() throws {
        typealias ToolChoice = OpenResponsesLanguageModel.CustomGenerationOptions.ToolChoice
        let choices: [(ToolChoice, String)] = [(.none, "none"), (.auto, "auto"), (.required, "required")]
        for (choice, value) in choices {
            let data = try JSONEncoder().encode(choice)
            #expect(String(data: data, encoding: .utf8) == "\"\(value)\"")
            #expect(try JSONDecoder().decode(ToolChoice.self, from: data) == choice)
        }
        #expect(throws: DecodingError.self) {
            try JSONDecoder().decode(ToolChoice.self, from: Data(#""sometimes""#.utf8))
        }
    }

    @Test func toolChoiceAllowedToolsCodable() throws {
        typealias ToolChoice = OpenResponsesLanguageModel.CustomGenerationOptions.ToolChoice

        // Round-trip: spec format (tools as {type,name} objects) with explicit mode
        let withMode: ToolChoice = .allowedTools(tools: ["get_weather", "send_email"], mode: .required)
        let encodedWithMode = try JSONEncoder().encode(withMode)
        let decodedWithMode = try JSONDecoder().decode(ToolChoice.self, from: encodedWithMode)
        #expect(decodedWithMode == withMode)

        // Decode from spec-compliant JSON (tools array of objects)
        let specJSON = """
            {"type":"allowed_tools","tools":[{"type":"function","name":"a"},{"type":"function","name":"b"}],"mode":"none"}
            """
        let fromSpec = try JSONDecoder().decode(ToolChoice.self, from: Data(specJSON.utf8))
        #expect(fromSpec == .allowedTools(tools: ["a", "b"], mode: .none))

        // Decode from string array (backwards compatibility)
        let stringsJSON = """
            {"type":"allowed_tools","tools":["x","y"]}
            """
        let fromStrings = try JSONDecoder().decode(ToolChoice.self, from: Data(stringsJSON.utf8))
        #expect(fromStrings == .allowedTools(tools: ["x", "y"], mode: .auto))

        // Encode with mode .auto: "mode" must be omitted
        let autoMode: ToolChoice = .allowedTools(tools: ["only"], mode: .auto)
        let encodedAuto = try JSONEncoder().encode(autoMode)
        let jsonAuto = String(data: encodedAuto, encoding: .utf8)!
        #expect(!jsonAuto.contains("\"mode\""))

        // Round-trip allowedTools with mode .auto
        let decodedAuto = try JSONDecoder().decode(ToolChoice.self, from: encodedAuto)
        #expect(decodedAuto == autoMode)
    }

    @Test func toolChoiceAllowedToolsRejectsInvalidDescriptors() throws {
        typealias ToolChoice = OpenResponsesLanguageModel.CustomGenerationOptions.ToolChoice

        // An unsupported descriptor type must fail rather than being swallowed by the string fallback.
        let unsupportedWithTrailingString = """
            {"type":"allowed_tools","tools":[{"type":"web_search","name":"search"},"fallback"]}
            """
        let unsupportedError = try #require(throws: DecodingError.self) {
            try JSONDecoder().decode(ToolChoice.self, from: Data(unsupportedWithTrailingString.utf8))
        }
        guard case .dataCorrupted(let context) = unsupportedError else {
            Issue.record("Expected dataCorrupted error, got \(unsupportedError)")
            return
        }
        #expect(context.debugDescription.contains("Unsupported tool descriptor type: web_search"))

        // Same when the unsupported descriptor is the only element.
        let unsupportedSingle = """
            {"type":"allowed_tools","tools":[{"type":"web_search","name":"search"}]}
            """
        let singleError = try #require(throws: DecodingError.self) {
            try JSONDecoder().decode(ToolChoice.self, from: Data(unsupportedSingle.utf8))
        }
        guard case .dataCorrupted(let singleContext) = singleError else {
            Issue.record("Expected dataCorrupted error, got \(singleError)")
            return
        }
        #expect(singleContext.debugDescription.contains("Unsupported tool descriptor type: web_search"))

        // A function descriptor missing "name" must throw rather than consuming a trailing string element.
        let missingNameWithTrailingString = """
            {"type":"allowed_tools","tools":[{"type":"function"},"fallback"]}
            """
        let missingNameError = try #require(throws: DecodingError.self) {
            try JSONDecoder().decode(ToolChoice.self, from: Data(missingNameWithTrailingString.utf8))
        }
        guard case .keyNotFound(let key, _) = missingNameError else {
            Issue.record("Expected keyNotFound error, got \(missingNameError)")
            return
        }
        #expect(key.stringValue == "name")
    }

    @Test func integrationWithGenerationOptions() {
        var options = GenerationOptions(temperature: 0.8)
        options[custom: OpenResponsesLanguageModel.self] = .init(
            toolChoice: .function(name: "getWeather"),
            allowedTools: ["getWeather"],
            topP: 0.9
        )
        let retrieved = options[custom: OpenResponsesLanguageModel.self]
        #expect(retrieved?.toolChoice == .function(name: "getWeather"))
        #expect(retrieved?.topP == 0.9)
        #expect(retrieved?.allowedTools?.count == 1)
    }

    @Test func nilProperties() {
        let options = OpenResponsesLanguageModel.CustomGenerationOptions()
        #expect(options.toolChoice == nil)
        #expect(options.allowedTools == nil)
        #expect(options.extraBody == nil)
    }
}

@Suite("Ollama CustomGenerationOptions")
struct OllamaCustomOptionsTests {
    @Test func typealiasIsDictionary() {
        // CustomGenerationOptions is a typealias to [String: JSONValue]
        let options: OllamaLanguageModel.CustomGenerationOptions = [
            "seed": .int(42),
            "repeat_penalty": .double(1.2),
        ]

        #expect(options.count == 2)
        #expect(options["seed"] == .int(42))
        #expect(options["repeat_penalty"] == .double(1.2))
    }

    @Test func equality() {
        let options1: OllamaLanguageModel.CustomGenerationOptions = [
            "seed": .int(42)
        ]
        let options2: OllamaLanguageModel.CustomGenerationOptions = [
            "seed": .int(42)
        ]

        #expect(options1 == options2)
    }

    @Test func codable() throws {
        let options: OllamaLanguageModel.CustomGenerationOptions = [
            "seed": .int(42),
            "stop": .array([.string("END")]),
        ]

        let data = try JSONEncoder().encode(options)
        let decoded = try JSONDecoder().decode(
            OllamaLanguageModel.CustomGenerationOptions.self,
            from: data
        )

        #expect(decoded == options)
    }

    @Test func integrationWithGenerationOptions() {
        var options = GenerationOptions(temperature: 0.8)
        options[custom: OllamaLanguageModel.self] = [
            "seed": .int(42),
            "repeat_penalty": .double(1.1),
            "stop": .array([.string("END"), .string("STOP")]),
        ]

        let retrieved = options[custom: OllamaLanguageModel.self]
        #expect(retrieved?["seed"] == .int(42))
        #expect(retrieved?["repeat_penalty"] == .double(1.1))
        #expect(retrieved?["stop"] == .array([.string("END"), .string("STOP")]))
    }

    @Test func emptyOptions() {
        let options: OllamaLanguageModel.CustomGenerationOptions = [:]
        #expect(options.isEmpty)
    }

    @Test func variousValueTypes() {
        let options: OllamaLanguageModel.CustomGenerationOptions = [
            "num_ctx": .int(4096),
            "top_p": .double(0.9),
            "penalize_newline": .bool(false),
            "stop": .array([.string("###")]),
        ]

        #expect(options["num_ctx"] == .int(4096))
        #expect(options["top_p"] == .double(0.9))
        #expect(options["penalize_newline"] == .bool(false))
        #expect(options["stop"] == .array([.string("###")]))
    }
}

@Suite("Gemini CustomGenerationOptions")
struct GeminiCustomOptionsTests {
    typealias Thinking = GeminiLanguageModel.CustomGenerationOptions.Thinking
    typealias ServerTool = GeminiLanguageModel.CustomGenerationOptions.ServerTool

    @Test func initialization() {
        let options = GeminiLanguageModel.CustomGenerationOptions(
            thinking: .dynamic,
            serverTools: [.googleSearch, .codeExecution]
        )

        #expect(options.thinking == .dynamic)
        #expect(options.serverTools?.count == 2)
    }

    @Test func thinkingModes() {
        let disabled = GeminiLanguageModel.CustomGenerationOptions(thinking: .disabled)
        let dynamic = GeminiLanguageModel.CustomGenerationOptions(thinking: .dynamic)
        let budgeted = GeminiLanguageModel.CustomGenerationOptions(thinking: .budget(1024))

        #expect(disabled.thinking == .disabled)
        #expect(dynamic.thinking == .dynamic)
        #expect(budgeted.thinking == .budget(1024))
    }

    @Test func thinkingExpressibleByLiteral() {
        let fromBool: Thinking = true
        let fromBoolFalse: Thinking = false
        let fromInt: Thinking = 2048

        #expect(fromBool == .dynamic)
        #expect(fromBoolFalse == .disabled)
        #expect(fromInt == .budget(2048))
    }

    @Test func serverToolTypes() {
        let options = GeminiLanguageModel.CustomGenerationOptions(
            serverTools: [
                .googleSearch,
                .urlContext,
                .codeExecution,
                .googleMaps(latitude: 37.7749, longitude: -122.4194),
            ]
        )

        #expect(options.serverTools?.count == 4)
    }

    @Test func equality() {
        let options1 = GeminiLanguageModel.CustomGenerationOptions(
            thinking: .dynamic,
            serverTools: [.googleSearch]
        )
        let options2 = GeminiLanguageModel.CustomGenerationOptions(
            thinking: .dynamic,
            serverTools: [.googleSearch]
        )

        #expect(options1 == options2)
    }

    @Test func inequality() {
        let options1 = GeminiLanguageModel.CustomGenerationOptions(thinking: .dynamic)
        let options2 = GeminiLanguageModel.CustomGenerationOptions(thinking: .disabled)
        let options3 = GeminiLanguageModel.CustomGenerationOptions(thinking: .budget(1024))

        #expect(options1 != options2)
        #expect(options1 != options3)
        #expect(options2 != options3)
    }

    @Test func integrationWithGenerationOptions() {
        var options = GenerationOptions(temperature: 0.7)
        options[custom: GeminiLanguageModel.self] = .init(
            thinking: .dynamic,
            serverTools: [.googleSearch, .codeExecution]
        )

        let retrieved = options[custom: GeminiLanguageModel.self]
        #expect(retrieved?.thinking == .dynamic)
        #expect(retrieved?.serverTools?.count == 2)
    }

    @Test func nilValuesUseModelDefaults() {
        let options = GeminiLanguageModel.CustomGenerationOptions()

        #expect(options.thinking == nil)
        #expect(options.serverTools == nil)
    }

    @Test func serverToolEquality() {
        let tool1 = ServerTool.googleMaps(latitude: 37.7749, longitude: -122.4194)
        let tool2 = ServerTool.googleMaps(latitude: 37.7749, longitude: -122.4194)
        let tool3 = ServerTool.googleMaps(latitude: 40.7128, longitude: -74.0060)

        #expect(tool1 == tool2)
        #expect(tool1 != tool3)
        #expect(ServerTool.googleSearch == ServerTool.googleSearch)
    }
}

#if MLX
    @Suite("MLX CustomGenerationOptions")
    struct MLXCustomOptionsTests {
        @Test func initialization() {
            let options = MLXLanguageModel.CustomGenerationOptions(
                kvCache: .init(
                    maxSize: 4096,
                    bits: 4,
                    groupSize: 64,
                    quantizedStart: 128
                ),
                userInputProcessing: nil,
                additionalContext: nil
            )
            #expect(options.kvCache.maxSize == 4096)
            #expect(options.kvCache.bits == 4)
            #expect(options.kvCache.groupSize == 64)
            #expect(options.kvCache.quantizedStart == 128)
        }

        @Test func integrationWithGenerationOptions() {
            var options = GenerationOptions(temperature: 0.7)
            options[custom: MLXLanguageModel.self] = .init(
                kvCache: .init(
                    maxSize: 2048,
                    bits: 8,
                    groupSize: 32,
                    quantizedStart: 256
                ),
                userInputProcessing: nil,
                additionalContext: nil
            )
            let retrieved = options[custom: MLXLanguageModel.self]
            #expect(retrieved?.kvCache.maxSize == 2048)
            #expect(retrieved?.kvCache.bits == 8)
            #expect(retrieved?.kvCache.groupSize == 32)
            #expect(retrieved?.kvCache.quantizedStart == 256)
        }

        // MARK: - SamplingMode → MLX derivation

        @Test func samplingDerivationGreedy() {
            let derived = samplingDerivedParameters(from: GenerationOptions(sampling: .greedy))
            #expect(derived.topP == nil)
            #expect(derived.topK == nil)
            #expect(derived.greedyTemperature == 0)
            #expect(derived.seed == nil)
        }

        @Test func samplingDerivationTopK() {
            let derived = samplingDerivedParameters(from: GenerationOptions(sampling: .random(top: 40, seed: 7)))
            #expect(derived.topK == 40)
            #expect(derived.topP == nil)
            #expect(derived.greedyTemperature == nil)
            #expect(derived.seed == 7)
        }

        @Test func samplingDerivationNucleus() {
            let derived = samplingDerivedParameters(
                from: GenerationOptions(sampling: .random(probabilityThreshold: 0.9, seed: 42))
            )
            #expect(derived.topP == 0.9)
            #expect(derived.topK == nil)
            #expect(derived.greedyTemperature == nil)
            #expect(derived.seed == 42)
        }

        @Test func samplingDerivationNil() {
            let derived = samplingDerivedParameters(from: GenerationOptions())
            #expect(derived.topP == nil)
            #expect(derived.topK == nil)
            #expect(derived.greedyTemperature == nil)
            #expect(derived.seed == nil)
        }

        // MARK: - Mapping precedence (custom-wins → sampling-fills → default)

        @Test(arguments: [false, true], [nil, 0, 7, UInt64.max] as [UInt64?])
        func samplingSeedIsPreserved(structured: Bool, seed: UInt64?) {
            for sampling: GenerationOptions.SamplingMode in [
                .random(top: 12, seed: seed), .random(probabilityThreshold: 0.9, seed: seed),
            ] {
                var options = GenerationOptions(sampling: sampling)
                let params = structured ? toStructuredGenerateParameters(options) : toGenerateParameters(options)
                #expect(params.seed == seed)

                options[custom: MLXLanguageModel.self] = .init(
                    kvCache: .default,
                    userInputProcessing: nil,
                    additionalContext: nil,
                    topP: 0.8,
                    topK: 5
                )
                let customParams = structured ? toStructuredGenerateParameters(options) : toGenerateParameters(options)
                #expect(customParams.seed == seed)
            }
        }

        @Test func samplingFillsWhenNoCustomBlock() {
            let params = toGenerateParameters(GenerationOptions(sampling: .random(top: 12)))
            #expect(params.topK == 12)  // top-k now reaches MLX via sampling
            #expect(params.topP == 1.0)  // untouched default
        }

        @Test func customBlockWinsOverSampling() {
            var options = GenerationOptions(sampling: .random(probabilityThreshold: 0.9))
            options[custom: MLXLanguageModel.self] = .init(
                kvCache: .default,
                userInputProcessing: nil,
                additionalContext: nil,
                topP: 0.3,
                topK: 5
            )
            let params = toGenerateParameters(options)
            #expect(params.topP == 0.3)  // custom wins over sampling's 0.9
            #expect(params.topK == 5)  // custom wins (sampling expressed no top-k)
        }

        @Test(arguments: [false, true])
        func greedyMapsToZeroTemperature(structured: Bool) {
            let options = GenerationOptions(sampling: .greedy)
            let params = structured ? toStructuredGenerateParameters(options) : toGenerateParameters(options)
            #expect(params.temperature == 0)
            #expect(params.seed == nil)
        }

        @Test(arguments: [false, true])
        func greedyWinsOverExplicitTemperature(structured: Bool) {
            let options = GenerationOptions(sampling: .greedy, temperature: 0.7)
            let params = structured ? toStructuredGenerateParameters(options) : toGenerateParameters(options)
            #expect(params.temperature == 0)
        }

        @Test(arguments: [false, true])
        func explicitTemperatureIsPreservedWithoutGreedy(structured: Bool) {
            for sampling: GenerationOptions.SamplingMode? in [
                nil, .random(top: 12), .random(probabilityThreshold: 0.9),
            ] {
                let options = GenerationOptions(sampling: sampling, temperature: 0.7)
                let params = structured ? toStructuredGenerateParameters(options) : toGenerateParameters(options)
                #expect(params.temperature == Float(0.7))
            }
        }

        // MARK: - Structured generation defaults and overrides

        @Test(arguments: [false, true])
        func structuredDefaultsArePreserved(withCustomBlock: Bool) {
            var options = GenerationOptions()
            if withCustomBlock {
                options[custom: MLXLanguageModel.self] = .default
            }
            let params = toStructuredGenerateParameters(options)
            #expect(params.temperature == Float(0.2))
            #expect(params.topP == Float(0.95))
            #expect(params.topK == 0)
            #expect(params.minP == 0)
            #expect(params.repetitionPenalty == Float(1.1))
            #expect(params.repetitionContextSize == 64)
            #expect(params.presencePenalty == nil)
            #expect(params.presenceContextSize == 20)
        }

        @Test(arguments: [false, true])
        func structuredSamplingFillsUnsetCustomValues(withCustomBlock: Bool) {
            var options = GenerationOptions(sampling: .random(probabilityThreshold: 0.8))
            if withCustomBlock {
                options[custom: MLXLanguageModel.self] = .default
            }
            let nucleusParams = toStructuredGenerateParameters(options)
            #expect(nucleusParams.topP == Float(0.8))
            #expect(nucleusParams.topK == 0)

            options.sampling = .random(top: 12)
            let topKParams = toStructuredGenerateParameters(options)
            #expect(topKParams.topK == 12)
            #expect(topKParams.topP == Float(0.95))
        }

        @Test(arguments: [
            GenerationOptions.SamplingMode.random(top: 40),
            GenerationOptions.SamplingMode.random(probabilityThreshold: 0.9),
        ])
        func structuredCustomValuesOverrideSamplingAndDefaults(sampling: GenerationOptions.SamplingMode) {
            var options = GenerationOptions(sampling: sampling, temperature: 0.7)
            options[custom: MLXLanguageModel.self] = .init(
                kvCache: .default,
                userInputProcessing: nil,
                additionalContext: nil,
                topP: 1.0,
                topK: 0,
                minP: 0.1,
                repetitionPenalty: 1.0,
                repetitionContextSize: 128,
                presencePenalty: 1.5,
                presenceContextSize: 64
            )
            let params = toStructuredGenerateParameters(options)
            #expect(params.temperature == Float(0.7))
            #expect(params.topP == 1.0)
            #expect(params.topK == 0)
            #expect(params.minP == Float(0.1))
            #expect(params.repetitionPenalty == 1.0)
            #expect(params.repetitionContextSize == 128)
            #expect(params.presencePenalty == Float(1.5))
            #expect(params.presenceContextSize == 64)
        }

        // MARK: - Presence penalty

        @Test(arguments: [false, true])
        func presencePenaltyIsOffByDefault(structured: Bool) {
            for sampling: GenerationOptions.SamplingMode? in [nil, .random(top: 12), .greedy] {
                for withCustomBlock in [false, true] {
                    var options = GenerationOptions(sampling: sampling)
                    if withCustomBlock {
                        options[custom: MLXLanguageModel.self] = .default
                    }
                    let params = structured ? toStructuredGenerateParameters(options) : toGenerateParameters(options)
                    #expect(params.presencePenalty == nil)
                    #expect(params.presenceContextSize == 20)
                }
            }
        }

        @Test(arguments: [false, true], [0, 1.5, -0.5] as [Float])
        func presencePenaltyIsForwarded(structured: Bool, penalty: Float) {
            var options = GenerationOptions(sampling: .random(top: 12))
            options[custom: MLXLanguageModel.self] = .init(
                kvCache: .default,
                userInputProcessing: nil,
                additionalContext: nil,
                presencePenalty: penalty,
                presenceContextSize: 64
            )
            let params = structured ? toStructuredGenerateParameters(options) : toGenerateParameters(options)
            #expect(params.presencePenalty == penalty)
            #expect(params.presenceContextSize == 64)
            // The presence options don't change the repetition defaults.
            #expect(params.repetitionPenalty == (structured ? Float(1.1) : nil))
            #expect(params.repetitionContextSize == (structured ? 64 : 20))
        }

        private static func presenceOptions(penalty: Float?, contextSize: Int?) -> GenerationOptions {
            var options = GenerationOptions()
            options[custom: MLXLanguageModel.self] = .init(
                kvCache: .default,
                userInputProcessing: nil,
                additionalContext: nil,
                presencePenalty: penalty,
                presenceContextSize: contextSize
            )
            return options
        }

        /// A new case would stop a client's exhaustive switch, like this one, from compiling.
        @Test(arguments: [MLXLanguageModelError.invalidVocabSize, .unsupportedJSONValueType])
        func errorCasesAreTheReleasedOnes(error: MLXLanguageModelError) {
            switch error {
            case .invalidVocabSize, .unsupportedJSONValueType:
                #expect(error.errorDescription?.isEmpty == false)
            }
        }

        @Test func presenceWindowValidation() throws {
            let maximum = Int(Int32.max)
            for size in [nil, 1, 20, maximum, 0, -1, Int.min] as [Int?] {
                #expect(throws: Never.self) {
                    try validatePresencePenalty(Self.presenceOptions(penalty: 1.5, contextSize: size))
                }
            }
            // A disabled penalty never uses its window, so any size is accepted.
            for penalty in [nil, 0] as [Float?] {
                #expect(throws: Never.self) {
                    try validatePresencePenalty(Self.presenceOptions(penalty: penalty, contextSize: Int.max))
                }
            }
            #expect(throws: Never.self) { try validatePresencePenalty(GenerationOptions()) }
            if Int.bitWidth > 32 {
                for penalty in [1.5, -0.5] as [Float] {
                    #expect(throws: MLXPresenceContextSizeError.self) {
                        try validatePresencePenalty(Self.presenceOptions(penalty: penalty, contextSize: Int.max))
                    }
                }
            }
        }

        /// A model whose load fails, so a request that reaches loading throws a different error.
        ///
        /// Creating an `MLXLanguageModel` sets MLX's cache limit, which needs MLX's Metal library,
        /// so the tests that use this model have the same gate as the MLX model tests.
        /// `presenceWindowValidation` checks the same rule without MLX.
        private static let unloadableModel = MLXLanguageModel(
            modelId: "missing-presence-penalty-model",
            directory: FileManager.default.temporaryDirectory
                .appendingPathComponent("missing-presence-penalty-model-\(UUID().uuidString)")
        )

        private static func respond(streaming: Bool, options: GenerationOptions) async throws {
            let session = LanguageModelSession(model: unloadableModel)
            if streaming {
                for try await _ in session.streamResponse(to: "Hello", options: options) {}
            } else {
                _ = try await session.respond(to: "Hello", options: options)
            }
        }

        @Test(.enabled(if: shouldRunMLXTests && Int.bitWidth > 32), arguments: [false, true])
        func oversizedPresenceWindowThrowsBeforeLoading(streaming: Bool) async throws {
            let oversized = try #require(Int(exactly: Int64(Int32.max) + 1))
            let options = Self.presenceOptions(penalty: 1.5, contextSize: oversized)
            await #expect(throws: MLXPresenceContextSizeError.self) {
                try await Self.respond(streaming: streaming, options: options)
            }
        }

        @Test(.enabled(if: shouldRunMLXTests && Int.bitWidth > 32), arguments: [false, true])
        func disabledPresencePenaltyIgnoresOversizedWindow(streaming: Bool) async throws {
            let oversized = try #require(Int(exactly: Int64(Int32.max) + 1))
            for penalty in [nil, 0] as [Float?] {
                let options = Self.presenceOptions(penalty: penalty, contextSize: oversized)
                // The request reaches loading, which fails for this model.
                let error = await #expect(throws: (any Error).self) {
                    try await Self.respond(streaming: streaming, options: options)
                }
                #expect(!(error is MLXPresenceContextSizeError))
            }
        }

        @Test func codable() throws {
            let options = MLXLanguageModel.CustomGenerationOptions(
                kvCache: .init(
                    maxSize: 8192,
                    bits: 4,
                    groupSize: 64,
                    quantizedStart: 0
                ),
                userInputProcessing: nil,
                additionalContext: nil
            )
            let data = try JSONEncoder().encode(options)
            let decoded = try JSONDecoder().decode(MLXLanguageModel.CustomGenerationOptions.self, from: data)
            #expect(decoded == options)
        }
    }
#endif

#if Llama
    @Suite("Llama CustomGenerationOptions")
    struct LlamaCustomOptionsTests {
        @Test func initialization() {
            let options = LlamaLanguageModel.CustomGenerationOptions(
                repeatPenalty: 1.2,
                repeatLastN: 128,
                frequencyPenalty: 0.1,
                presencePenalty: 0.1
            )

            #expect(options.repeatPenalty == 1.2)
            #expect(options.repeatLastN == 128)
            #expect(options.frequencyPenalty == 0.1)
            #expect(options.presencePenalty == 0.1)
        }

        @Test func mirostatModes() {
            let v1 = LlamaLanguageModel.CustomGenerationOptions(
                mirostat: .v1(tau: 5.0, eta: 0.1)
            )
            let v2 = LlamaLanguageModel.CustomGenerationOptions(
                mirostat: .v2(tau: 5.0, eta: 0.1)
            )

            #expect(v1.mirostat != nil)
            #expect(v2.mirostat != nil)
            #expect(v1 != v2)
        }

        @Test func equality() {
            let options1 = LlamaLanguageModel.CustomGenerationOptions(
                repeatPenalty: 1.1,
                repeatLastN: 64
            )
            let options2 = LlamaLanguageModel.CustomGenerationOptions(
                repeatPenalty: 1.1,
                repeatLastN: 64
            )

            #expect(options1 == options2)
        }

        @Test func codable() throws {
            let options = LlamaLanguageModel.CustomGenerationOptions(
                repeatPenalty: 1.2,
                repeatLastN: 128,
                mirostat: .v2(tau: 5.0, eta: 0.1)
            )

            let data = try JSONEncoder().encode(options)
            let decoded = try JSONDecoder().decode(
                LlamaLanguageModel.CustomGenerationOptions.self,
                from: data
            )

            #expect(decoded == options)
        }

        @Test func integrationWithGenerationOptions() {
            var options = GenerationOptions(temperature: 0.8)
            options[custom: LlamaLanguageModel.self] = .init(
                repeatPenalty: 1.2,
                repeatLastN: 128
            )

            let retrieved = options[custom: LlamaLanguageModel.self]
            #expect(retrieved?.repeatPenalty == 1.2)
            #expect(retrieved?.repeatLastN == 128)
        }
    }
#endif
