import Testing

@testable import AnyLanguageModel

#if Llama
    /// Tests which chat templates give the prompt of a structured response an empty thought.
    @Suite("LlamaLanguageModel empty thought")
    struct LlamaEmptyThoughtTests {
        @Test(arguments: [
            // Qwen3
            #"""
            {%- if add_generation_prompt %}
                {{- '<|im_start|>assistant\n' }}
                {%- if enable_thinking is defined and enable_thinking is false %}
                    {{- '<think>\n\n</think>\n\n' }}
                {%- endif %}
            {%- endif %}
            """#,
            // Qwen3.5, whose small models don't think by default
            #"""
            {%- if add_generation_prompt %}
                {{- '<|im_start|>assistant\n' }}
                {%- if enable_thinking is defined and enable_thinking is true %}
                    {{- '<think>\n' }}
                {%- else %}
                    {{- '<think>\n\n</think>\n\n' }}
                {%- endif %}
            {%- endif %}
            """#,
        ])
        func templateWithAnEmptyThought(template: String) {
            #expect(LlamaLanguageModel.emptyThought(in: template) == "<think>\n\n</think>\n\n")
        }

        @Test(arguments: [
            nil,
            // Gemma 3
            #"{%- if add_generation_prompt -%}{{'<start_of_turn>model\n'}}{%- endif -%}"#,
            // Thoughts that an app can't turn off
            #"{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n<think>\n' }}{%- endif %}"#,
            #"{{- '<|im_start|>assistant\n<think>\n\n</think>\n\n' + content }}"#,
            // LFM3 and GLM write an empty thought without these line breaks.
            #"{%- if enable_thinking -%}{{- "<think>" -}}{%- else -%}{{- "<think></think>" -}}{%- endif -%}"#,
            #"{{'<think></think>\n' if (enable_thinking is defined and not enable_thinking) else ''}}"#,
        ])
        func templateWithoutThisEmptyThought(template: String?) {
            #expect(LlamaLanguageModel.emptyThought(in: template) == nil)
        }
    }
#endif
