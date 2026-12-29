import Testing

@testable import AnyLanguageModel

@Suite("Character Extensions")
struct CharacterExtensionsTests {
    private func character(_ string: String) -> Character {
        string.first!
    }

    @Test func isValidJSONStringCharacterAcceptsExpectedCharacters() {
        #expect(character("A").isValidJSONStringCharacter)
        #expect(character("7").isValidJSONStringCharacter)
        #expect(character(" ").isValidJSONStringCharacter)
        #expect(character("😀").isValidJSONStringCharacter)
        #expect(character("é").isValidJSONStringCharacter)
    }

    @Test(arguments: [
        "—", "–", "…", "•", "“", "”", "‘", "’", "«", "¿", "。", "，", "】", "°", "€", "£", "×", "≤", "\u{94D}",
    ])
    func isValidJSONStringCharacterAcceptsPunctuationAndSymbols(text: String) {
        #expect(character(text).isValidJSONStringCharacter)
    }

    @Test func isValidJSONStringCharacterRejectsDisallowedCharacters() {
        let control = Character(UnicodeScalar(0x1F)!)

        #expect(!character("\\").isValidJSONStringCharacter)
        #expect(!character("\"").isValidJSONStringCharacter)
        #expect(!control.isValidJSONStringCharacter)
        #expect(!character("\n").isValidJSONStringCharacter)
        #expect(!character("\u{85}").isValidJSONStringCharacter)
        // A token with only a part of a character decodes to a replacement character.
        #expect(!character("\u{FFFD}").isValidJSONStringCharacter)
        // A combining mark makes one character with the quotation mark or the backslash before it.
        #expect(!character("\"\u{301}").isValidJSONStringCharacter)
        #expect(!character("\\\u{301}").isValidJSONStringCharacter)
    }
}
