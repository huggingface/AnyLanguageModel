extension Character {
    /// Whether a JSON string that a model writes can have this character without an escape sequence.
    ///
    /// A replacement character marks a token that has only a part of a character.
    var isValidJSONStringCharacter: Bool {
        // A combining mark joins the quotation mark or the backslash before it into one character.
        unicodeScalars.allSatisfy { scalar in
            scalar != "\"" && scalar != "\\" && scalar != "\u{FFFD}" && scalar.properties.generalCategory != .control
        }
    }
}
