/// Returns the tokens that end a turn in common chat templates.
///
/// A chat model's end token can differ from the token that ends its turns,
/// like `<|end|>` in Phi-3 and `<end_of_turn>` in Gemma.
///
/// - Parameter tokenID: Returns a token's ID, or `nil` if the vocabulary doesn't have it.
func turnEndTokens(tokenID: (String) -> Int?) -> Set<Int> {
    var names = ["<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<turn|>"]
    // In gpt-oss, `<|end|>` ends one message of a turn, and `<|return|>` ends the turn.
    if tokenID("<|return|>") == nil { names.append("<|end|>") }
    return Set(names.compactMap(tokenID))
}
