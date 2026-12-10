import Foundation
import Testing

@testable import AnyLanguageModel

@Suite("UTF8PieceDecoder")
struct UTF8PieceDecoderTests {
    private func decode(_ pieces: [[UInt8]]) -> String {
        var decoder = UTF8PieceDecoder()
        var text = ""
        for piece in pieces {
            text += decoder.append(piece)
        }
        return text + decoder.finish()
    }

    @Test func joinsAnEmojiSplitAcrossTwoPieces() {
        let bytes = Array("Hi 😀!".utf8)
        // "Hi " plus the first two bytes of the emoji, then its last two bytes plus "!".
        let text = decode([Array(bytes[0 ..< 5]), Array(bytes[5...])])
        #expect(text == "Hi 😀!")
        #expect(!text.contains("\u{FFFD}"))
    }

    @Test func joinsCJKCharactersSplitAcrossPieces() {
        let bytes = Array("日本語".utf8)
        // Each character is three bytes; cut inside the second character.
        let text = decode([Array(bytes[0 ..< 4]), Array(bytes[4 ..< 7]), Array(bytes[7...])])
        #expect(text == "日本語")
    }

    @Test func decodesOneBytePerPiece() {
        let sample = "Café ☕️ 日本語 👩‍🔬 done"
        #expect(decode(Array(sample.utf8).map { [$0] }) == sample)
    }

    @Test func emitsCompleteTextImmediately() {
        var decoder = UTF8PieceDecoder()
        #expect(decoder.append(Array("plain".utf8)) == "plain")
        let euro = Array("€".utf8)
        #expect(decoder.append(Array(euro[0 ..< 2])) == "")
        #expect(decoder.append([euro[2]]) == "€")
    }

    @Test func doesNotHoldInvalidBytes() {
        var decoder = UTF8PieceDecoder()
        // A stray continuation byte and an invalid lead byte pass straight through as U+FFFD.
        #expect(decoder.append([0x80, 0x41]) == "\u{FFFD}A")
        #expect(decoder.append([0xFF]) == "\u{FFFD}")
    }

    @Test func flushesAnUnfinishedCharacterAtTheEnd() {
        var decoder = UTF8PieceDecoder()
        #expect(decoder.append([0xF0, 0x9F]) == "")
        #expect(decoder.finish() == "\u{FFFD}")
        #expect(decoder.finish() == "")
    }
}
