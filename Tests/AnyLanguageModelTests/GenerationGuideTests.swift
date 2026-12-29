import Foundation
import Testing

@testable import AnyLanguageModel

@Suite("GenerationGuide")
struct GenerationGuideTests {
    @Test func stringFactoriesAreCallable() {
        _ = GenerationGuide<String>.constant("fixed")
        _ = GenerationGuide<String>.anyOf(["red", "green", "blue"])
        _ = GenerationGuide<String>.pattern(#/^[a-z]+$/#)
    }

    @Test func intFactoriesSetBounds() {
        let minimum = GenerationGuide<Int>.minimum(1)
        let maximum = GenerationGuide<Int>.maximum(10)
        let range = GenerationGuide<Int>.range(2 ... 8)

        #expect(minimum.minimum == .integer(1))
        #expect(minimum.maximum == nil)
        #expect(maximum.minimum == nil)
        #expect(maximum.maximum == .integer(10))
        #expect(range.minimum == .integer(2))
        #expect(range.maximum == .integer(8))
    }

    @Test func floatFactoriesSetBounds() {
        let minimum = GenerationGuide<Float>.minimum(1.25)
        let maximum = GenerationGuide<Float>.maximum(9.75)
        let range = GenerationGuide<Float>.range(2.5 ... 8.5)

        #expect(minimum.minimum == .floatingPoint(1.25))
        #expect(maximum.maximum == .floatingPoint(9.75))
        #expect(range.minimum == .floatingPoint(2.5))
        #expect(range.maximum == .floatingPoint(8.5))
    }

    @Test func doubleFactoriesSetBounds() {
        let minimum = GenerationGuide<Double>.minimum(0.1)
        let maximum = GenerationGuide<Double>.maximum(0.9)
        let range = GenerationGuide<Double>.range(0.2 ... 0.8)

        #expect(minimum.minimum == .floatingPoint(0.1))
        #expect(maximum.maximum == .floatingPoint(0.9))
        #expect(range.minimum == .floatingPoint(0.2))
        #expect(range.maximum == .floatingPoint(0.8))
    }

    @Test func decimalFactoriesSetBounds() {
        let minimum = GenerationGuide<Decimal>.minimum(Decimal(string: "1.5")!)
        let maximum = GenerationGuide<Decimal>.maximum(Decimal(string: "9.5")!)
        let range = GenerationGuide<Decimal>.range(Decimal(string: "2.5")! ... Decimal(string: "8.5")!)

        #expect(minimum.minimum == .floatingPoint(1.5))
        #expect(maximum.maximum == .floatingPoint(9.5))
        #expect(range.minimum == .floatingPoint(2.5))
        #expect(range.maximum == .floatingPoint(8.5))
    }

    /// `Float` has no exact 0.1, and `NSDecimalNumber.doubleValue` makes 0.011 larger.
    @Test func boundsAreTheNumbersInTheCode() throws {
        #expect(GenerationGuide<Float>.minimum(0.1).minimum == .floatingPoint(0.1))
        #expect(GenerationGuide<Float>.maximum(0.9).maximum == .floatingPoint(0.9))
        let floats = GenerationGuide<Float>.range(-0.7 ... 3.4e38)
        #expect(floats.minimum == .floatingPoint(-0.7))
        #expect(floats.maximum == .floatingPoint(3.4e38))

        let small = try #require(Decimal(string: "0.011"))
        let large = try #require(Decimal(string: "0.014"))
        #expect(GenerationGuide<Decimal>.minimum(small).minimum == .floatingPoint(0.011))
        #expect(GenerationGuide<Decimal>.maximum(large).maximum == .floatingPoint(0.014))
        let decimals = GenerationGuide<Decimal>.range(small ... large)
        #expect(decimals.minimum == .floatingPoint(0.011))
        #expect(decimals.maximum == .floatingPoint(0.014))
    }

    @Test func arrayFactoriesSetCountBounds() {
        let minimum = GenerationGuide<[String]>.minimumCount(1)
        let maximum = GenerationGuide<[String]>.maximumCount(5)
        let range = GenerationGuide<[String]>.count(2 ... 4)
        let exact = GenerationGuide<[String]>.count(3)
        let element = GenerationGuide<[String]>.element(.constant("x"))

        #expect(minimum.minimumCount == 1)
        #expect(maximum.maximumCount == 5)
        #expect(range.minimumCount == 2)
        #expect(range.maximumCount == 4)
        #expect(exact.minimumCount == 3)
        #expect(exact.maximumCount == 3)
        #expect(element.minimumCount == nil)
        #expect(element.maximumCount == nil)
    }
}
