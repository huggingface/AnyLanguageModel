import AnyLanguageModel

/// Types that contain themselves, directly or through each other.
enum Recursive {
    @Generable(description: "A part of a tree")
    struct Tree: Equatable {
        @Guide(description: "One word")
        var name: String
        @Guide(description: "The parts below this one", .maximumCount(3))
        var children: [Tree]
    }

    @Generable(description: "A person")
    struct Person: Equatable {
        var name: String
        var teams: [Team]?
    }

    @Generable(description: "A team")
    struct Team: Equatable {
        var members: [Person]
        var partners: [Team]
    }

    @Generable(description: "A calculation")
    indirect enum Expression: Equatable {
        case number(Int)
        case negative(Expression)
        case sum(Expression, Expression)
    }

    @Generable(description: "A folder")
    struct Folder: Equatable {
        var entries: [Entry]
    }

    @Generable(description: "Something in a folder")
    enum Entry: Equatable {
        case file(name: String)
        case folder(Folder)
    }
}
