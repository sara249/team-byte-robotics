import random


class Randomizer:
    randomizer = random.Random()

    @classmethod
    def setSeed(cls, value: int):
        cls.randomizer.seed(value)

    @classmethod
    def rand(cls) -> float:
        return cls.randomizer.random()