import random


class Randomizer:
    _randomizer = random.Random(0)
    _seed = 0

    @classmethod
    def seed(cls, value: int):
        cls._seed = value
        cls._randomizer.seed(value)

    @classmethod
    def rand(cls) -> float:
        return cls._randomizer.random()