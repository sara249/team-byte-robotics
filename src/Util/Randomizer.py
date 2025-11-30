import random
from typing import List


class Randomizer:
    randomizer = random.Random()
    current_seed = None

    @classmethod
    def setSeed(cls, value: int) -> None:
        cls.randomizer.seed(value)
        cls.current_seed = value

    @classmethod
    def rand(cls) -> float:
        return cls.randomizer.random()

    @classmethod
    def choice(cls, list: List):
        return cls.randomizer.choice(list)

    @classmethod
    def shuffle(cls, list: List) -> List:
        cls.randomizer.shuffle(list)
        return list

    @classmethod
    def randInt(cls, start:int, end:int) -> int:
        return cls.randomizer.randint(start, end)
    
    @classmethod
    def getSeed(cls):
        return cls.current_seed