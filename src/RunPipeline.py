from pathlib import Path

from InputParsing import *
from Plotting import *
from src.InputParsing.InstanceParser import readInstance

import os

from src.Plotting.InstanceVisualizer import printInstanceToConsole

instanceFilePath = Path(os.getcwd()).parent / "Dataset" / "DemoInstanceFile.tmp"
printInstanceToConsole(readInstance(instanceFilePath))