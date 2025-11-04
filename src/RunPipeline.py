from pathlib import Path

from InputParsing import *
from Plotting import *
from src.InputParsing.InstanceParser import readInstance, writeInstance

import os

from src.Plotting.InstanceVisualizer import printInstanceToConsole

instanceFilePath = Path(os.getcwd()).parent / "Dataset" / "DemoInstanceFile.tmp"
instance = readInstance(instanceFilePath)
printInstanceToConsole(instance)
writeInstance(instance, Path(os.getcwd()).parent / "Dataset" / "TestWriteback.tmp")