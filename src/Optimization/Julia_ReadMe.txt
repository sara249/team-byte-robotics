Check the Documentation on https://pyjulia.readthedocs.io/en/latest/installation.html

Step 1: install julia from website https://julialang.org/
    !!!!!! Important: Use Julia Long-term support (LTS): v1.10.10 the later versions will not work
    Your python installation must be able to call command line program julia. 
    If your installer does not add the Julia binary directory to your PATH, you will have to add it. 
    An alias will not work.

Step 2: Install PyJulia
    CMD:
    pip install julia

    Python:
    >>> import julia
    >>> julia.install()

Step 3: Install Julia packages required by PyJulia
    Im Julia REPL:
        julia> using Pkg
        julia> Pkg.add("PyCall")

Set 4: (Optional) If it still does not work
    1. Get current used Python installation:
        CMD:
        Get-Command python | Select-Object Source
    2. Open Julia REPL and set Python-Path manually:
        ENV["PYTHON"] = raw"C:\Users\python.exe"
    3. Install PyCall 
        using Pkg
        Pkg.add("PyCall")
    4. Force Build
        Pkg.build("PyCall")
    5. Optional: Check if PyCall uses the right Python
        using PyCall
        println(PyCall.pyprogramname)
        println(PyCall.pyversion)

For using the GLNS_dev pack:
In the Julia REPL:
julia> ]
pkg> dev /path/to/GLNS_dev  (Bsp. C:/Users/QPC_Robotics/team-byte-robotics/src/Optimization/GLNS_dev)