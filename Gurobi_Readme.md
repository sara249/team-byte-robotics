Step 1: get license "WLS" with uni network/eduvpn
Step 2: download gurobi optimizer: https://www.gurobi.com/downloads/gurobi-software/
Step 3: use key "grbgetkey ....." as command in bash
Step 4: save license file in directory (copy path!)
Step 5: run in bash:  % echo 'export GRB_LICENSE_FILE= *INSERT FILEPATH HERE* ' >> ~/.zshrc
source ~/.zshrc
Step 6: Test if path is correct with: echo $GRB_LICENSE_FILE
Step 7: make sure gurobipy is installed in env