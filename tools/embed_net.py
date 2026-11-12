"""Writes a network file as a C array so the browser build can embed it.
Usage: python3 tools/embed_net.py nets/bastion-n2.nnue src/net_data.h"""
import sys
data = open(sys.argv[1], "rb").read()
with open(sys.argv[2], "w") as f:
    f.write("// Generated file, do not edit.\nstatic const unsigned char BASTION_NET[] = {\n")
    for i in range(0, len(data), 20):
        f.write(",".join(str(b) for b in data[i:i + 20]) + ",\n")
    f.write("};\n")
