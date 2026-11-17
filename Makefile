CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -march=native -DNDEBUG -DEXP -DTM_NEW -Wall -Wextra -pthread
SRC = src/main.cpp src/bitboard.cpp src/position.cpp src/eval.cpp src/search.cpp src/nnue.cpp src/tune.cpp
EXE ?= bastion

NET ?= nets/bastion-n5.nnue

all:
	$(CXX) $(CXXFLAGS) $(EXTRA) $(SRC) -o $(EXE)
	cp $(NET) $(EXE).nnue

clean:
	rm -f $(EXE) $(EXE).exe $(EXE).nnue
