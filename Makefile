CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -march=native -DNDEBUG -DEXP -DTM_NEW -Wall -Wextra -pthread
SRC = src/main.cpp src/bitboard.cpp src/position.cpp src/eval.cpp src/search.cpp src/nnue.cpp src/tune.cpp src/threatnet.cpp src/threats.cpp
EXE ?= bastion

NET ?= nets/bastion-n6.nnue
ifeq ($(OS),Windows_NT)
LDFLAGS += -Wl,--stack,8388608 -static
ifeq ($(MSYSTEM),)
CP_NET = cmd /c copy /Y "$(subst /,\,$(NET))" "$(subst /,\,$(EXE)).nnue" >nul
CLEAN_CMD = -cmd /c del /F /Q "$(subst /,\,$(EXE))" "$(subst /,\,$(EXE)).exe" "$(subst /,\,$(EXE)).nnue" 2>nul
endif
endif
CP_NET ?= cp $(NET) $(EXE).nnue
CLEAN_CMD ?= rm -f $(EXE) $(EXE).exe $(EXE).nnue

all:
	$(CXX) $(CXXFLAGS) $(EXTRA) $(SRC) $(LDFLAGS) -o $(EXE)
	$(CP_NET)

clean:
	$(CLEAN_CMD)
