CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -march=native -DNDEBUG -DEXP -DTM_NEW -Wall -Wextra -pthread
SRC = src/main.cpp src/bitboard.cpp src/position.cpp src/eval.cpp src/search.cpp src/nnue.cpp src/smallnn.cpp src/tune.cpp src/threatnet.cpp src/threats.cpp src/syzygy.cpp
EXE ?= bastion

NET ?= nets/bastion-n6.nnue
SMALL_NET ?=
ifeq ($(OS),Windows_NT)
CXXFLAGS += -Wa,-muse-unaligned-vector-move
LDFLAGS += -Wl,--stack,8388608 -static
ifeq ($(MSYSTEM),)
CP_NET = cmd /c copy /Y "$(subst /,\,$(NET))" "$(subst /,\,$(EXE)).nnue" >nul
ifneq ($(SMALL_NET),)
CP_SMALL = cmd /c copy /Y "$(subst /,\,$(SMALL_NET))" "$(subst /,\,$(EXE)).small.nnue" >nul
endif
CLEAN_CMD = -cmd /c del /F /Q "$(subst /,\,$(EXE))" "$(subst /,\,$(EXE)).exe" "$(subst /,\,$(EXE)).nnue" "$(subst /,\,$(EXE)).small.nnue" 2>nul
endif
endif
CP_NET ?= cp $(NET) $(EXE).nnue
ifneq ($(SMALL_NET),)
CP_SMALL ?= cp $(SMALL_NET) $(EXE).small.nnue
endif
CLEAN_CMD ?= rm -f $(EXE) $(EXE).exe $(EXE).nnue $(EXE).small.nnue

all:
	$(CXX) $(CXXFLAGS) $(EXTRA) $(SRC) $(LDFLAGS) -o $(EXE)
	$(CP_NET)
	$(CP_SMALL)

clean:
	$(CLEAN_CMD)
