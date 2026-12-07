# Tulpar 1.0 — Standalone C++17 UCI Chess Engine Makefile
# Targets: native (default), avxvnni, bmi2, avx2, popcnt, net, all, clean
# Options:
#   EVALFILE=tulpar_gen3_best.nnue   (embedded NNUE weights via .incbin)
#   EMBED=1                          (set EMBED=0 for external EvalFile build)
#   CXX=g++ / clang++

CXX         ?= g++
PYTHON      ?= python3
EVALFILE    ?= tulpar_gen3_best.nnue
NNUE_SHA256 ?= 9a2c914d0aaea967999fea2d9aedc8ba5a4af984cca069307dbeb20e985f324e
GITHUB_REPO ?= Resfiu/tulpar-engine
NNUE_URL    ?= https://github.com/$(GITHUB_REPO)/releases/download/net-tulp3/$(EVALFILE)
EMBED       ?= 1
EXE         ?= tulpar

SRCS = src/bitboard.cpp src/board.cpp src/tt.cpp src/nnue.cpp src/eval.cpp \
       src/search.cpp src/bench.cpp src/datagen.cpp src/uci.cpp src/main.cpp

ifeq ($(OS),Windows_NT)
	EXT := .exe
	LDFLAGS += -static -static-libgcc -static-libstdc++ -pthread -s -Wl,--stack,8388608
	RM_CMD = del /Q /F
else
	EXT :=
	LDFLAGS += -pthread -s
	RM_CMD = rm -f
endif

CXXFLAGS_BASE = -O3 -std=c++17 -DNDEBUG -fno-exceptions -Wall -Wextra -Wno-unused-parameter
ifeq ($(WERROR),1)
	CXXFLAGS_BASE += -Werror
endif
ifeq ($(EMBED),1)
	CXXFLAGS_BASE += -DTULPAR_EMBED_NNUE -DTULPAR_EVALFILE=$(EVALFILE)
	NET_DEP = net
else
	NET_DEP =
endif

FLAGS_NATIVE  = -march=native -DUSE_PEXT
FLAGS_AVXVNNI = -march=alderlake -mavx2 -mfma -mbmi2 -mpopcnt -mavxvnni -DUSE_PEXT
FLAGS_BMI2    = -march=haswell -mavx2 -mfma -mbmi2 -mpopcnt -DUSE_PEXT
# avx2 intentionally omits -mbmi2 / USE_PEXT so AMD Zen 1 / Zen+ / Zen 2 CPUs use fast Fancy Magics.
FLAGS_AVX2    = -msse4.2 -mpopcnt -mavx -mavx2 -mfma -mbmi
FLAGS_POPCNT  = -march=x86-64-v2 -msse4.2 -mpopcnt

.PHONY: native avxvnni bmi2 avx2 popcnt net all clean

net:
	$(PYTHON) scripts/fetch_net.py --file "$(EVALFILE)" --sha256 "$(NNUE_SHA256)" --url "$(NNUE_URL)"

native: $(NET_DEP) $(SRCS)
	$(CXX) $(CXXFLAGS_BASE) $(FLAGS_NATIVE) -o $(EXE)$(EXT) $(SRCS) $(LDFLAGS)

avxvnni: $(NET_DEP) $(SRCS)
	$(CXX) $(CXXFLAGS_BASE) $(FLAGS_AVXVNNI) -o $(EXE)-avxvnni$(EXT) $(SRCS) $(LDFLAGS)

bmi2: $(NET_DEP) $(SRCS)
	$(CXX) $(CXXFLAGS_BASE) $(FLAGS_BMI2) -o $(EXE)-bmi2$(EXT) $(SRCS) $(LDFLAGS)

avx2: $(NET_DEP) $(SRCS)
	$(CXX) $(CXXFLAGS_BASE) $(FLAGS_AVX2) -o $(EXE)-avx2$(EXT) $(SRCS) $(LDFLAGS)

popcnt: $(NET_DEP) $(SRCS)
	$(CXX) $(CXXFLAGS_BASE) $(FLAGS_POPCNT) -o $(EXE)-popcnt$(EXT) $(SRCS) $(LDFLAGS)

all: avxvnni bmi2 avx2 popcnt

clean:
	$(RM_CMD) $(EXE)$(EXT) $(EXE)-avxvnni$(EXT) $(EXE)-bmi2$(EXT) $(EXE)-avx2$(EXT) $(EXE)-popcnt$(EXT) *.o
