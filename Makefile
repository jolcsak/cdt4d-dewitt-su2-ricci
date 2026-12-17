CXX      ?= c++
CXX_MAC  ?= clang++
CXX_LIN  ?= g++
NVCC     ?= nvcc
CUDA_ARCH ?= sm_86
PYTHON   ?= python3

CXXFLAGS_BASE = -O3 -std=c++20 -fno-math-errno -Wall -Wextra -Werror -pthread
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Linux)
  CXXFLAGS_PORTABLE = $(CXXFLAGS_BASE) -Wno-array-bounds
else
  CXXFLAGS_PORTABLE = $(CXXFLAGS_BASE)
endif

SRC_CPU = engine/cdt4d_engine.cpp
SRC_CU  = engine/cdt4d_cuda.cu
SRC_MTL = engine/cdt4d_metal.mm
HDRS    = engine/cdt4d_common.hpp engine/cdt4d_manifold.hpp engine/cdt4d_cuda.hpp engine/cdt4d_metal.hpp
BIN_CPU = build/cdt4d_engine
OBJ_CU  = build/cdt4d_cuda.o
OBJ_MTL = build/cdt4d_metal.o

.PHONY: all build build-native build-metal build-cuda verify figures papers clean

all: build

build: $(BIN_CPU)

$(BIN_CPU): $(SRC_CPU) $(HDRS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS_PORTABLE) $(SRC_CPU) -o $(BIN_CPU)

build-native: $(SRC_CPU) $(HDRS)
	@mkdir -p build
ifeq ($(UNAME_S),Darwin)
	$(CXX_MAC) $(CXXFLAGS_BASE) -mcpu=native $(SRC_CPU) -o $(BIN_CPU)
else
	$(CXX_LIN) $(CXXFLAGS_BASE) -Wno-array-bounds -march=native $(SRC_CPU) -o $(BIN_CPU)
endif

build-metal: $(SRC_CPU) $(SRC_MTL) $(HDRS)
	@mkdir -p build
	$(CXX_MAC) $(CXXFLAGS_BASE) -ObjC++ -fobjc-arc -mcpu=native -c $(SRC_MTL) -o $(OBJ_MTL)
	$(CXX_MAC) $(CXXFLAGS_BASE) -mcpu=native -DCDT4D_METAL $(SRC_CPU) $(OBJ_MTL) -framework Metal -framework Foundation -o $(BIN_CPU)

build-cuda: $(SRC_CPU) $(SRC_CU) $(HDRS)
	@mkdir -p build
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) -allow-unsupported-compiler -Xcompiler "-O3 -Wall -Wextra" -c $(SRC_CU) -o $(OBJ_CU)
	$(CXX_LIN) $(CXXFLAGS_BASE) -Wno-array-bounds -march=native -DCDT4D_CUDA $(SRC_CPU) $(OBJ_CU) -L/usr/lib/x86_64-linux-gnu -L/usr/local/cuda/lib64 -lcudart -o $(BIN_CPU)

verify: build
	$(PYTHON) -W error -B scripts/verify_cdt4d_core_and_pachner.py
	$(PYTHON) -W error -B scripts/verify_dewitt_measure_and_decoupling.py
	$(PYTHON) -W error -B scripts/verify_su2_and_quantum_ricci.py

figures:
	SOURCE_DATE_EPOCH=0 $(PYTHON) -W error -B scripts/generate_figures.py

visuals:
	SOURCE_DATE_EPOCH=0 $(PYTHON) -W error -B scripts/generate_visualizations.py

papers: figures
	cd papers/paper1_dewitt_measure && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex
	cd papers/paper2_su2_ricci_frontier && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex

clean:
	rm -rf build papers/paper1_dewitt_measure/*.aux papers/paper1_dewitt_measure/*.log papers/paper1_dewitt_measure/*.out papers/paper2_su2_ricci_frontier/*.aux papers/paper2_su2_ricci_frontier/*.log papers/paper2_su2_ricci_frontier/*.out
