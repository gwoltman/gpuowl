# Checks src/KernelOptions.h, the tables of which kernel uses which option, against src/cl with the C preprocessor (no GPU).
# Run it after changing either:   make -C test/kernel-options

SRC = ../../src

check: check_kernel_options
	./check_kernel_options $(SRC)

check_kernel_options: check_kernel_options.cpp $(SRC)/KernelOptions.h $(SRC)/common.h
	$(CXX) -std=c++20 -O2 -Wall -Wextra -I$(SRC) -o $@ check_kernel_options.cpp -pthread

clean:
	rm -f check_kernel_options
