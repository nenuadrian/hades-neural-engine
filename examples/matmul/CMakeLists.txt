# The matrix-product benchmark, with the naive kernel (naive.slang) next to the program, which adds this folder to the
# shader search paths.
add_executable(matmul_bench bench.cpp)
target_link_libraries(matmul_bench PRIVATE hne_shaders)
target_compile_definitions(matmul_bench PRIVATE MATMUL_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
hne_shaders_runtime(matmul_bench)
