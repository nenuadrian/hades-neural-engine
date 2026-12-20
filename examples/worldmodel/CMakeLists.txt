# The falling-balls world-model loop, a port of worldmodel/loop.py of the shaders project. The kernels of the world
# (world.slang) sit next to the program, which adds this folder to the shader search paths.
add_executable(worldmodel_loop loop.cpp)
target_link_libraries(worldmodel_loop PRIVATE hne_shaders)
target_compile_definitions(worldmodel_loop PRIVATE WORLDMODEL_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
hne_shaders_runtime(worldmodel_loop)
