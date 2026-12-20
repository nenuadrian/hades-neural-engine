# The catch agent, a port of worldmodel/game.py of the shaders project, which learns a world model of the game while
# it plays and plans its moves with it. It reads game.slang from this folder and the position kernels of world.slang
# from the world-model example.
add_executable(catch_agent catch.cpp)
target_link_libraries(catch_agent PRIVATE hne_shaders)
target_compile_definitions(catch_agent PRIVATE
    CATCH_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    WORLDMODEL_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../worldmodel")
hne_shaders_runtime(catch_agent)
