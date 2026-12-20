if(HNE_BUILD_TRAINING AND HNE_BUILD_INFERENCE)
    add_executable(train_cartpole
        cartpole/train_cartpole.cpp
    )
    target_link_libraries(train_cartpole PRIVATE hne_training hne_inference)
endif()

# Shader training examples, on Metal, Vulkan or CUDA through hne_shaders
if(HNE_BUILD_SHADERS)
    add_executable(gpt2_check_llmc gpt2/check_llmc.cpp)
    target_link_libraries(gpt2_check_llmc PRIVATE hne_shaders)
    add_executable(nanochat_check nanochat/check.cpp)
    target_link_libraries(nanochat_check PRIVATE hne_shaders)
    add_executable(tinystories_train tinystories/train.cpp)
    target_link_libraries(tinystories_train PRIVATE hne_shaders nlohmann_json::nlohmann_json)
    add_executable(shaders_bench bench/bench.cpp)
    target_link_libraries(shaders_bench PRIVATE hne_shaders nlohmann_json::nlohmann_json)
    foreach(t gpt2_check_llmc nanochat_check tinystories_train shaders_bench)
        hne_shaders_runtime(${t})
    endforeach()

    add_subdirectory(matmul)
    add_subdirectory(worldmodel)
    add_subdirectory(catch)
endif()
