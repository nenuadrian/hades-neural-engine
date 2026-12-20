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
    hne_shaders_runtime(gpt2_check_llmc)

    add_subdirectory(matmul)
endif()
