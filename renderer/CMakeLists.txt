cmake_minimum_required(VERSION 3.16)
project(neuromesh_renderer LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(FetchContent)

FetchContent_Declare(
    glfw
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG 3.3.8
)
FetchContent_Declare(
    glm
    GIT_REPOSITORY https://github.com/g-truc/glm.git
    GIT_TAG 0.9.9.8
)

set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)

FetchContent_MakeAvailable(glfw glm)

add_executable(neuromesh_viewer
    src/main.cpp
    src/renderer.cpp
    src/mesh.cpp
    src/camera.cpp
    src/animation.cpp
    third_party/glad/src/glad.c
)

target_include_directories(neuromesh_viewer PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/glad/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(neuromesh_viewer PRIVATE glfw glm::glm)

if(WIN32)
    target_link_libraries(neuromesh_viewer PRIVATE opengl32)
elseif(APPLE)
    find_library(OPENGL_LIB OpenGL)
    target_link_libraries(neuromesh_viewer PRIVATE ${OPENGL_LIB})
else()
    target_link_libraries(neuromesh_viewer PRIVATE GL dl)
endif()

file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/shaders
     DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
