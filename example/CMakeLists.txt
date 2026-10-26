cmake_minimum_required(VERSION 3.18)
project(superevent_examples LANGUAGES C CXX)

# Define your main example executable
add_executable(visualize_stereo_correspondences src/visualize_stereo_correspondences.cpp)

# Force the compiled executable binary straight into the root 'build' directory
set_target_properties(visualize_stereo_correspondences PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

# superevent::event_loaders pulls in superevent::superevent (and with it OpenCV, LibTorch and glog)
# along with the HDF5/Metavision dependencies of the enabled loaders.
target_link_libraries(visualize_stereo_correspondences
    PRIVATE
        superevent::event_loaders
        yaml-cpp
        ${OpenCV_LIBS}
)

# Ensure the executable has the OpenCV headers in scope
target_include_directories(visualize_stereo_correspondences PRIVATE ${OpenCV_INCLUDE_DIRS})
