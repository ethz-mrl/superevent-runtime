# Event loaders: readers turning recorded event streams (.csv, .h5, Prophesee .raw) into the
# EventsSoA chunks consumed by superevent::superevent. Kept as a separate target so that the core
# detector stays free of the HDF5 / Metavision dependencies: consumers doing live inference only
# link superevent::superevent and never need those installed.

set(LOADERS_LIB_NAME superevent_event_loaders)

add_library(${LOADERS_LIB_NAME}
    src/event_loader_interface.cpp
    src/csv_event_loader.cpp
    src/hdf5_event_loader.cpp
    src/synced_raw_event_loader.cpp
    src/multi_cam_event_loader.cpp
)

target_include_directories(${LOADERS_LIB_NAME}
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_link_libraries(${LOADERS_LIB_NAME}
    PUBLIC
        superevent::superevent
    PRIVATE
        glog::glog
)

target_compile_features(${LOADERS_LIB_NAME} PUBLIC cxx_std_${SUPEREVENT_CXX_STANDARD})

if(HAVE_H5CPP)
    # FindHDF5 probes the HDF5 installation with a try_compile() of a .c file, which fails unless C
    # is an enabled language of this build.
    enable_language(C)
    # h5cpp appears in hdf5_event_loader.hpp, so both the definition and the dependency are PUBLIC.
    find_package(HDF5 REQUIRED COMPONENTS C HL)
    # h5cpp (ess-dmsc) is a separate library from the HDF5 C one
    find_package(h5cpp REQUIRED)
    target_compile_definitions(${LOADERS_LIB_NAME} PUBLIC SUPEREVENT_HAVE_H5CPP)
    target_link_libraries(${LOADERS_LIB_NAME} PUBLIC h5cpp::h5cpp)
endif()

if(HAVE_OPENEB)
    # SyncedRawEventLoader uses the Metavision SyncedCameraStreamsSlicer API to decode Prophesee
    # .raw (e.g. EVT2/EVT3) recordings. SUPEREVENT_HAVE_OPENEB is already defined PUBLIC by the
    # core library.
    find_package(MetavisionSDK COMPONENTS core stream REQUIRED)
    target_link_libraries(${LOADERS_LIB_NAME} PUBLIC
        MetavisionSDK::core
        MetavisionSDK::stream
    )
endif()

# The target is named superevent_event_loaders so the library file and any parent project (e.g.
# okvis) see an unambiguous name, but it is exported as superevent::event_loaders so that
# find_package() and add_subdirectory() consumers can use the same name.
set_target_properties(${LOADERS_LIB_NAME} PROPERTIES EXPORT_NAME event_loaders)
add_library(superevent::event_loaders ALIAS ${LOADERS_LIB_NAME})

install(TARGETS ${LOADERS_LIB_NAME} EXPORT supereventTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(DIRECTORY include/superevent DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    FILES_MATCHING PATTERN "*.hpp")
