FetchContent_Declare(portaudio
  URL      https://github.com/PortAudio/portaudio/archive/refs/tags/v19.7.0.tar.gz
  URL_HASH SHA256=5af29ba58bbdbb7bbcefaaecc77ec8fc413f0db6f4c4e286c40c3e1b83174fa0
)
# PortAudio 19.7 declares a 2.8 policy baseline. CMake 4 requires at
# least 3.5 even for dependencies, unless the caller sets a higher floor.
if(CMAKE_VERSION VERSION_GREATER_EQUAL 4.0 AND NOT DEFINED CMAKE_POLICY_VERSION_MINIMUM)
  set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
endif()
FetchContent_MakeAvailable(portaudio)
include_directories(${portaudio_SOURCE_DIR}/include)
