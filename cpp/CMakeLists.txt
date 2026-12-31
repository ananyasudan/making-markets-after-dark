cmake_minimum_required(VERSION 3.20)
project(overnight_mm LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-Wall -Wextra -Wpedantic)

add_library(omm
  src/order_book.cpp
  src/mbo_file.cpp
  src/backtest.cpp
  src/features.cpp
  src/run.cpp
)
target_include_directories(omm PUBLIC include)

add_executable(replay tools/replay.cpp)
target_link_libraries(replay PRIVATE omm)

add_executable(backtest tools/backtest.cpp)
target_link_libraries(backtest PRIVATE omm)

enable_testing()
add_executable(test_order_book tests/test_order_book.cpp)
target_link_libraries(test_order_book PRIVATE omm)
add_test(NAME order_book COMMAND test_order_book)

add_executable(test_backtest tests/test_backtest.cpp)
target_link_libraries(test_backtest PRIVATE omm)
add_test(NAME backtest COMMAND test_backtest)

add_executable(features tools/features.cpp)
target_link_libraries(features PRIVATE omm)

# Python module `omm` (pybind11). Built when pybind11 is installed (pip3 install pybind11);
# the module lands in build/python/.
execute_process(COMMAND python3 -c "import pybind11; print(pybind11.get_cmake_dir())"
                OUTPUT_VARIABLE PYBIND11_CMAKE_DIR OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG QUIET HINTS "${PYBIND11_CMAKE_DIR}")
if(pybind11_FOUND)
  set_target_properties(omm PROPERTIES POSITION_INDEPENDENT_CODE ON)
  pybind11_add_module(omm_python ../python/bindings.cpp)
  target_link_libraries(omm_python PRIVATE omm)
  set_target_properties(omm_python PROPERTIES OUTPUT_NAME omm
                        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python")
  message(STATUS "Python module omm will be built in ${CMAKE_BINARY_DIR}/python")
else()
  message(STATUS "pybind11 not found: skipping the Python module (pip3 install pybind11)")
endif()
