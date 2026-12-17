# Dependencies. DuckDB is built from source by sirius-duckdb-provider.cmake.
find_package(spdlog REQUIRED CONFIG)
find_package(yaml-cpp REQUIRED CONFIG)
find_package(absl REQUIRED CONFIG)
find_package(PkgConfig REQUIRED)
find_package(OpenSSL REQUIRED)
find_package(ZLIB REQUIRED)
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

# Only the test fixtures call libcurl.
if(SIRIUS_BUILD_TESTS)
  if(VCPKG_BUILD)
    # The CMake target includes curl's private static dependencies.
    find_package(CURL CONFIG REQUIRED)
    set(SIRIUS_CURL_TARGET CURL::libcurl)
  else()
    pkg_check_modules(CURL REQUIRED IMPORTED_TARGET libcurl)
    set(SIRIUS_CURL_TARGET PkgConfig::CURL)
  endif()
endif()
