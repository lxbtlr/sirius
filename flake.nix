{
  #   nix develop -c make         # build the library, tests and DuckDB extension
  #   nix build .#sirius          # sandboxed build of the DuckDB extension
  description = "Sirius (GPU-stripped, upmem-strip branch) build environment";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    # DuckDB is built from git submodules (Nix >= 2.27).
    self.submodules = true;
  };

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});

      buildTools = pkgs: with pkgs; [
        cmake          # Sirius requires >= 3.30.4
        ninja
        gnumake
        pkg-config
        git            # version stamping and DuckDB's revision lookup
        python3
        sccache        # the top-level Makefile's default compiler launcher
        mold           # the top-level Makefile's default linker
      ];

      libs = pkgs: with pkgs; [
        spdlog
        yaml-cpp
        abseil-cpp
        openssl
        zlib
        curl           # test fixtures only
        catch2_3
      ];
    in
    {
      packages = forAllSystems (pkgs: rec {
        sirius = pkgs.stdenv.mkDerivation {
          pname = "sirius-upmem-strip";
          version = self.shortRev or self.dirtyShortRev or "dev";
          src = self;

          nativeBuildInputs = buildTools pkgs;
          buildInputs = libs pkgs;

          # The Makefile runs the CMake presets itself.
          dontUseCmakeConfigure = true;
          dontUseNinjaBuild = true;
          enableParallelBuilding = true;

          # The sandbox has no network: stop FetchContent and git from reaching out.
          FETCHCONTENT_FULLY_DISCONNECTED = "ON";
          GIT_CONFIG_GLOBAL = "/dev/null";

          preBuild = ''
            export HOME=$TMPDIR
            export SCCACHE_DIR=$TMPDIR/sccache
            export CMAKE_BUILD_PARALLEL_LEVEL=$NIX_BUILD_CORES
          '';

          # SIRIUS_CMAKE_FLAGS defaults to sccache + mold; drop mold, keep the rest default.
          # TEST_BUILD_TARGET= skips the unit-test binary for a faster build.
          makeFlags = [
            "SIRIUS_CMAKE_FLAGS=-DCMAKE_C_COMPILER_LAUNCHER=sccache -DCMAKE_CXX_COMPILER_LAUNCHER=sccache -DSIRIUS_BUILD_TESTS=OFF"
            "TEST_BUILD_TARGET="
          ];
          buildFlags = [ "sirius-duckdb" ];

          installPhase = ''
            runHook preInstall
            install -Dm644 sirius-duckdb/build/release/extension/sirius/sirius.duckdb_extension \
              $out/lib/duckdb/sirius.duckdb_extension
            if [ -x sirius-duckdb/build/release/duckdb ]; then
              install -Dm755 sirius-duckdb/build/release/duckdb $out/bin/duckdb
            fi
            if [ -d build/release/install ]; then
              cp -r build/release/install/. $out/
            fi
            runHook postInstall
          '';

          meta.platforms = systems;
        };
        default = sirius;
      });

      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          packages = buildTools pkgs ++ libs pkgs ++ (with pkgs; [
            gdb
            clang-tools
            gnused
            findutils
            gawk
          ]);
          shellHook = ''
            export SCCACHE_DIR=''${SCCACHE_DIR:-$PWD/.sccache}
          '';
        };
      });
    };
}
