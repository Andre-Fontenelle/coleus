#!/usr/bin/env bash
# Build static, position-independent sequential MUMPS (libseq, PORD ordering, no OpenMP)
# plus static reference BLAS/LAPACK into <prefix>/lib, for the optional
# `nastran-rs-mumps` plugin wheel (.github/workflows/release-wheels.yml).
#
# The plugin's faer BLAS shim (`--features export-blas-shim`) defines the hot level-2/3
# routines (dgemm_, dsyrk_, dtrsm_, dgemv_, ...); those objects are linked first, so the
# archive members of the same name in libblas.a are never pulled in. libblas.a/liblapack.a
# only supply the remaining routines MUMPS references.
#
# Usage: scripts/build_mumps_seq.sh <prefix>
# Env:   MUMPS_VERSION (default 5.7.3), LAPACK_VERSION (default 3.12.0),
#        FC (default gfortran), CC (default cc), JOBS (default 2)
#
# Not run locally during Phase 5 (no MUMPS sources on the dev machine); CI is the first run.
set -euo pipefail

PREFIX="${1:?usage: build_mumps_seq.sh <prefix>}"
MUMPS_VERSION="${MUMPS_VERSION:-5.7.3}"
LAPACK_VERSION="${LAPACK_VERSION:-3.12.0}"
FC="${FC:-gfortran}"
CC="${CC:-cc}"
JOBS="${JOBS:-2}"

mkdir -p "$PREFIX/lib" "$PREFIX/include"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
cd "$WORK"

# Fortran argument-mismatch tolerance is needed by MUMPS' libseq MPI stubs on gfortran >= 10.
FFLAGS_EXTRA=""
if "$FC" --version | head -1 | grep -qi "gnu fortran"; then
  FC_MAJOR="$("$FC" -dumpversion | cut -d. -f1)"
  if [ "$FC_MAJOR" -ge 10 ]; then FFLAGS_EXTRA="-fallow-argument-mismatch"; fi
fi

# --- Reference BLAS + LAPACK (static, PIC) ----------------------------------
curl -fsSL -o lapack.tar.gz \
  "https://github.com/Reference-LAPACK/lapack/archive/refs/tags/v${LAPACK_VERSION}.tar.gz"
tar xzf lapack.tar.gz
cmake -S "lapack-${LAPACK_VERSION}" -B lapack-build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_Fortran_COMPILER="$FC" \
  -DBUILD_SHARED_LIBS=OFF \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DCBLAS=OFF -DLAPACKE=OFF -DBUILD_TESTING=OFF
cmake --build lapack-build --target lapack blas -j "$JOBS"
cp lapack-build/lib/liblapack.a lapack-build/lib/libblas.a "$PREFIX/lib/"

# --- Sequential MUMPS -----------------------------------------------------------
curl -fsSL -o mumps.tar.gz "https://mumps-solver.org/MUMPS_${MUMPS_VERSION}.tar.gz"
tar xzf mumps.tar.gz
cd "MUMPS_${MUMPS_VERSION}"
cp Make.inc/Makefile.inc.generic.SEQ Makefile.inc
# Later assignments win in make: override the generic template.
cat >> Makefile.inc <<EOF
FC = $FC
FL = $FC
CC = $CC
OPTF = -O2 -fPIC $FFLAGS_EXTRA
OPTC = -O2 -fPIC
OPTL = -O2
ORDERINGSF = -Dpord
ORDERINGSC = \$(ORDERINGSF)
LORDERINGS = \$(LPORD)
IORDERINGSF =
IORDERINGSC = \$(IPORD)
LIBBLAS = $PREFIX/lib/libblas.a
LAPACK = $PREFIX/lib/liblapack.a
SCALAP =
LIBOTHERS =
EOF
make -j "$JOBS" d
cp lib/libdmumps.a lib/libmumps_common.a lib/libpord.a libseq/libmpiseq.a "$PREFIX/lib/"
cp include/*.h libseq/*.h "$PREFIX/include/"

echo "Sequential MUMPS ${MUMPS_VERSION} + reference LAPACK ${LAPACK_VERSION} installed in $PREFIX"
ls -l "$PREFIX/lib"
